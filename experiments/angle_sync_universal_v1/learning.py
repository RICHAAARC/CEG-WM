"""Shared reference writer. Training and inference have separate entrypoints."""
from __future__ import annotations

import hashlib
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

if (Path(__file__).resolve().parent.parent/"angle_sync_v1").is_dir():
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent/"angle_sync_v1"))
from core import reference_field
from runner import save_tensor


class SharedWriter(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = dict(cfg)
        field = torch.from_numpy(reference_field(cfg))[None, None]
        self.register_buffer("reference", field)
        # Preserve the high-resolution template; average downsampling would discard fine detail.
        self.register_buffer("condition", F.pixel_unshuffle(field/cfg["target_patch_rms"], cfg["downsample"]))
        inputs = cfg["latent_channels"] + cfg["downsample"]**2
        layers = []
        for i in range(cfg["writer_layers"]):
            layers += [nn.Conv2d(inputs if i == 0 else cfg["writer_width"], cfg["writer_width"], 3, padding=1), nn.SiLU()]
        self.trunk = nn.Sequential(*layers)
        self.head = nn.Conv2d(cfg["writer_width"], cfg["latent_channels"], 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, z):
        expected = (self.cfg["latent_channels"], self.cfg["image_size"]//self.cfg["downsample"],
                    self.cfg["image_size"]//self.cfg["downsample"])
        if z.ndim != 4 or tuple(z.shape[1:]) != expected:
            raise ValueError("Shared writer latent shape mismatch")
        condition = self.condition.expand(z.shape[0], -1, -1, -1)
        return self.cfg["latent_delta_cap"]*self.head(self.trunk(torch.cat([z, condition], 1))).tanh()


def model_hash(model):
    h = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        h.update(name.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def loss_for(writer, z, clean, decode, cfg):
    delta = writer(z)
    pixels = decode(z+delta)
    if not torch.isfinite(pixels).all():
        raise RuntimeError("Nonfinite decoder output")
    quantized = (pixels.clamp(0, 1)*255).round()/255
    rgb = pixels + (quantized-pixels).detach()
    target = (clean+writer.reference).clamp(0, 1).detach()
    mask = torch.zeros_like(writer.reference)
    start, patch = (cfg["image_size"]-cfg["patch_size"])//2, cfg["patch_size"]
    mask[..., start:start+patch, start:start+patch] = 1
    weight = 1+(cfg["patch_loss_weight"]-1)*mask
    return ((rgb-target).square()*weight).mean() + cfg["latent_loss_weight"]*delta.square().mean()


def train_shared(writer, decode, items, cfg, checkpoint, identity, stop_after=None):
    """Only train-tagged data can enter this function. Dev/test never select checkpoints."""
    if not items or any(item["split"] != "train" for item in items):
        raise ValueError("Training accepts train sources only")
    items = sorted(items, key=lambda x: x["id"])
    device = next(writer.parameters()).device
    writer.train().requires_grad_(True)
    optimizer = torch.optim.Adam(writer.parameters(), lr=cfg["learning_rate"])
    generator = torch.Generator(device="cpu").manual_seed(cfg["training_seed"])
    # Schedule is frozen in advance, and is independent of sample scores.
    schedule = torch.randint(len(items), (cfg["training_steps"], cfg["effective_batch"]), generator=generator)
    step, history, elapsed, old_peak = 0, [], 0.0, 0
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if saved["identity"] != identity:
            raise ValueError("Training checkpoint identity mismatch")
        writer.load_state_dict(saved["writer"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        step, history = saved["step"], saved["history"]
        elapsed, old_peak = saved["elapsed_training_seconds"], saved["peak_cuda_bytes"]
    if not 0 <= step <= cfg["training_steps"]:
        raise ValueError("Checkpoint step is outside fixed budget")
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    limit = cfg["training_steps"] if stop_after is None else min(stop_after, cfg["training_steps"])
    while step < limit:
        optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0
        selected = []
        for index in schedule[step].tolist():
            item = items[index]
            selected.append(item["id"])
            z, clean = item["z"].to(device), item["clean"].to(device)
            loss = loss_for(writer, z, clean, decode, cfg)/cfg["effective_batch"]
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite training loss")
            loss.backward()
            total_loss += float(loss.detach())
        if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in writer.parameters()):
            raise RuntimeError("Nonfinite shared-writer gradient")
        optimizer.step()
        step += 1
        if step == 1 or step % cfg["checkpoint_every"] == 0 or step == limit:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            history.append({"step": step, "loss": total_loss, "train_source_ids": selected})
            peak = max(old_peak, torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0)
            save_tensor(checkpoint, {"identity": identity, "writer": writer.state_dict(), "optimizer": optimizer.state_dict(),
                "step": step, "history": history, "elapsed_training_seconds": elapsed+time.perf_counter()-started,
                "peak_cuda_bytes": peak})
            print(f"Shared training {step}/{cfg['training_steps']} loss={total_loss:.7f}", flush=True)
    return step


@torch.inference_mode()
def write_once(writer, z, decode):
    """Exactly one shared-writer forward and one decoder forward; no optimizer or clean image."""
    if writer.training or any(p.requires_grad for p in writer.parameters()):
        raise ValueError("Inference requires a frozen eval-mode writer")
    device = z.device
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        baseline = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
    else:
        baseline = 0
    start = time.perf_counter()
    delta = writer(z)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    writer_seconds = time.perf_counter()-start
    marked = decode(z+delta)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    if not torch.isfinite(marked).all() or not torch.isfinite(delta).all():
        raise RuntimeError("Nonfinite one-pass output")
    return marked, {"writer_forward_calls": 1, "writer_seconds": writer_seconds,
        "writer_plus_decode_seconds": time.perf_counter()-start,
        "peak_cuda_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
        "baseline_cuda_bytes": baseline,
        "gradient_enabled": torch.is_grad_enabled(), "adaptation_updates": 0}
