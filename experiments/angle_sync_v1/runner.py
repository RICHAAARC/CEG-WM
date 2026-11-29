"""Bounded SD3.5 pilot, with separate generation, writing and blind evaluation."""
from __future__ import annotations

import argparse
import csv
import importlib.metadata
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
from PIL import Image

from core import (atomic_json, attack, digest, evaluate_source, file_hash,
                  quality, reference_field, template_bank)


HERE = Path(__file__).resolve().parent


def load_cfg():
    return json.loads((HERE / "config.json").read_text(encoding="utf-8"))


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_tensor(path, value):
    import torch
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temp)
    temp.replace(path)


def save_rgb(path, pixels):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp.png")
    Image.fromarray(pixels).save(temp)
    temp.replace(path)


def initialize(base, synthetic=False):
    import torch
    cfg = load_cfg()
    if not synthetic and not torch.cuda.is_available():
        raise RuntimeError("Select a Colab GPU runtime; no real-model CPU fallback.")
    packages = {}
    for name in ("torch", "numpy", "Pillow", "scipy", "diffusers", "transformers", "accelerate"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = "not_installed"
    if not synthetic:
        expected = {"diffusers": "0.35.1", "transformers": "4.56.2", "accelerate": "1.10.1"}
        if any(packages[k] != v for k, v in expected.items()):
            raise RuntimeError("Pinned inference dependencies do not match; rerun setup cell.")
    identity = {"config": cfg, "code": {name: file_hash(HERE/name) for name in ("core.py", "runner.py")},
                "packages": packages, "python": platform.python_version(),
                "mode": "synthetic_engineering_only" if synthetic else "sd35_real",
                "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
                "generation_dtype": "bfloat16" if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else "float16"}
    root = Path(base)/digest(identity)[:20]
    root.mkdir(parents=True, exist_ok=True)
    descriptor = root/"run.json"
    if descriptor.exists() and read_json(descriptor)["identity"] != identity:
        raise RuntimeError("Run identity mismatch")
    atomic_json(descriptor, {"identity": identity, "created_or_checked_at": time.time()})
    atomic_json(Path(base)/"latest_run.json", {"root": str(root), "identity_hash": digest(identity)})
    return root, cfg


def verified(root, manifest):
    path = root/manifest
    if not path.exists():
        return False
    data = read_json(path)
    for relative, expected in data["files"].items():
        file = root/relative
        if not file.is_file() or file_hash(file) != expected:
            raise RuntimeError(f"Saved artifact changed or missing: {relative}; preserve run and investigate")
    return True


def record_files(root, manifest, paths, **extra):
    atomic_json(root/manifest, {"files": {str(p.relative_to(root)): file_hash(p) for p in paths}, **extra})


def generation(root, cfg):
    import torch
    pending = [s for s in cfg["sources"] if not verified(root, f"{s['id']}/generated.json")]
    if not pending:
        print("All four final latents are verified; generation skipped.", flush=True)
        return
    from diffusers import StableDiffusion3Pipeline
    use_bf16 = torch.cuda.is_bf16_supported()
    print("Loading full SD3.5 Medium with all three text encoders and CPU offload.", flush=True)
    pipe = StableDiffusion3Pipeline.from_pretrained(cfg["model_id"], revision=cfg["model_revision"],
        torch_dtype=torch.bfloat16 if use_bf16 else torch.float16, token=os.environ.get("HF_TOKEN"))
    if any(getattr(pipe, k, None) is None for k in ("text_encoder", "text_encoder_2", "text_encoder_3")):
        raise RuntimeError("All three text encoders are required")
    pipe.enable_model_cpu_offload()
    pipe.set_progress_bar_config(disable=False)
    for source in pending:
        unit = root/source["id"]
        unit.mkdir(parents=True, exist_ok=True)
        atomic_json(unit/"status.json", {"stage": "generation", "status": "running"})
        # No callback, LF/HF asset, SyncSeal or original CEG import is present.
        with torch.no_grad():
            z = pipe(prompt=source["prompt"], negative_prompt="", height=cfg["image_size"],
                     width=cfg["image_size"], num_inference_steps=cfg["generation_steps"],
                     guidance_scale=cfg["guidance_scale"], max_sequence_length=cfg["max_sequence_length"],
                     generator=torch.Generator(device="cpu").manual_seed(source["seed"]),
                     output_type="latent").images.detach().float().cpu()
        if z.shape != (1, 16, cfg["image_size"]//8, cfg["image_size"]//8) or not torch.isfinite(z).all():
            raise RuntimeError("Invalid final scaled SD3.5 latent")
        save_tensor(unit/"z.pt", z)
        record_files(root, f"{source['id']}/generated.json", [unit/"z.pt"], source=source,
                     model_revision=cfg["model_revision"], latent_convention="final_z_scaled_before_decode")
        atomic_json(unit/"status.json", {"stage": "generation", "status": "completed"})
        print(f"Cached {source['id']}; no image filtering or retries by quality.", flush=True)


def to_rgb(pixels):
    return pixels.detach().float().clamp(0, 1).mul(255).round().to(__import__("torch").uint8)[0].permute(1, 2, 0).cpu().numpy()


def optimize_latent(z, decode, cfg, checkpoint=None, identity="", stop_after=None):
    """Fixed-budget writer; same code is exercised by a differentiable CPU fixture."""
    import torch
    from torch import nn
    with torch.no_grad():
        clean = decode(z).detach()
    if clean.shape != (1, 3, cfg["image_size"], cfg["image_size"]) or not torch.isfinite(clean).all():
        raise RuntimeError("Invalid clean VAE decode")
    field = torch.from_numpy(reference_field(cfg)).to(z.device)[None, None]
    target = (clean + field).clamp(0, 1).detach()
    mask = torch.zeros_like(field)
    n, p = cfg["image_size"], cfg["patch_size"]
    start = (n-p)//2
    mask[..., start:start+p, start:start+p] = 1
    weight = 1 + (cfg["patch_loss_weight"]-1)*mask
    delta = nn.Parameter(torch.zeros_like(z))
    optimizer = torch.optim.Adam([delta], lr=cfg["learning_rate"])
    step, history = 0, []
    clean_hash = __import__("hashlib").sha256(to_rgb(clean).tobytes()).hexdigest()
    if checkpoint is not None and checkpoint.exists():
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if saved["identity"] != identity or saved["clean_hash"] != clean_hash:
            raise RuntimeError("Checkpoint or clean RGB identity differs")
        step, history = saved["step"], saved["history"]
        if not 0 <= step <= cfg["optimization_steps"]:
            raise RuntimeError("Checkpoint exceeds fixed budget")
        with torch.no_grad():
            delta.copy_(saved["delta"].to(z))
        optimizer.load_state_dict(saved["optimizer"])
    limit = cfg["optimization_steps"] if stop_after is None else min(stop_after, cfg["optimization_steps"])
    while step < limit:
        optimizer.zero_grad(set_to_none=True)
        pixels = decode(z + delta)
        if not torch.isfinite(pixels).all():
            raise RuntimeError("Nonfinite VAE decode")
        # Forward path contains real RGB8 quantization; only its derivative uses STE.
        quantized = (pixels.clamp(0, 1)*255).round()/255
        rgb = pixels + (quantized-pixels).detach()
        fit = ((rgb-target).square()*weight).mean()
        loss = fit + cfg["latent_loss_weight"]*delta.square().mean()
        loss.backward()
        if not torch.isfinite(loss) or delta.grad is None or not torch.isfinite(delta.grad).all():
            raise RuntimeError("Nonfinite/missing latent gradient")
        optimizer.step()
        with torch.no_grad():
            delta.clamp_(-cfg["latent_delta_cap"], cfg["latent_delta_cap"])
        step += 1
        if step == 1 or step % cfg["checkpoint_every"] == 0 or step == limit:
            history.append({"step": step, "objective_before_update": float(loss.detach()),
                            "delta_rms_after_update": float(delta.detach().square().mean().sqrt())})
            if checkpoint is not None:
                save_tensor(checkpoint, {"step": step, "delta": delta.detach().cpu(),
                    "optimizer": optimizer.state_dict(), "history": history,
                    "identity": identity, "clean_hash": clean_hash})
            print(f"  optimization {step}/{cfg['optimization_steps']}: loss={float(loss):.7f}", flush=True)
    with torch.no_grad():
        marked = decode(z+delta)
    return to_rgb(clean), to_rgb(marked), delta.detach(), history, step


def optimization(root, cfg):
    import torch
    from diffusers import AutoencoderKL
    for s in cfg["sources"]:
        if not verified(root, f"{s['id']}/generated.json"):
            raise RuntimeError("Generation incomplete; run generation first")
    pending = [s for s in cfg["sources"] if not verified(root, f"{s['id']}/completed.json")]
    if not pending:
        print("All four optimized units verified; optimization skipped.", flush=True)
        return
    # This is a separate process: the transformer/text encoders have already exited.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    vae = AutoencoderKL.from_pretrained(cfg["model_id"], subfolder="vae", revision=cfg["model_revision"],
                                      torch_dtype=torch.float32, token=os.environ.get("HF_TOKEN")).to("cuda")
    vae.eval().requires_grad_(False)
    vae.enable_gradient_checkpointing()
    scale, shift = float(vae.config.scaling_factor), float(vae.config.shift_factor)
    def decode(z):
        return (vae.decode(z/scale + shift).sample/2 + 0.5).clamp(0, 1)
    for source in pending:
        unit = root/source["id"]
        atomic_json(unit/"status.json", {"stage": "optimization", "status": "running"})
        z = torch.load(unit/"z.pt", map_location="cuda", weights_only=True).float()
        identity = digest({"run": read_json(root/"run.json")["identity"], "z": file_hash(unit/"z.pt")})
        clean, marked, delta, history, step = optimize_latent(z, decode, cfg, unit/"checkpoint.pt", identity)
        save_rgb(unit/"clean.png", clean)
        save_rgb(unit/"marked.png", marked)
        save_tensor(unit/"delta.pt", delta.cpu())
        atomic_json(unit/"optimization.json", {"steps": step, "history": history, "quality": quality(clean, marked, cfg)})
        record_files(root, f"{source['id']}/completed.json",
                     [unit/name for name in ("clean.png", "marked.png", "delta.pt", "optimization.json")], steps=step)
        atomic_json(unit/"status.json", {"stage": "optimization", "status": "completed"})
        print(f"Saved {source['id']} at exactly {step} updates.", flush=True)


def render_report(root, cfg, reports, summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = ["#2166ac", "#4d9221", "#b2182b"]
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True, sharey=True)
    for ax, source in zip(axes.flat, cfg["sources"]):
        report = next((r for r in reports if r["source_id"] == source["id"]), None)
        ax.set_title(source["id"])
        if report is None:
            ax.text(.5, .5, "Missing / failed unit", transform=ax.transAxes, ha="center")
        else:
            for angle, color in zip(cfg["channel_angles"], colors):
                for arm, style in (("marked", "-"), ("unmarked", "--")):
                    rows = [r for r in report["rows"] if r["arm"] == arm]
                    scores = [next(c["score"] for c in r["responses"] if c["identity"] == "target" and c["angle_label"] == angle) for r in rows]
                    ax.plot([r["attack_angle"] for r in rows], scores, style, color=color, marker="." if arm == "marked" else None,
                            label=f"{angle:+d} deg / {arm}")
            ax.axhline(cfg["score_threshold"], color="gray", linestyle=":", label="diagnostic threshold")
        ax.set_xlabel("Attack rotation (degrees, CCW positive)")
        ax.set_ylabel("Maximum blind NCC over all valid positions")
        ax.grid(alpha=.2)
    mode_label = "SYNTHETIC ENGINEERING ONLY" if summary["mode"].startswith("synthetic") else "SD3.5 pilot"
    if reports:
        source_ax = next(ax for ax in axes.flat if ax.get_legend_handles_labels()[0])
        handles, labels = source_ax.get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, .955), fontsize=8, ncol=4)
    fig.suptitle(mode_label + " — single-site angular response")
    fig.tight_layout(rect=(0, 0, 1, .88))
    fig.savefig(root/"response_curves.png", dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(4, 3, figsize=(10, 12))
    for row, source in enumerate(cfg["sources"]):
        unit = root/source["id"]
        for ax in axes[row]:
            ax.axis("off")
        if not (unit/"marked.png").exists():
            axes[row, 0].text(.1, .5, f"{source['id']}: missing")
            continue
        clean = np.asarray(Image.open(unit/"clean.png").convert("RGB"))
        marked = np.asarray(Image.open(unit/"marked.png").convert("RGB"))
        residual = np.clip(.5 + 8*(marked.astype(float)-clean.astype(float))/255, 0, 1)
        for col, (data, title) in enumerate(((clean, "Original"), (marked, "Latent-written"), (residual, "Difference x8 + 0.5"))):
            axes[row, col].imshow(data)
            axes[row, col].set_title(f"{source['id']} — {title}")
    fig.suptitle(mode_label + " — image comparison")
    fig.tight_layout(rect=(0, 0, 1, .96))
    fig.savefig(root/"quality_contact_sheet.png", dpi=130)
    plt.close(fig)
    fig, axes = plt.subplots(4, 3, figsize=(9, 11))
    p = cfg["patch_size"]
    start = (cfg["image_size"]-p)//2
    for row, source in enumerate(cfg["sources"]):
        unit = root/source["id"]
        for ax in axes[row]:
            ax.axis("off")
        if not (unit/"marked.png").exists():
            axes[row, 0].text(.1, .5, f"{source['id']}: missing")
            continue
        clean = np.asarray(Image.open(unit/"clean.png").convert("RGB"))[start:start+p, start:start+p]
        marked = np.asarray(Image.open(unit/"marked.png").convert("RGB"))[start:start+p, start:start+p]
        residual = np.clip(.5+8*(marked.astype(float)-clean.astype(float))/255, 0, 1)
        for col, (data, title) in enumerate(((clean, "Original patch"), (marked, "Written patch"), (residual, "Difference x8"))):
            axes[row, col].imshow(data, interpolation="nearest")
            axes[row, col].set_title(f"{source['id']} — {title}")
    fig.suptitle(mode_label + " — center patch comparison")
    fig.tight_layout(rect=(0, 0, 1, .96))
    fig.savefig(root/"quality_patch_sheet.png", dpi=130)
    plt.close(fig)
    lines = ["# 单位置、三角度可行性验证", "", f"运行类型：{summary['mode']}",
             f"已完成来源：{summary['completed_sources']}/4；工程门槛通过：{summary['engineering_gate_pass_sources']}/4。",
             "", "工程门槛不是科学结论。视觉质量仍需查看 clean/marked 原图与中心区域。",
             "未写入图上的接受次数仅为这四个来源上的诊断，不能视为总体 FPR。",
             "这是单位置角度响应试验，未验证裁剪、几何唯一性、完整回正或消息读取。", "",
             "![方向响应](response_curves.png)", "", "![画质](quality_contact_sheet.png)",
             "", "![中心局部](quality_patch_sheet.png)"]
    (root/"REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def evaluation(root, cfg):
    reports, missing = [], []
    for source in cfg["sources"]:
        unit = root/source["id"]
        if not verified(root, f"{source['id']}/completed.json"):
            missing.append(source["id"])
            continue
        clean = np.asarray(Image.open(unit/"clean.png").convert("RGB"))
        marked = np.asarray(Image.open(unit/"marked.png").convert("RGB"))
        report = evaluate_source(clean, marked, cfg, source["id"])
        atomic_json(unit/"evaluation.json", report)
        reports.append(report)
    rows = [r for report in reports for r in report["rows"]]
    mode = read_json(root/"run.json")["identity"]["mode"]
    summary = {"mode": mode, "status": "completed" if not missing else "incomplete",
               "planned_sources": 4, "completed_sources": len(reports), "missing_sources": missing,
               "planned_marked_conditions": 4*len(cfg["attack_angles"]),
               "planned_unmarked_conditions": 4*len(cfg["attack_angles"]),
               "engineering_gate_pass_sources": sum(r["engineering_gate_pass"] for r in reports),
               "correct_marked_proposals": sum(r["correct_proposal"] for r in rows if r["arm"] == "marked"),
               "unmarked_accepted": sum(r["proposal_accepted"] for r in rows if r["arm"] == "unmarked"),
               "visual_quality_review": "pending_user_review", "automatic_expansion": False,
               "scientific_status": "not_established", "threshold_status": "predeclared_diagnostic_not_calibrated"}
    atomic_json(root/"summary.json", summary)
    fields = ["source_id", "arm", "attack_angle", "proposal_accepted", "correct_proposal",
              "nearest_channel_correct", "coarse_angle_error_deg", "localization_error_px",
              "angle_label", "score", "x", "y", "wrong_identity_max", "channel_gap"]
    with open(root/"readout.csv", "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            flattened = {**row, **row["proposal"]}
            writer.writerow({name: flattened[name] for name in fields})
    render_report(root, cfg, reports, summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return summary


def synthetic(root, cfg):
    """Exercise real writer/detector/storage/report with a toy decoder, never SD3.5 evidence."""
    import torch
    torch.set_num_threads(2)
    test_cfg = dict(cfg, image_size=128, patch_size=48, optimization_steps=8, checkpoint_every=4)
    # Run identity retains the delivered config; explicit fixture overrides accompany it.
    atomic_json(root/"synthetic_config.json", test_cfg)
    for index, source in enumerate(test_cfg["sources"]):
        unit = root/source["id"]
        unit.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(source["seed"])
        pixels = np.clip(.5 + .06*rng.standard_normal((1, 3, 128, 128)), .1, .9)
        z = torch.from_numpy(pixels).float()
        clean, marked, delta, history, step = optimize_latent(z, lambda x: x.clamp(0, 1), test_cfg)
        save_rgb(unit/"clean.png", clean)
        save_rgb(unit/"marked.png", marked)
        record_files(root, f"{source['id']}/completed.json", [unit/"clean.png", unit/"marked.png"],
                     fixture="identity_decoder", steps=step)
    return evaluation(root, test_cfg)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["generate", "optimize", "evaluate", "synthetic"])
    parser.add_argument("--base", type=Path, required=True)
    args = parser.parse_args()
    root, cfg = initialize(args.base, synthetic=args.stage == "synthetic")
    print("Run directory:", root, flush=True)
    atomic_json(root/"progress.json", {"stage": args.stage, "status": "running", "time": time.time()})
    try:
        {"generate": generation, "optimize": optimization, "evaluate": evaluation, "synthetic": synthetic}[args.stage](root, cfg)
        atomic_json(root/"progress.json", {"stage": args.stage, "status": "completed", "time": time.time()})
    except BaseException as error:
        # Do not serialize exception text: hub/network errors can contain credentials.
        atomic_json(root/"progress.json", {"stage": args.stage, "status": "interrupted_or_error",
                                          "exception_type": type(error).__name__, "time": time.time()})
        for source in cfg["sources"]:
            status_path = root/source["id"]/"status.json"
            if status_path.exists() and read_json(status_path).get("status") == "running":
                atomic_json(status_path, {"stage": args.stage, "status": "interrupted_or_error",
                                         "exception_type": type(error).__name__})
        raise


if __name__ == "__main__":
    main()
