"""Independent shared-writer route; never adapts to development or held-out images."""
from __future__ import annotations

import argparse
import csv
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import sys
import time

import numpy as np
from PIL import Image
import torch

HERE = Path(__file__).resolve().parent
if (HERE.parent/"angle_sync_v1").is_dir():
    sys.path.insert(0, str(HERE.parent/"angle_sync_v1"))
import core
import runner as legacy
from core import atomic_json, digest, evaluate_source, file_hash
from learning import SharedWriter, model_hash, train_shared, write_once
from roster import sources, validate_roster


GENERATION_KEYS = ("model_id", "model_revision", "image_size", "generation_steps", "guidance_scale", "max_sequence_length")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def protocol(synthetic=False):
    cfg = read(HERE/("universal_config.json" if (HERE/"universal_config.json").exists() else "config.json"))
    rows = sources()
    validate_roster(rows, cfg)
    if synthetic:
        cfg.update(image_size=128, patch_size=48, latent_channels=3, downsample=1,
                   training_steps=8, checkpoint_every=4, writer_width=8,
                   split_counts={"train": 6, "dev": 2, "test": 3})
        rows = [r for split, count in cfg["split_counts"].items() for r in [x for x in rows if x["split"] == split][:count]]
    validate_roster(rows, cfg)
    return cfg, rows


def environment(synthetic):
    if not synthetic and not torch.cuda.is_available():
        raise RuntimeError("Select a GPU runtime; real-model CPU execution is not enabled")
    packages = {}
    for name in ("torch", "numpy", "Pillow", "scipy", "diffusers", "transformers", "accelerate"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = "not_installed"
    if not synthetic and any(packages[k] != v for k, v in {
        "diffusers": "0.35.1", "transformers": "4.56.2", "accelerate": "1.10.1"}.items()):
        raise RuntimeError("Pinned inference dependencies differ; rerun the setup cell")
    return {"packages": packages, "python": platform.python_version(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
        "generation_dtype": "bfloat16" if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else "float16",
        "mode": "synthetic_engineering_only" if synthetic else "sd35_real"}


def initialize(base, cache_base, synthetic=False):
    cfg, rows = protocol(synthetic)
    env = environment(synthetic)
    identity = {"route": "shared_one_pass", "config": cfg, "sources": rows, "environment": env,
        "code": {name: file_hash(HERE/name) for name in ("universal.py", "learning.py", "roster.py")},
        "fixed_reader_sha256": file_hash(core.__file__), "legacy_helpers_sha256": file_hash(legacy.__file__)}
    root = Path(base)/digest(identity)[:20]
    root.mkdir(parents=True, exist_ok=True)
    if (root/"run.json").exists() and read(root/"run.json")["identity"] != identity:
        raise RuntimeError("Run identity collision")
    generation_identity = {"protocol": "sd35-no-callback-output-latent-v1", "generation": {k: cfg[k] for k in GENERATION_KEYS},
                           "environment": env}
    cache = Path(cache_base)/digest(generation_identity)[:20]
    cache.mkdir(parents=True, exist_ok=True)
    atomic_json(cache/"generation_identity.json", generation_identity)
    atomic_json(root/"run.json", {"identity": identity, "source_cache": str(cache)})
    atomic_json(root/"sources.json", rows)
    atomic_json(Path(base)/"latest_run.json", {"root": str(root), "identity_hash": digest(identity)})
    return root, cache, cfg, rows, env


def source_dir(cache, source):
    # Cache identities exclude split and route, but bind the actual source definition.
    return cache/digest({k: source[k] for k in ("seed", "prompt")})[:24]


def source_verified(cache, source, stage="generated"):
    unit = source_dir(cache, source)
    if not legacy.verified(unit, stage+".json"):
        return False
    meta = read(unit/(stage+".json"))
    if meta["source"] != {k: source[k] for k in ("seed", "prompt")}:
        raise RuntimeError("Source cache does not match the requested source")
    return True


def save_source_manifest(cache, source, stage, paths, **extra):
    unit = source_dir(cache, source)
    legacy.record_files(unit, stage+".json", paths, source={k: source[k] for k in ("seed", "prompt")}, **extra)


def import_legacy(cache, source, cfg, env, legacy_base):
    """Read-only reuse of completed original pilot latents, with strict identity checks."""
    if source["id"] not in ("source01", "source02", "source03", "source04") or env["mode"] != "sd35_real":
        return False
    latest = Path(legacy_base)/"latest_run.json"
    if not latest.exists():
        return False
    old_root = Path(read(latest)["root"]).resolve()
    if not old_root.is_relative_to(Path(legacy_base).resolve()):
        raise ValueError("Legacy run path escapes its declared base")
    descriptor = old_root/"run.json"
    if not descriptor.exists():
        return False
    old = read(descriptor)["identity"]
    if any(old.get(k) != env[k] for k in ("packages", "python", "gpu", "generation_dtype", "mode")):
        return False
    if any(old["config"].get(k) != cfg[k] for k in GENERATION_KEYS):
        return False
    if old.get("code") != {"core.py": file_hash(core.__file__), "runner.py": file_hash(legacy.__file__)}:
        return False
    unit_old = old_root/source["id"]
    if not legacy.verified(old_root, source["id"]+"/generated.json"):
        return False
    meta = read(unit_old/"generated.json")
    if any(meta["source"].get(k) != source[k] for k in ("id", "seed", "prompt")):
        return False
    unit = source_dir(cache, source)
    unit.mkdir(parents=True, exist_ok=True)
    temp = unit/"z.tmp.pt"
    shutil.copyfile(unit_old/"z.pt", temp)
    temp.replace(unit/"z.pt")
    save_source_manifest(cache, source, "generated", [unit/"z.pt"], reused_from=str(unit_old))
    return True


def generate(cache, cfg, rows, env, legacy_base):
    pending = []
    for source in rows:
        if source_verified(cache, source):
            continue
        if import_legacy(cache, source, cfg, env, legacy_base):
            print("Reused completed pilot latent (read-only):", source["id"], flush=True)
        else:
            pending.append(source)
    if not pending:
        print("All source latents verified; generation skipped.", flush=True)
        return
    from diffusers import StableDiffusion3Pipeline
    pipe = StableDiffusion3Pipeline.from_pretrained(cfg["model_id"], revision=cfg["model_revision"],
        torch_dtype=torch.bfloat16 if env["generation_dtype"] == "bfloat16" else torch.float16,
        token=os.environ.get("HF_TOKEN"))
    if any(getattr(pipe, name, None) is None for name in ("text_encoder", "text_encoder_2", "text_encoder_3")):
        raise RuntimeError("All three text encoders are required")
    pipe.enable_model_cpu_offload()
    for source in pending:
        unit = source_dir(cache, source)
        unit.mkdir(parents=True, exist_ok=True)
        atomic_json(unit/"status.json", {"source_id": source["id"], "status": "generating"})
        with torch.no_grad():
            z = pipe(prompt=source["prompt"], negative_prompt="", height=cfg["image_size"], width=cfg["image_size"],
                num_inference_steps=cfg["generation_steps"], guidance_scale=cfg["guidance_scale"],
                max_sequence_length=cfg["max_sequence_length"], output_type="latent",
                generator=torch.Generator(device="cpu").manual_seed(source["seed"])).images.detach().float().cpu()
        if z.shape != (1, cfg["latent_channels"], cfg["image_size"]//cfg["downsample"], cfg["image_size"]//cfg["downsample"]) or not torch.isfinite(z).all():
            raise RuntimeError("Invalid generated latent")
        legacy.save_tensor(unit/"z.pt", z)
        save_source_manifest(cache, source, "generated", [unit/"z.pt"], reused_from=None)
        atomic_json(unit/"status.json", {"source_id": source["id"], "status": "generated"})
        print("Generated", source["id"], source["split"], flush=True)


def load_decoder(cfg, synthetic=False):
    if synthetic:
        return lambda z: z.clamp(0, 1)
    from diffusers import AutoencoderKL
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    vae = AutoencoderKL.from_pretrained(cfg["model_id"], subfolder="vae", revision=cfg["model_revision"],
        torch_dtype=torch.float32, token=os.environ.get("HF_TOKEN")).to("cuda")
    vae.eval().requires_grad_(False)
    vae.enable_gradient_checkpointing()
    def decode(z):
        return (vae.decode(z/float(vae.config.scaling_factor)+float(vae.config.shift_factor)).sample/2+.5).clamp(0, 1)
    return decode


def prepare(cache, cfg, rows, decode, device):
    for source in rows:
        if not source_verified(cache, source):
            raise RuntimeError("Missing generated source: "+source["id"])
        if source_verified(cache, source, "prepared"):
            continue
        unit = source_dir(cache, source)
        z = torch.load(unit/"z.pt", map_location=device, weights_only=True)
        with torch.no_grad():
            clean = decode(z).detach().cpu()
        if clean.shape != (1, 3, cfg["image_size"], cfg["image_size"]) or not torch.isfinite(clean).all():
            raise RuntimeError("Invalid clean decode")
        legacy.save_tensor(unit/"clean.pt", clean)
        legacy.save_rgb(unit/"clean.png", legacy.to_rgb(clean))
        save_source_manifest(cache, source, "prepared", [unit/"z.pt", unit/"clean.pt", unit/"clean.png"])
    # Exact duplicate sources are rejected, not silently removed from a split.
    for filename in ("z.pt", "clean.png"):
        seen = {}
        for source in rows:
            sha = file_hash(source_dir(cache, source)/filename)
            if sha in seen:
                raise RuntimeError("Duplicate generated content: "+source["id"]+" / "+seen[sha])
            seen[sha] = source["id"]


def dataset(cache, rows, split):
    items = []
    for source in rows:
        if source["split"] != split:
            continue
        if not source_verified(cache, source, "prepared"):
            raise RuntimeError("Unprepared source: "+source["id"])
        unit = source_dir(cache, source)
        items.append({"id": source["id"], "split": split,
            "z": torch.load(unit/"z.pt", map_location="cpu", weights_only=True),
            "clean": torch.load(unit/"clean.pt", map_location="cpu", weights_only=True)})
    return items


def training_identity(root, cache, rows):
    train = [r for r in rows if r["split"] == "train"]
    for row in train:
        if not source_verified(cache, row, "prepared"):
            raise RuntimeError("Training source missing")
    return digest({"run_identity": read(root/"run.json")["identity"],
        "train_sources": {r["id"]: read(source_dir(cache, r)/"prepared.json")["files"] for r in train}})


def train(root, cache, cfg, rows, device, decode):
    identity = training_identity(root, cache, rows)
    if legacy.verified(root, "model_complete.json"):
        if read(root/"model_complete.json")["training_identity"] != identity:
            raise RuntimeError("Frozen model has different training data")
        print("Final shared checkpoint already verified; no further training.", flush=True)
        return
    torch.manual_seed(cfg["training_seed"])
    writer = SharedWriter(cfg).to(device)
    step = train_shared(writer, decode, dataset(cache, rows, "train"), cfg, root/"training_checkpoint.pt", identity)
    if step != cfg["training_steps"]:
        raise RuntimeError("Training budget incomplete")
    writer.eval().requires_grad_(False)
    state = torch.load(root/"training_checkpoint.pt", map_location="cpu", weights_only=True)
    legacy.save_tensor(root/"final_writer.pt", {"writer": {k: v.detach().cpu() for k, v in writer.state_dict().items()},
        "training_identity": identity, "step": step, "writer_hash": model_hash(writer)})
    atomic_json(root/"training_cost.json", {"updates": step, "effective_batch": cfg["effective_batch"],
        "training_sources": len(dataset(cache, rows, "train")), "parameters": sum(p.numel() for p in writer.parameters()),
        "training_loop_seconds": state["elapsed_training_seconds"], "peak_cuda_bytes": state["peak_cuda_bytes"],
        "timing_scope": "completed training segments; excludes model loading, source generation and lost work after hard interruption",
        "checkpoint_selection": "final_step_only", "dev_used_for_selection": False, "test_used_for_selection": False})
    atomic_json(root/"training_curve.json", state["history"])
    legacy.record_files(root, "model_complete.json", [root/"final_writer.pt", root/"training_cost.json", root/"training_curve.json"],
        training_identity=identity, step=step)


def frozen_writer(root, cache, cfg, rows, device):
    if not legacy.verified(root, "model_complete.json"):
        raise RuntimeError("Fixed-budget final model is not complete")
    identity = training_identity(root, cache, rows)
    if read(root/"model_complete.json")["training_identity"] != identity:
        raise RuntimeError("Training cache identity changed")
    saved = torch.load(root/"final_writer.pt", map_location="cpu", weights_only=True)
    if saved["training_identity"] != identity or saved["step"] != cfg["training_steps"]:
        raise RuntimeError("Wrong final checkpoint")
    writer = SharedWriter(cfg).to(device)
    writer.load_state_dict(saved["writer"], strict=True)
    writer.eval().requires_grad_(False)
    if model_hash(writer) != saved["writer_hash"]:
        raise RuntimeError("Frozen writer hash differs")
    return writer


def evaluate_split(root, cache, cfg, rows, split, device, decode):
    if split not in ("dev", "test"):
        raise ValueError("Evaluation only accepts dev/test")
    writer = frozen_writer(root, cache, cfg, rows, device)
    frozen_hash = model_hash(writer)
    roster = [r for r in rows if r["split"] == split]
    output = root/split
    output.mkdir(exist_ok=True)
    reports, failures = [], []
    first_forward = True
    for source in roster:
        unit = output/source["id"]
        unit.mkdir(exist_ok=True)
        try:
            if not source_verified(cache, source, "prepared"):
                raise RuntimeError("Missing evaluation source")
            src = source_dir(cache, source)
            binding = {"writer_hash": frozen_hash, "z_sha256": file_hash(src/"z.pt"), "clean_sha256": file_hash(src/"clean.png")}
            if legacy.verified(unit, "complete.json"):
                if read(unit/"complete.json")["binding"] != binding:
                    raise RuntimeError("Inference output identity differs")
                reports.append(read(unit/"evaluation.json"))
                continue
            z = torch.load(src/"z.pt", map_location=device, weights_only=True)
            # Core one-pass API has no original image, test label, adaptation step or optimizer input.
            pixels, costs = write_once(writer, z, decode)
            costs["first_forward_in_process"] = first_forward
            first_forward = False
            marked = legacy.to_rgb(pixels)
            clean = np.asarray(Image.open(src/"clean.png").convert("RGB"))
            legacy.save_rgb(unit/"marked.png", marked)
            legacy.save_rgb(unit/"clean.png", clean)
            report = evaluate_source(clean, marked, cfg, source["id"])
            report.update(split=split, route="shared_one_pass", costs=costs, binding=binding)
            atomic_json(unit/"evaluation.json", report)
            legacy.record_files(unit, "complete.json", [unit/"marked.png", unit/"clean.png", unit/"evaluation.json"], binding=binding)
            reports.append(report)
        except Exception as error:
            if isinstance(error, torch.cuda.OutOfMemoryError):
                torch.cuda.empty_cache()
            failure = {"source_id": source["id"], "exception_type": type(error).__name__, "status": "failed"}
            atomic_json(unit/"failure.json", failure)
            failures.append(failure)
    if model_hash(writer) != frozen_hash:
        raise RuntimeError("Shared writer changed during evaluation")
    atomic_json(output/"frozen_identity.json", {"writer_hash_before": frozen_hash, "writer_hash_after": model_hash(writer),
        "checkpoint_sha256": file_hash(root/"final_writer.pt"), "adaptation_updates": 0})
    summary = summarize(root, output, cfg, roster, reports, failures, split)
    return summary


def summarize(root, output, cfg, roster, reports, failures, split):
    rows = [row for report in reports for row in report["rows"]]
    n = len(roster)
    successful = sum(r["engineering_gate_pass"] for r in reports)
    summary = {"route": "shared_one_pass", "split": split,
        "mode": read(root/"run.json")["identity"]["environment"]["mode"],
        "status": "complete" if len(reports) == n else "incomplete", "planned_sources": n, "completed_sources": len(reports),
        "failures": failures, "missing_sources": [s["id"] for s in roster if s["id"] not in {r["source_id"] for r in reports}],
        "planned_marked_conditions": n*len(cfg["attack_angles"]), "planned_unmarked_conditions": n*len(cfg["attack_angles"]),
        "engineering_gate_pass_sources": successful, "engineering_gate_pass_over_planned": successful/n,
        "correct_marked_proposals": sum(r["correct_proposal"] for r in rows if r["arm"] == "marked"),
        "unmarked_accepted": sum(r["proposal_accepted"] for r in rows if r["arm"] == "unmarked"),
        "visual_quality_review": "pending_user_review", "threshold_status": "diagnostic_not_calibrated",
        "test_adaptation": False, "checkpoint_selection": "final_step_only", "scientific_status": "not_established"}
    atomic_json(output/"summary.json", summary)
    columns = ["source_id", "split", "psnr_db", "patch_psnr_db", "max_rgb_change", "engineering_gate_pass",
               "writer_seconds", "writer_plus_decode_seconds", "peak_cuda_bytes", "first_forward_in_process"]
    with open(output/"source_metrics.csv", "w", encoding="utf-8", newline="") as stream:
        csv_writer = csv.DictWriter(stream, fieldnames=columns)
        csv_writer.writeheader()
        for report in reports:
            values = {**report, **report["quality"], **report["costs"]}
            csv_writer.writerow({k: values[k] for k in columns})
    columns = ["source_id", "arm", "attack_angle", "proposal_accepted", "correct_proposal", "angle_label", "score",
               "x", "y", "localization_error_px", "coarse_angle_error_deg", "wrong_identity_max"]
    with open(output/"readout.csv", "w", encoding="utf-8", newline="") as stream:
        csv_writer = csv.DictWriter(stream, fieldnames=columns)
        csv_writer.writeheader()
        for row in rows:
            flattened = {**row, **row["proposal"]}
            csv_writer.writerow({k: flattened[k] for k in columns})
    plot_pages(output, cfg, roster, reports, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return summary


def plot_pages(output, cfg, roster, reports, summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    label = "SYNTHETIC ENGINEERING ONLY" if summary["mode"].startswith("synthetic") else "SD3.5"
    index = {r["source_id"]: r for r in reports}
    for offset in range(0, len(roster), 4):
        subset = roster[offset:offset+4]
        page = output/f"page_{offset//4+1:02d}"
        page.mkdir(exist_ok=True)
        title = f"{label} — shared one-pass / {summary['split']} / page {offset//4+1}"
        fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True, sharey=True)
        for i, ax in enumerate(axes.flat):
            if i >= len(subset):
                ax.axis("off")
                continue
            source = subset[i]
            ax.set_title(source["id"])
            report = index.get(source["id"])
            if report:
                for channel, color in zip(cfg["channel_angles"], ("#2166ac", "#4d9221", "#b2182b")):
                    for arm, style in (("marked", "-"), ("unmarked", "--")):
                        rows = [r for r in report["rows"] if r["arm"] == arm]
                        scores = [next(x["score"] for x in r["responses"] if x["identity"] == "target" and x["angle_label"] == channel) for r in rows]
                        ax.plot([r["attack_angle"] for r in rows], scores, style, color=color, label=f"{channel:+d} / {arm}")
                ax.axhline(cfg["score_threshold"], color="gray", linestyle=":", label="diagnostic threshold")
            else:
                ax.text(.5,.5,"Missing / failed",ha="center",transform=ax.transAxes)
            ax.set_xlabel("Attack angle (degrees, CCW)")
            ax.set_ylabel("Maximum blind NCC")
            ax.grid(alpha=.2)
        handles = next((ax.get_legend_handles_labels() for ax in axes.flat if ax.get_legend_handles_labels()[0]), None)
        if handles:
            fig.legend(*handles,loc="upper center",bbox_to_anchor=(.5,.955),ncol=4,fontsize=8)
        fig.suptitle(title)
        fig.tight_layout(rect=(0,0,1,.87)); fig.savefig(page/"response_curves.png",dpi=140); plt.close(fig)
        fig, axes = plt.subplots(len(subset),3,figsize=(9,3*len(subset)),squeeze=False)
        patch=cfg["patch_size"]; start=(cfg["image_size"]-patch)//2
        for i, source in enumerate(subset):
            for ax in axes[i]: ax.axis("off")
            if source["id"] not in index:
                axes[i,0].text(.1,.5,source["id"]+": missing / failed")
                continue
            arrays=[np.asarray(Image.open(output/source["id"]/name).convert("RGB"))[start:start+patch,start:start+patch]
                    for name in ("clean.png","marked.png")]
            arrays.append(np.clip(.5+8*(arrays[1].astype(float)-arrays[0].astype(float))/255,0,1))
            for ax, pixels, caption in zip(axes[i],arrays,("Original patch","Written patch","Difference x8")):
                ax.imshow(pixels,interpolation="nearest"); ax.set_title(source["id"]+" — "+caption)
        fig.suptitle(title)
        fig.tight_layout(rect=(0,0,1,.94)); fig.savefig(page/"quality_patch_sheet.png",dpi=130); plt.close(fig)
    (output/"REPORT.md").write_text(f"# Shared one-pass — {summary['split']}\n\n"
        f"Completed {summary['completed_sources']}/{summary['planned_sources']}; "
        f"engineering gate {summary['engineering_gate_pass_sources']}/{summary['planned_sources']}.\n\n"
        "All figures are divided into fixed roster pages of at most four sources; no outcome selection. "
        "See source_metrics.csv for local/global quality and per-image write latency/memory. "
        "Training cost is ../training_cost.json. Thresholds are diagnostic; visual review is pending.\n", encoding="utf-8")


def synthetic_cache(cache, cfg, rows):
    for source in rows:
        unit = source_dir(cache, source)
        unit.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(source["seed"])
        z = torch.from_numpy(np.clip(.5+.04*rng.standard_normal((1, 3, cfg["image_size"], cfg["image_size"])), .1, .9)).float()
        legacy.save_tensor(unit/"z.pt", z)
        save_source_manifest(cache, source, "generated", [unit/"z.pt"], fixture="identity_decoder")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["generate", "prepare", "train", "dev", "test", "synthetic"])
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--legacy-base", type=Path, default=Path("/content/drive/MyDrive/CEG-WM/angle-sync-feasibility-v1/runs"))
    args = parser.parse_args()
    synthetic = args.stage == "synthetic"
    if synthetic:
        torch.set_num_threads(2)
    root, cache, cfg, rows, env = initialize(args.base, args.cache, synthetic)
    print("Shared route run:", root, flush=True)
    atomic_json(root/"progress.json", {"stage": args.stage, "status": "running"})
    try:
        device = "cpu" if synthetic else "cuda"
        if args.stage == "generate":
            generate(cache, cfg, rows, env, args.legacy_base)
        else:
            if synthetic:
                synthetic_cache(cache, cfg, rows)
            decode = load_decoder(cfg, synthetic)
            if args.stage == "prepare" or synthetic:
                prepare(cache, cfg, rows, decode, device)
            if args.stage == "train" or synthetic:
                train(root, cache, cfg, rows, device, decode)
            if args.stage == "dev" or synthetic:
                evaluate_split(root, cache, cfg, rows, "dev", device, decode)
            if args.stage == "test" or synthetic:
                evaluate_split(root, cache, cfg, rows, "test", device, decode)
        atomic_json(root/"progress.json", {"stage": args.stage, "status": "completed"})
    except BaseException as error:
        atomic_json(root/"progress.json", {"stage": args.stage, "status": "interrupted_or_error", "exception_type": type(error).__name__})
        raise


if __name__ == "__main__":
    main()
