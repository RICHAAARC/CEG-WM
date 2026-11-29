"""Stage A: original CEG sampling carrier, global/local/null RGB-only readback."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys
import time
from types import SimpleNamespace

import numpy as np
from PIL import Image
import torch

HERE = Path(__file__).resolve().parent
if (HERE.parents[1]/"src").is_dir():
    sys.path.insert(0, str(HERE.parents[1]/"src"))
from cegwm.method.hf import FrozenHFPublicAssets, inject_hf_carrier, reconstruct_hf_carrier
from cegwm.method.hf import _spec
from cegwm.method.frequency import radial_frequency_mask
from cegwm.runtime.diffusers_sd35 import HFInjectionCallback
from cegwm.runtime.observation import encode_final_rgb_image

ARMS = ("unmarked", "global", "local")
TARGET_KEY = "CEG-stage-A-public-diagnostic-target-20261130"
WRONG_KEYS = tuple(f"CEG-stage-A-public-diagnostic-wrong-{i:02d}-20261130" for i in range(32))
# These public fixed keys are diagnostic identities, not security credentials.
MODULES = ("__init__.py", "method/__init__.py", "method/hf.py", "method/lf.py",
    "method/frequency.py", "runtime/__init__.py", "runtime/observation.py",
    "runtime/diffusers_sd35.py", "shared/__init__.py", "shared/bands.py",
    "shared/keys.py", "shared/numerics.py", "shared/prg.py")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def atomic_json(path, data):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix+".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def verified(unit, manifest):
    if not (unit/manifest).exists():
        return False
    for name, expected in read(unit/manifest)["files"].items():
        if not (unit/name).is_file() or sha(unit/name) != expected:
            raise RuntimeError("Cached artifact changed: "+str(unit/name))
    return True


def record(unit, manifest, names, **extra):
    atomic_json(unit/manifest, {"files": {name: sha(unit/name) for name in names}, **extra})


def bounds(size, patch):
    if patch <= 0 or patch > size or (size-patch) % 2:
        raise ValueError("Invalid centered window")
    start = (size-patch)//2
    return slice(start, start+patch)


def patch_view(z, cfg):
    n = cfg["image_size"]//cfg["downsample"]
    if z.ndim != 4 or z.shape[0] != 1 or tuple(z.shape[-2:]) != (n, n):
        raise ValueError("Observation must have the fixed full-image latent shape")
    sl = bounds(n, cfg["patch_size"]//cfg["downsample"])
    return z[..., sl, sl]


class StageACallback:
    """Wrap original global callback; local arm applies the same injector to a slice."""
    tensor_inputs = ("latents",)

    def __init__(self, arm, assets, cfg):
        if arm not in ARMS:
            raise ValueError("Unknown arm")
        self.arm, self.assets, self.cfg = arm, assets, cfg
        self.original = HFInjectionCallback(TARGET_KEY, assets)
        self.steps, self.measurement = [], None

    def __call__(self, pipeline, step_index, timestep, kwargs):
        if step_index != len(self.steps):
            raise RuntimeError("Unexpected repeated or skipped callback step")
        self.steps.append(step_index)
        if step_index != 18:
            return kwargs
        z = kwargs["latents"]
        patch_view(z, self.cfg)
        if self.arm == "unmarked":
            return kwargs
        if self.arm == "global":
            result = self.original(pipeline, step_index, timestep, kwargs)
            budget = self.original.measurement
        else:
            original_patch = patch_view(z, self.cfg)
            injected, budget = inject_hf_carrier(original_patch, TARGET_KEY, self.assets)
            updated = z.clone()
            patch_view(updated, self.cfg).copy_(injected)
            result = dict(kwargs, latents=updated)
        delta = result["latents"].double()-z.double()
        self.measurement = {"budget": asdict(budget), "budget_domain": self.arm,
            "whole_latent_relative_l2": float(delta.norm()/z.double().norm()),
            "injection_step_zero_based": step_index}
        return result

    def finish(self):
        if self.steps != list(range(20)):
            raise RuntimeError("Expected all 20 callbacks including step 19 after injection")
        if self.arm != "unmarked" and self.measurement is None:
            raise RuntimeError("Missing step-18 injection")
        return {"callback_steps": self.steps, "injection": self.measurement,
            "post_injection_denoising_steps": 1, "optimization_updates": 0}


def score_observation(observation, key, assets):
    """Same band, real rFFT coefficients and centered correlation as CEG HF scorer."""
    carrier = reconstruct_hf_carrier(key, tuple(observation.shape), assets,
        dtype=torch.float32, device=observation.device)
    mask = torch.from_numpy(radial_frequency_mask(*observation.shape[-2:], _spec(assets))).to(observation.device)
    observed = torch.fft.rfft2(observation.float(), norm="ortho").real[..., mask].reshape(-1).double()
    expected = torch.fft.rfft2(carrier, norm="ortho").real[..., mask].reshape(-1).double()
    observed -= observed.mean(); expected -= expected.mean()
    norm = observed.norm()*expected.norm()
    if not torch.isfinite(norm) or norm <= 0:
        raise ValueError("Degenerate reader observation")
    value = float(torch.dot(observed, expected)/norm)
    if not np.isfinite(value):
        raise ValueError("Nonfinite reader score")
    return value


def read_image(image, detection_keys, assets, cfg):
    """Only RGB, keys and frozen public assets. No original/source/arm/latent input."""
    if image.size != (cfg["image_size"], cfg["image_size"]):
        raise ValueError("Stage A only supports the fixed resolution, without attacks")
    observation = encode_final_rgb_image(image, assets.image_processor, assets.vae)
    return {name: [score_observation(view, key, assets) for key in detection_keys]
        for name, view in (("global", observation), ("local", patch_view(observation, cfg)))}


def quality(clean, marked, cfg):
    a, b = np.asarray(clean).astype(float), np.asarray(marked).astype(float)
    sl = bounds(cfg["image_size"], cfg["patch_size"])
    def psnr(x, y):
        mse = np.mean(((x-y)/255)**2)
        return None if mse == 0 else float(-10*np.log10(mse))
    return {"psnr_db": psnr(a,b), "patch_psnr_db": psnr(a[sl,sl],b[sl,sl]),
        "max_rgb_change": int(np.max(np.abs(a-b))), "identical_rgb": bool(np.array_equal(a,b))}


def initialize(base, synthetic=False):
    cfg = read(HERE/"config.json")
    if synthetic:
        cfg.update(image_size=128, patch_size=48, downsample=1)
    elif not torch.cuda.is_available():
        raise RuntimeError("Select a Colab GPU runtime")
    versions = {}
    for name in ("torch", "diffusers", "transformers", "accelerate", "numpy", "Pillow"):
        try: versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError: versions[name] = "absent"
    if not synthetic and any(versions[n] != v for n,v in {
        "diffusers":"0.35.1", "transformers":"4.56.2", "accelerate":"1.10.1"}.items()):
        raise RuntimeError("Pinned dependency mismatch; rerun setup")
    import cegwm
    package = Path(cegwm.__file__).parent
    identity = {"config":cfg, "mode":"synthetic_engineering_only" if synthetic else "sd35_real",
        "code": {"stage_a.py":sha(__file__), **{name:sha(package/name) for name in MODULES}},
        "versions":versions, "python":platform.python_version(),
        "gpu":torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
        "generation_dtype":"bfloat16" if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else "float16",
        "reader_dtype":"float32", "target_key":TARGET_KEY, "wrong_keys":WRONG_KEYS}
    # JSON canonicalization makes tuple/list identities stable after disk round-trip.
    identity = json.loads(json.dumps(identity))
    root = Path(base)/digest(identity)[:20]; root.mkdir(parents=True, exist_ok=True)
    if (root/"run.json").exists() and read(root/"run.json") != identity:
        raise RuntimeError("Identity mismatch")
    atomic_json(root/"run.json", identity)
    atomic_json(Path(base)/"latest_run.json", {"root":str(root)})
    return root, cfg, identity


def asset_view(vae, processor):
    return FrozenHFPublicAssets(vae, processor,
        "stabilityai/stable-diffusion-3.5-medium:image_processor")


def generate(root, cfg, identity):
    pending = [(s,a) for s in cfg["sources"] for a in ARMS
        if not verified(root/s["id"]/a, "generated.json")]
    if not pending:
        print("All 12 generated RGB files verified; no regeneration.", flush=True); return
    from diffusers import StableDiffusion3Pipeline
    pipe = StableDiffusion3Pipeline.from_pretrained(cfg["model_id"], revision=cfg["model_revision"],
        torch_dtype=torch.bfloat16 if identity["generation_dtype"] == "bfloat16" else torch.float16,
        token=os.environ.get("HF_TOKEN"))
    if any(getattr(pipe,n,None) is None for n in ("text_encoder", "text_encoder_2", "text_encoder_3")):
        raise RuntimeError("All three text encoders are required")
    pipe.enable_model_cpu_offload()
    assets = asset_view(pipe.vae, pipe.image_processor)
    atomic_json(root/"scheduler.json", dict(pipe.scheduler.config))
    for source, arm in pending:
        unit = root/source["id"]/arm; unit.mkdir(parents=True, exist_ok=True)
        try:
            callback = StageACallback(arm, assets, cfg)
            started = time.perf_counter()
            # New generator with the same seed for every arm. No shared scheduler-state shortcut.
            with torch.inference_mode():
                result = pipe(prompt=source["prompt"], negative_prompt="", num_inference_steps=20,
                    guidance_scale=cfg["guidance_scale"], max_sequence_length=cfg["max_sequence_length"],
                    height=cfg["image_size"], width=cfg["image_size"], output_type="pil",
                    generator=torch.Generator("cpu").manual_seed(source["seed"]),
                    callback_on_step_end=callback, callback_on_step_end_tensor_inputs=["latents"])
            trace = callback.finish()
            image = result.images[0]
            if image.mode != "RGB" or image.size != (cfg["image_size"],)*2:
                raise RuntimeError("Unexpected pipeline RGB output")
            image.save(unit/"image.tmp.png"); (unit/"image.tmp.png").replace(unit/"image.png")
            atomic_json(unit/"embedding.json", {**trace, "source":source, "arm":arm,
                "generation_seconds":time.perf_counter()-started})
            record(unit,"generated.json",["image.png","embedding.json"])
            print("Completed generation:",source["id"],arm,flush=True)
        except Exception as error:
            atomic_json(unit/"generation_failure.json", {"type":type(error).__name__, "status":"failed"})
            # Stop this generation stage; evaluate can still report all missing arms.
            raise


def evaluate(root, cfg, assets):
    for source in cfg["sources"]:
        for arm in ARMS:
            unit = root/source["id"]/arm; unit.mkdir(parents=True,exist_ok=True)
            if not verified(unit,"generated.json"):
                continue
            if verified(unit,"readback_complete.json"):
                if read(unit/"readback.json")["rgb_sha256"] != sha(unit/"image.png"):
                    raise RuntimeError("Readback RGB binding mismatch")
                continue
            try:
                with Image.open(unit/"image.png") as image:
                    scores = read_image(image.convert("RGB"), (TARGET_KEY,)+WRONG_KEYS, assets, cfg)
                atomic_json(unit/"readback.json", {"rgb_sha256":sha(unit/"image.png"), "scores":scores})
                record(unit,"readback_complete.json",["readback.json"])
            except Exception as error:
                atomic_json(unit/"readback_failure.json", {"type":type(error).__name__, "status":"failed"})
    return report(root, cfg)


def report(root, cfg):
    import csv
    rows, missing, comparisons = [], [], []
    for source in cfg["sources"]:
        reports = {}
        for arm in ARMS:
            unit = root/source["id"]/arm
            if not verified(unit,"generated.json") or not verified(unit,"readback_complete.json"):
                missing.append({"source_id":source["id"],"arm":arm}); continue
            report_data = read(unit/"readback.json")
            if report_data["rgb_sha256"] != sha(unit/"image.png"):
                raise RuntimeError("Report RGB binding mismatch")
            reports[arm] = report_data["scores"]
            for window, scores in reports[arm].items():
                rows.append({"source_id":source["id"],"arm":arm,"reader":window,
                    "target_score":scores[0],"wrong_max":max(scores[1:]),
                    "target_rank":1+sum(v >= scores[0] for v in scores[1:]),
                    "margin_to_wrong_max":scores[0]-max(scores[1:])})
        for arm in ("global","local"):
            if arm not in reports or "unmarked" not in reports:
                continue
            scores, null = reports[arm][arm], reports["unmarked"][arm]
            with Image.open(root/source["id"]/"unmarked/image.png") as clean, Image.open(root/source["id"]/arm/"image.png") as marked:
                q = quality(clean,marked,cfg)
            comparisons.append({"source_id":source["id"],"arm":arm, **q,
                "target_rank_first":scores[0]>max(scores[1:]),
                "unmarked_target_rank_first":null[0]>max(null[1:]),
                "paired_target_score_gain":scores[0]-null[0],
                "diagnostic_separation":scores[0]>max(scores[1:]) and scores[0]>null[0],
                "quality_screen_pass":(q["psnr_db"] is None or q["psnr_db"]>=38) and
                    (q["patch_psnr_db"] is None or q["patch_psnr_db"]>=32)})
    summary = {"mode":read(root/"run.json")["mode"],"stage":"A_local_zero_angle",
        "status":"completed" if not missing else "incomplete", "planned_sources":len(cfg["sources"]),
        "completed_sources":sum(all(not any(m["source_id"]==s["id"] and m["arm"]==a for m in missing) for a in ARMS) for s in cfg["sources"]),
        "planned_source_arms":len(cfg["sources"])*3,"completed_source_arms":len(rows)//2,
        "missing":missing,"wrong_keys_per_reader":len(WRONG_KEYS),
        "diagnostic_separation_sources":{a:sum(x["diagnostic_separation"] for x in comparisons if x["arm"]==a) for a in ("global","local")},
        "threshold_status":"none_rank_and_paired_diagnostic_only_not_calibrated",
        "scientific_status":"not_established","visual_quality_review":"pending_user_review",
        "automatic_expansion":False}
    atomic_json(root/"summary.json",summary)
    atomic_json(root/"comparisons.json",comparisons)
    for name,data in (("readout.csv",rows),("source_metrics.csv",comparisons)):
        with open(root/name,"w",newline="",encoding="utf-8") as stream:
            if data:
                writer=csv.DictWriter(stream,fieldnames=list(data[0])); writer.writeheader(); writer.writerows(data)
    plot(root,cfg,rows,summary)
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)
    return summary


def plot(root,cfg,rows,summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    prefix="SYNTHETIC ENGINEERING ONLY" if summary["mode"].startswith("synthetic") else "SD3.5 Stage A"
    fig,axes=plt.subplots(len(cfg["sources"]),3,figsize=(10,3*len(cfg["sources"])),squeeze=False)
    sl=bounds(cfg["image_size"],cfg["patch_size"])
    for i,source in enumerate(cfg["sources"]):
        for j,arm in enumerate(ARMS):
            ax=axes[i,j]; ax.axis("off"); ax.set_title(source["id"]+" / "+arm)
            file=root/source["id"]/arm/"image.png"
            if file.exists():
                with Image.open(file) as image: ax.imshow(np.asarray(image)[sl,sl])
            else: ax.text(.1,.5,"Missing / failed")
    fig.suptitle(prefix+" — center patches; fixed source order")
    fig.tight_layout(rect=(0,0,1,.96)); fig.savefig(root/"patches.png",dpi=120); plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for ax,reader in zip(axes,("global","local")):
        subset=[r for r in rows if r["reader"]==reader and r["arm"] in ("unmarked",reader)]
        x=np.arange(len(subset))
        ax.scatter(x,[r["target_score"] for r in subset],label="target key")
        ax.scatter(x,[r["wrong_max"] for r in subset],marker="x",label="maximum of 32 wrong keys")
        ax.set_xticks(x,[r["source_id"]+"/"+r["arm"] for r in subset],rotation=65,ha="right",fontsize=7)
        ax.set_title(reader+" reader"); ax.set_ylabel("CEG frequency correlation"); ax.legend(fontsize=8)
    fig.suptitle(prefix+" — diagnostic scores, no acceptance threshold")
    fig.tight_layout(); fig.savefig(root/"scores.png",dpi=130); plt.close(fig)


class ToyVAE(torch.nn.Module):
    """CPU fixture only: no pretrained model and no scientific interpretation."""
    def __init__(self):
        super().__init__(); self.anchor=torch.nn.Parameter(torch.zeros(()),requires_grad=False)
        self.config=SimpleNamespace(scaling_factor=1.,shift_factor=0.)
    def encode(self,pixels):
        return SimpleNamespace(latent_dist=SimpleNamespace(mode=lambda:pixels))


class ToyProcessor:
    def preprocess(self,image):
        return torch.from_numpy(np.array(image).copy()).permute(2,0,1)[None].float()/127.5-1


def synthetic_generate(root,cfg):
    assets=asset_view(ToyVAE(),ToyProcessor())
    for source in cfg["sources"]:
        for arm in ARMS:
            unit=root/source["id"]/arm; unit.mkdir(parents=True,exist_ok=True)
            if verified(unit,"generated.json"): continue
            generator=torch.Generator().manual_seed(source["seed"])
            z=torch.randn((1,3,cfg["image_size"],cfg["image_size"]),generator=generator)*.15
            callback=StageACallback(arm,assets,cfg)
            for step in range(20):
                z=z*.999
                z=callback(None,step,20-step,{"latents":z})["latents"]
            pixels=((z[0].permute(1,2,0)/2+.5).clamp(0,1)*255).round().byte().numpy()
            Image.fromarray(pixels).save(unit/"image.png")
            atomic_json(unit/"embedding.json",callback.finish())
            record(unit,"generated.json",["image.png","embedding.json"])
    evaluate(root,cfg,assets)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("generate","evaluate","report","synthetic"))
    parser.add_argument("--base",type=Path,required=True)
    args=parser.parse_args(); synthetic=args.stage=="synthetic"
    if synthetic: torch.set_num_threads(2)
    root,cfg,identity=initialize(args.base,synthetic)
    atomic_json(root/"progress.json",{"stage":args.stage,"status":"running"})
    try:
        if synthetic: synthetic_generate(root,cfg)
        elif args.stage=="generate": generate(root,cfg,identity)
        elif args.stage=="report": report(root,cfg)
        else:
            from diffusers import AutoencoderKL
            from diffusers.image_processor import VaeImageProcessor
            vae=AutoencoderKL.from_pretrained(cfg["model_id"],subfolder="vae",revision=cfg["model_revision"],
                torch_dtype=torch.float32,token=os.environ.get("HF_TOKEN")).to("cuda").eval().requires_grad_(False)
            evaluate(root,cfg,asset_view(vae,VaeImageProcessor(vae_scale_factor=8)))
        atomic_json(root/"progress.json",{"stage":args.stage,"status":"completed"})
    except BaseException as error:
        atomic_json(root/"progress.json",{"stage":args.stage,"status":"interrupted_or_error","type":type(error).__name__})
        raise


if __name__=="__main__": main()
