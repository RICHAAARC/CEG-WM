"""Stage B: separately written angle identities, with same-identity upright controls."""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
if (HERE.parent/"angle_sync_stage_a_v1").is_dir():
    sys.path.insert(0,str(HERE.parent/"angle_sync_stage_a_v1"))
import stage_a as a
from cegwm.method.frequency import _inject_frequency_carrier_with_reconstructor
from cegwm.method.hf import inject_hf_carrier, reconstruct_hf_carrier, _spec
from cegwm.runtime.observation import encode_final_rgb_image

CHANNELS=(-10,0,10)
KEYS={0:a.TARGET_KEY, **{c:a.digest({"base":a.TARGET_KEY,"site":"center","angle_channel":c}) for c in (-10,10)}}
READER_KEYS=tuple(KEYS[c] for c in CHANNELS)+a.WRONG_KEYS


def arms():
    return [{"id":"unmarked","channel":None,"pre_angle":0,"role":"null"},
        {"id":"zero","channel":0,"pre_angle":0,"role":"prerotated_and_upright_same_output"}]+[
        {"id":f"{role}_{c:+d}","channel":c,"pre_angle":-c if role=="prerotated" else 0,"role":role}
        for c in (-10,10) for role in ("upright","prerotated")]


def arm_for(channel, role):
    return "zero" if channel==0 else f"{role}_{channel:+d}"


def angle_name(angle):
    return f"angle_{angle:+03d}"


def rotate_carrier(carrier, degrees):
    """Positive is visual CCW, matching PIL.Image.rotate; rotate each channel spatially."""
    if degrees==0:
        return carrier
    r=math.radians(degrees); cosine,sine=math.cos(r),math.sin(r)
    # affine_grid maps output coordinates to input coordinates; image y points down.
    matrix=carrier.new_tensor([[cosine,-sine,0],[sine,cosine,0]])[None]
    grid=F.affine_grid(matrix.expand(carrier.shape[0],-1,-1),carrier.shape,align_corners=False)
    return F.grid_sample(carrier,grid,mode="bicubic",padding_mode="zeros",align_corners=False)


def inject_local(patch,key,pre_angle,assets):
    if pre_angle==0:
        result,budget=inject_hf_carrier(patch,key,assets)
        return result,budget,{"rotated_carrier_l2_before_normalization":1.,"zero_rotation_exact_original":True}
    stats={}
    def reconstructor(k,shape,spec,*,dtype,device):
        original=reconstruct_hf_carrier(k,shape,assets,dtype=dtype,device=device)
        rotated=rotate_carrier(original,pre_angle)
        norm=float(rotated.double().norm())
        if not math.isfinite(norm) or norm<=0:
            raise RuntimeError("Degenerate rotated carrier")
        stats.update(rotated_carrier_l2_before_normalization=norm,
            cosine_to_upright=float((rotated.double()*original.double()).sum()/(rotated.double().norm()*original.double().norm())),
            zero_rotation_exact_original=False)
        return rotated
    # Original CEG projector normalizes AFTER rotation and enforces actual-dtype 0.012 budget.
    result,budget=_inject_frequency_carrier_with_reconstructor(patch,key,_spec(assets),reconstructor)
    return result,budget,stats


class StageBCallback:
    tensor_inputs=("latents",)
    def __init__(self,arm,assets,cfg):
        self.arm,self.assets,self.cfg=arm,assets,cfg
        self.steps=[]; self.measurement=None
    def __call__(self,pipeline,step_index,timestep,kwargs):
        if step_index!=len(self.steps): raise RuntimeError("Unexpected callback order")
        self.steps.append(step_index)
        if step_index!=18 or self.arm["channel"] is None: return kwargs
        z=kwargs["latents"]; patch=a.patch_view(z,self.cfg)
        injected,budget,stats=inject_local(patch,KEYS[self.arm["channel"]],self.arm["pre_angle"],self.assets)
        result=z.clone(); a.patch_view(result,self.cfg).copy_(injected)
        self.measurement={"budget":asdict(budget),"whole_latent_relative_l2":float((result.double()-z.double()).norm()/z.double().norm()),
            "pre_angle_ccw":self.arm["pre_angle"],"channel_label":self.arm["channel"],**stats}
        return dict(kwargs,latents=result)
    def finish(self):
        if self.steps!=list(range(20)): raise RuntimeError("Full 20 steps including post-injection step 19 required")
        if self.arm["channel"] is not None and self.measurement is None: raise RuntimeError("Missing injection")
        return {"callback_steps":self.steps,"injection":self.measurement,"optimization_updates":0}


def attack(image,angle):
    if angle==0: return image.copy()
    return image.rotate(angle,resample=Image.Resampling.BICUBIC,expand=False,fillcolor=(128,128,128))


def read_image(image,detection_keys,assets,cfg):
    """No angle, arm, original RGB, source identity or embed latent is accepted."""
    if image.mode!="RGB" or image.size!=(cfg["image_size"],)*2: raise ValueError("Invalid reader RGB")
    observed=encode_final_rgb_image(image,assets.image_processor,assets.vae)
    patch=a.patch_view(observed,cfg)
    return [a.score_observation(patch,key,assets) for key in detection_keys]


def initialize(base,synthetic=False):
    cfg=a.read(HERE/"config.json")
    if (cfg["generation_steps"],cfg["injection_step_zero_based"],cfg["local_relative_l2"])!=(20,18,.012):
        raise ValueError("Stage A sampling and local budget must be preserved")
    if cfg["channel_angles"]!=list(CHANNELS): raise ValueError("Frozen channel roster differs")
    if synthetic: cfg.update(image_size=128,patch_size=48,downsample=1)
    elif not torch.cuda.is_available(): raise RuntimeError("Select a Colab GPU runtime")
    versions={}
    for name in ("torch","diffusers","transformers","accelerate","numpy","Pillow"):
        try: versions[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError: versions[name]="absent"
    if not synthetic and any(versions[n]!=v for n,v in {"diffusers":"0.35.1","transformers":"4.56.2","accelerate":"1.10.1"}.items()):
        raise RuntimeError("Pinned dependency mismatch")
    import cegwm
    package=Path(cegwm.__file__).parent
    identity={"mode":"synthetic_engineering_only" if synthetic else "sd35_real", "stage":"B_separate_angle_channels",
        "config":cfg,"arms":arms(),"reader_keys":READER_KEYS,
        "code":{"stage_b.py":a.sha(__file__),"stage_a_helpers":a.sha(a.__file__),**{n:a.sha(package/n) for n in a.MODULES}},
        "versions":versions,"python":platform.python_version(),
        "gpu":torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
        "generation_dtype":"bfloat16" if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else "float16",
        "reader_dtype":"float32"}
    identity=json.loads(json.dumps(identity))
    root=Path(base)/a.digest(identity)[:20]; root.mkdir(parents=True,exist_ok=True)
    if (root/"run.json").exists() and a.read(root/"run.json")!=identity: raise RuntimeError("Identity mismatch")
    a.atomic_json(root/"run.json",identity); a.atomic_json(Path(base)/"latest_run.json",{"root":str(root)})
    return root,cfg,identity


def save_image(path,image):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(".tmp.png"); image.save(temp); temp.replace(path)


def generate(root,cfg,identity):
    pending=[(s,arm) for s in cfg["sources"] for arm in arms() if not a.verified(root/s["id"]/arm["id"],"generated.json")]
    if not pending: print("All 24 unique RGB outputs verified; generation skipped.",flush=True); return
    from diffusers import StableDiffusion3Pipeline
    pipe=StableDiffusion3Pipeline.from_pretrained(cfg["model_id"],revision=cfg["model_revision"],
        torch_dtype=torch.bfloat16 if identity["generation_dtype"]=="bfloat16" else torch.float16,token=os.environ.get("HF_TOKEN"))
    if any(getattr(pipe,n,None) is None for n in ("text_encoder","text_encoder_2","text_encoder_3")):
        raise RuntimeError("All three text encoders required")
    pipe.enable_model_cpu_offload(); assets=a.asset_view(pipe.vae,pipe.image_processor)
    a.atomic_json(root/"scheduler.json",dict(pipe.scheduler.config))
    for source,arm in pending:
        unit=root/source["id"]/arm["id"]; unit.mkdir(parents=True,exist_ok=True)
        try:
            callback=StageBCallback(arm,assets,cfg); started=time.perf_counter()
            with torch.inference_mode():
                result=pipe(prompt=source["prompt"],negative_prompt="",num_inference_steps=20,
                    guidance_scale=cfg["guidance_scale"],max_sequence_length=cfg["max_sequence_length"],
                    height=cfg["image_size"],width=cfg["image_size"],output_type="pil",
                    generator=torch.Generator("cpu").manual_seed(source["seed"]),
                    callback_on_step_end=callback,callback_on_step_end_tensor_inputs=["latents"])
            trace=callback.finish(); image=result.images[0]
            if image.mode!="RGB" or image.size!=(cfg["image_size"],)*2: raise RuntimeError("Invalid pipeline RGB")
            save_image(unit/"image.png",image)
            a.atomic_json(unit/"embedding.json",{**trace,"source":source,"arm":arm,"generation_seconds":time.perf_counter()-started})
            a.record(unit,"generated.json",["image.png","embedding.json"])
            print("Generated",source["id"],arm["id"],flush=True)
        except Exception as error:
            a.atomic_json(unit/"generation_failure.json",{"status":"failed","type":type(error).__name__}); raise


def condition_verified(unit,angle):
    dest=unit/angle_name(angle)
    if not a.verified(dest,"complete.json"): return False
    data=a.read(dest/"readback.json")
    if data["source_rgb_sha256"]!=a.sha(unit/"image.png") or data["attack_angle"]!=angle:
        raise RuntimeError("Attack/source binding mismatch")
    return True


def evaluate(root,cfg,assets):
    for source in cfg["sources"]:
        for arm in arms():
            unit=root/source["id"]/arm["id"]
            if not a.verified(unit,"generated.json"): continue
            for angle in cfg["attack_angles"]:
                if condition_verified(unit,angle): continue
                dest=unit/angle_name(angle); dest.mkdir(parents=True,exist_ok=True)
                try:
                    with Image.open(unit/"image.png") as image: attacked=attack(image.convert("RGB"),angle)
                    scores=read_image(attacked,READER_KEYS,assets,cfg)
                    save_image(dest/"attacked.png",attacked)
                    a.atomic_json(dest/"readback.json",{"source_rgb_sha256":a.sha(unit/"image.png"),
                        "attack_angle":angle,"scores":scores,"reader_angle_search":False})
                    a.record(dest,"complete.json",["readback.json","attacked.png"])
                except Exception as error:
                    a.atomic_json(dest/"failure.json",{"status":"failed","type":type(error).__name__})
                    if isinstance(error,torch.cuda.OutOfMemoryError): torch.cuda.empty_cache()
            print("Evaluated",source["id"],arm["id"],flush=True)
    return report(root,cfg)


def peak_summary(points,expected,tolerance):
    if not points: return {"peak_angles":[],"peak_in_expected_window":False}
    maximum=max(score for angle,score in points)
    peaks=[angle for angle,score in points if math.isclose(score,maximum,rel_tol=0.,abs_tol=1e-9)]
    # Broad equal peaks are not silently resolved in favor of the expected label.
    return {"peak_angles":peaks,"peak_in_expected_window":all(abs(v-expected)<=tolerance for v in peaks)}


def write_csv(path,rows):
    with open(path,"w",newline="",encoding="utf-8") as stream:
        if rows:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def report(root,cfg):
    records={}; missing=[]; missing_generations=[]; qualities=[]
    for source in cfg["sources"]:
        for arm in arms():
            unit=root/source["id"]/arm["id"]
            generated=a.verified(unit,"generated.json")
            if not generated: missing_generations.append({"source_id":source["id"],"arm":arm["id"]})
            for angle in cfg["attack_angles"]:
                key=(source["id"],arm["id"],angle)
                if generated and condition_verified(unit,angle):
                    records[key]=a.read(unit/angle_name(angle)/"readback.json")["scores"]
                else: missing.append({"source_id":source["id"],"arm":arm["id"],"angle":angle})
            null=root/source["id"]/"unmarked"
            if generated and arm["channel"] is not None and a.verified(null,"generated.json"):
                with Image.open(null/"image.png") as clean, Image.open(unit/"image.png") as marked:
                    q=a.quality(clean,marked,cfg)
                qualities.append({"source_id":source["id"],"arm":arm["id"],**q,
                    "quality_screen_pass":(q["psnr_db"] is None or q["psnr_db"]>=38) and
                        (q["patch_psnr_db"] is None or q["patch_psnr_db"]>=32)})
    rows=[]; curves=[]; paired=[]
    for source in cfg["sources"]:
        sid=source["id"]
        for arm in arms():
            for angle in cfg["attack_angles"]:
                scores=records.get((sid,arm["id"],angle))
                if scores is None: continue
                for i,channel in enumerate(CHANNELS):
                    other=max(v for j,v in enumerate(scores[:3]) if j!=i)
                    null=records.get((sid,"unmarked",angle))
                    rows.append({"source_id":sid,"arm":arm["id"],"embedded_channel":arm["channel"],
                        "pre_angle":arm["pre_angle"],"attack_angle":angle,"reader_channel":channel,
                        "score":scores[i],"wrong_max":max(scores[3:]),"other_channel_max":other,
                        "rank_among_35":1+sum(v>=scores[i] for j,v in enumerate(scores) if j!=i),
                        "paired_null_gain":None if null is None else scores[i]-null[i]})
            if arm["channel"] is None: continue
            channel=arm["channel"]; idx=CHANNELS.index(channel)
            expected=channel if arm["role"]=="prerotated" else 0
            points=[(angle,records[(sid,arm["id"],angle)][idx]) for angle in cfg["attack_angles"] if (sid,arm["id"],angle) in records]
            complete=len(points)==len(cfg["attack_angles"])
            at_target=records.get((sid,arm["id"],expected)); null=records.get((sid,"unmarked",expected))
            curve={"source_id":sid,"arm":arm["id"],"channel":channel,"expected_peak":expected,
                "complete":complete,"observed_conditions":len(points),**peak_summary(points,expected,cfg["peak_tolerance_degrees"]),
                "target_angle_rank_first":None if at_target is None else at_target[idx]>max(v for j,v in enumerate(at_target) if j!=idx),
                "target_angle_paired_gain":None if at_target is None or null is None else at_target[idx]-null[idx]}
            if not complete: curve["peak_in_expected_window"]=None
            curves.append(curve)
        for channel in (-10,10):
            pre=arm_for(channel,"prerotated"); upright=arm_for(channel,"upright"); idx=CHANNELS.index(channel)
            keys=[(sid,pre,channel),(sid,upright,channel),(sid,pre,0),(sid,upright,0)]
            available=all(k in records for k in keys)
            values=[records[k][idx] for k in keys] if available else [None]*4
            gain_label=None if not available else values[0]-values[1]
            gain_zero=None if not available else values[2]-values[3]
            paired.append({"source_id":sid,"channel":channel,"complete_four_conditions":available,
                "pre_minus_upright_at_label":gain_label,"pre_minus_upright_at_zero":gain_zero,
                "difference_of_differences":None if not available else gain_label-gain_zero})
    count=len(cfg["sources"]); planned=count*len(arms())*len(cfg["attack_angles"])
    precurves=[c for c in curves if c["channel"]!=0 and c["arm"].startswith("prerotated")]
    zerocurves=[c for c in curves if c["channel"]==0]
    uprightcurves=[c for c in curves if c["arm"].startswith("upright")]
    summary={"mode":a.read(root/"run.json")["mode"],"stage":"B_separate_angle_channels",
        "status":"completed" if not missing else "incomplete", "planned_sources":count,
        "completed_sources":sum(not any(m["source_id"]==s["id"] for m in missing) for s in cfg["sources"]),
        "planned_unique_generated_images":count*len(arms()),"completed_unique_generated_images":count*len(arms())-len(missing_generations),
        "planned_unique_marked_conditions":count*(len(arms())-1)*len(cfg["attack_angles"]),
        "planned_unmarked_conditions":count*len(cfg["attack_angles"]),"completed_unique_conditions":len(records),
        "planned_unique_conditions":planned,"missing_generations":missing_generations,"missing_conditions":missing,
        "planned_nonzero_prerotated_curves":2*count,
        "nonzero_prerotated_complete_curves":sum(c["complete"] for c in precurves),
        "nonzero_prerotated_peak_in_label_window":sum(c["complete"] and c["peak_in_expected_window"] is True for c in precurves),
        "nonzero_prerotated_rank_first_at_label":sum(c["target_angle_rank_first"] is True for c in precurves),
        "planned_zero_channel_curves":count,
        "zero_channel_complete_curves":sum(c["complete"] for c in zerocurves),
        "zero_channel_peak_near_zero":sum(c["complete"] and c["peak_in_expected_window"] is True for c in zerocurves),
        "zero_channel_rank_first_at_zero":sum(c["target_angle_rank_first"] is True for c in zerocurves),
        "planned_nonzero_upright_control_curves":2*count,
        "upright_controls_peak_near_zero":sum(c["complete"] and c["peak_in_expected_window"] is True for c in uprightcurves),
        "upright_controls_rank_first_at_zero":sum(c["target_angle_rank_first"] is True for c in uprightcurves),
        "planned_same_identity_nonzero_pairs":2*count,
        "positive_pre_rotation_advantage_at_label":sum(p["pre_minus_upright_at_label"] is not None and p["pre_minus_upright_at_label"]>0 for p in paired),
        "positive_direction_difference_of_differences":sum(p["difference_of_differences"] is not None and p["difference_of_differences"]>0 for p in paired),
        "planned_marked_quality_pairs":count*(len(arms())-1),"completed_marked_quality_pairs":len(qualities),
        "marked_quality_screen_pass":sum(q["quality_screen_pass"] for q in qualities),
        "zero_channel_control":"same physical output, counted once", "wrong_keys":32,"candidate_channel_identities":3,
        "threshold_status":"none_response_diagnostic_not_calibrated","scientific_status":"not_established",
        "visual_quality_review":"pending_user_review","automatic_expansion":False}
    a.atomic_json(root/"summary.json",summary); a.atomic_json(root/"curves.json",curves)
    a.atomic_json(root/"paired_controls.json",paired)
    write_csv(root/"readout.csv",rows); write_csv(root/"source_metrics.csv",qualities)
    write_csv(root/"paired_controls.csv",paired)
    plot(root,cfg,rows)
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)
    return summary


def plot(root,cfg,rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    prefix="SYNTHETIC ENGINEERING ONLY" if a.read(root/"run.json")["mode"].startswith("synthetic") else "SD3.5 Stage B"
    for source in cfg["sources"]:
        sid=source["id"]; fig,axes=plt.subplots(1,3,figsize=(15,4),sharey=True)
        for ax,channel in zip(axes,CHANNELS):
            definitions=[(arm_for(channel,"prerotated"),"pre-rotated" if channel else "zero: shared pre/control","#2166ac","-"),
                ("unmarked","unmarked, same identity","#666666",":")]
            if channel: definitions.insert(1,(arm_for(channel,"upright"),"same identity, upright","#b2182b","--"))
            for arm,label,color,style in definitions:
                rs=[r for r in rows if r["source_id"]==sid and r["arm"]==arm and r["reader_channel"]==channel]
                index={r["attack_angle"]:r["score"] for r in rs}
                # Missing units leave gaps; no curve is drawn across a missing condition.
                ax.plot(cfg["attack_angles"],[index.get(x,np.nan) for x in cfg["attack_angles"]],style,color=color,label=label,marker=".")
            ax.axvline(channel,color="#999999",linewidth=.8,label="expected pre-rotation peak")
            ax.set_title(f"{sid} / channel {channel:+d}"); ax.set_xlabel("Attack angle (degrees, CCW)")
            ax.set_ylabel("Upright-code correlation"); ax.legend(fontsize=7); ax.grid(alpha=.2)
        fig.suptitle(prefix+" — fixed upright reader, no angle search")
        fig.tight_layout(); fig.savefig(root/f"{sid}_responses.png",dpi=130); plt.close(fig)
        fig,axes=plt.subplots(1,6,figsize=(15,3)); sl=a.bounds(cfg["image_size"],cfg["patch_size"])
        for ax,arm in zip(axes,arms()):
            file=root/sid/arm["id"]/"image.png"; ax.axis("off"); ax.set_title(arm["id"],fontsize=9)
            if file.exists():
                with Image.open(file) as image: ax.imshow(np.asarray(image)[sl,sl])
            else: ax.text(.1,.5,"Missing")
        fig.suptitle(prefix+" — "+sid+" / original center patches")
        fig.tight_layout(); fig.savefig(root/f"{sid}_patches.png",dpi=130); plt.close(fig)


def synthetic_generate(root,cfg):
    assets=a.asset_view(a.ToyVAE(),a.ToyProcessor())
    for source in cfg["sources"]:
        for arm in arms():
            unit=root/source["id"]/arm["id"]; unit.mkdir(parents=True,exist_ok=True)
            if a.verified(unit,"generated.json"): continue
            z=torch.randn((1,3,cfg["image_size"],cfg["image_size"]),generator=torch.Generator().manual_seed(source["seed"]))* .15
            cb=StageBCallback(arm,assets,cfg)
            for step in range(20): z=cb(None,step,20-step,{"latents":z*.999})["latents"]
            pixels=((z[0].permute(1,2,0)/2+.5).clamp(0,1)*255).round().byte().numpy()
            save_image(unit/"image.png",Image.fromarray(pixels)); a.atomic_json(unit/"embedding.json",cb.finish())
            a.record(unit,"generated.json",["image.png","embedding.json"])
    return evaluate(root,cfg,assets)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("generate","evaluate","report","synthetic")); parser.add_argument("--base",required=True,type=Path)
    args=parser.parse_args(); synthetic=args.stage=="synthetic"
    if synthetic: torch.set_num_threads(2)
    root,cfg,identity=initialize(args.base,synthetic)
    a.atomic_json(root/"progress.json",{"stage":args.stage,"status":"running"})
    try:
        if synthetic: synthetic_generate(root,cfg)
        elif args.stage=="generate": generate(root,cfg,identity)
        elif args.stage=="report": report(root,cfg)
        else:
            from diffusers import AutoencoderKL
            from diffusers.image_processor import VaeImageProcessor
            vae=AutoencoderKL.from_pretrained(cfg["model_id"],subfolder="vae",revision=cfg["model_revision"],
                torch_dtype=torch.float32,token=os.environ.get("HF_TOKEN")).to("cuda").eval().requires_grad_(False)
            evaluate(root,cfg,a.asset_view(vae,VaeImageProcessor(vae_scale_factor=8)))
        a.atomic_json(root/"progress.json",{"stage":args.stage,"status":"completed"})
    except BaseException as error:
        a.atomic_json(root/"progress.json",{"stage":args.stage,"status":"interrupted_or_error","type":type(error).__name__}); raise


if __name__=="__main__": main()
