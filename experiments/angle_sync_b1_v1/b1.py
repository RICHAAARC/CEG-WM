"""Read-only replay of saved Stage B RGB. No generation, fitting or embedding entrypoint."""
from __future__ import annotations
import argparse
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import sys

import numpy as np
from PIL import Image
import torch

HERE=Path(__file__).resolve().parent
if (HERE.parent/"angle_sync_stage_b_v1").is_dir():
    sys.path.insert(0,str(HERE.parent/"angle_sync_stage_b_v1"))
import stage_b as b
a=b.a
from readers import FeatureBank,READERS
from cegwm.method.hf import reconstruct_hf_carrier
from cegwm.runtime.observation import encode_final_rgb_image


def make_bank(cfg,settings,channels):
    assets=a.asset_view(a.ToyVAE(),a.ToyProcessor()) # Only carrier reconstruction uses these placeholders.
    n=cfg["patch_size"]//cfg["downsample"]
    carriers=torch.cat([reconstruct_hf_carrier(k,(1,channels,n,n),assets,dtype=torch.float32,device="cpu") for k in b.READER_KEYS])
    return FeatureBank(carriers,settings),carriers


def initialize(source,base,fixture=False):
    source=Path(source).resolve(); base=Path(base).resolve()
    if base==source or base.is_relative_to(source): raise ValueError("Output must not be inside source Stage B run")
    settings=a.read(HERE/"config.json"); original=a.read(source/"run.json")
    source_id=a.digest(original)[:20]
    if not fixture and source_id!=settings["expected_source_run_id"]:
        raise ValueError("Expected frozen Stage B run bbc0aff48318fe805c79; source identity differs")
    if original.get("stage")!="B_separate_angle_channels": raise ValueError("Not a Stage B run")
    if original["reader_keys"]!=list(b.READER_KEYS) or original["arms"]!=b.arms(): raise ValueError("Reader/arm identities differ")
    if original["mode"]!=("synthetic_engineering_only" if fixture else "sd35_real"): raise ValueError("Mode mismatch")
    cfg=original["config"]
    if (cfg["generation_steps"],cfg["injection_step_zero_based"],cfg["local_relative_l2"])!=(20,18,.012): raise ValueError("Wrong source protocol")
    versions={}
    for name in ("torch","numpy","Pillow","diffusers","transformers","accelerate"):
        try: versions[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError: versions[name]="absent"
    import cegwm
    package=Path(cegwm.__file__).parent
    identity={"stage":"B1_readers_only","source_run_id":source_id,"source_run_sha256":a.sha(source/"run.json"),
        "source_path":str(source),"settings":settings,"fixture":fixture,"versions":versions,
        "python":platform.python_version(),"gpu":torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
        "reader_dtype":"float32","feature_statistics_device":"cpu_float64",
        "code":{"b1":a.sha(__file__),"readers":a.sha(HERE/"readers.py"),"stage_b":a.sha(b.__file__),"stage_a":a.sha(a.__file__),
                **{n:a.sha(package/n) for n in a.MODULES}}}
    root=base/a.digest(identity)[:20]; root.mkdir(parents=True,exist_ok=True)
    if (root/"run.json").exists() and a.read(root/"run.json")!=identity: raise RuntimeError("Identity collision")
    a.atomic_json(root/"run.json",identity); a.atomic_json(base/"latest_run.json",{"root":str(root)})
    return root,cfg,settings,identity


def audit(source,root,cfg):
    """Read known Stage B manifests and bytes; never repair or regenerate source files."""
    items=[]
    for s in cfg["sources"]:
        for arm in b.arms():
            unit=source/s["id"]/arm["id"]
            generation_error=None
            try:
                if not a.verified(unit,"generated.json"): raise FileNotFoundError("Missing generated manifest")
            except Exception as error: generation_error=type(error).__name__+": "+str(error)
            for angle in cfg["attack_angles"]:
                relative=Path(s["id"])/arm["id"]/b.angle_name(angle)
                item={"source_id":s["id"],"arm":arm["id"],"angle":angle,"relative":relative.as_posix()}
                try:
                    if generation_error: raise RuntimeError(generation_error)
                    if not b.condition_verified(unit,angle): raise FileNotFoundError("Missing Stage B condition")
                    dest=source/relative; record=a.read(dest/"readback.json")
                    if len(record["scores"])!=len(b.READER_KEYS) or not all(math.isfinite(v) for v in record["scores"]):
                        raise ValueError("Invalid original scores")
                    item.update(status="available",binding={"attacked_sha256":a.sha(dest/"attacked.png"),
                        "readback_sha256":a.sha(dest/"readback.json"),"original_sha256":a.sha(unit/"image.png")})
                except Exception as error: item.update(status="missing_or_invalid",error=str(error))
                items.append(item)
            print("Audited source RGB:",s["id"],arm["id"],flush=True)
    a.atomic_json(root/"input_manifest.json",items)
    return items


def output_verified(root,item):
    dest=root/"conditions"/item["relative"]
    if not a.verified(dest,"complete.json"): return False
    if a.read(dest/"scores.json")["binding"]!=item["binding"]: raise RuntimeError("Cached source binding changed")
    return True


def observe_image(image,assets,cfg):
    if image.mode!="RGB" or image.size!=(cfg["image_size"],)*2: raise ValueError("Invalid saved RGB")
    return a.patch_view(encode_final_rgb_image(image,assets.image_processor,assets.vae),cfg).float().cpu()


def compare(source,root,cfg,settings,items,fixture=False,assets=None):
    pending=[item for item in items if item["status"]=="available" and not output_verified(root,item)]
    if pending and assets is None:
        if fixture: assets=a.asset_view(a.ToyVAE(),a.ToyProcessor())
        else:
            if not torch.cuda.is_available(): raise RuntimeError("Choose GPU for saved-RGB VAE readback")
            from diffusers import AutoencoderKL
            from diffusers.image_processor import VaeImageProcessor
            vae=AutoencoderKL.from_pretrained(cfg["model_id"],subfolder="vae",revision=cfg["model_revision"],
                torch_dtype=torch.float32,token=os.environ.get("HF_TOKEN")).to("cuda").eval().requires_grad_(False)
            assets=a.asset_view(vae,VaeImageProcessor(vae_scale_factor=8))
    bank,_=make_bank(cfg,settings,3 if fixture else 16)
    for i,item in enumerate(pending):
        dest=root/"conditions"/item["relative"]; dest.mkdir(parents=True,exist_ok=True)
        try:
            original=source/item["relative"]
            if a.sha(original/"attacked.png")!=item["binding"]["attacked_sha256"] or a.sha(original/"readback.json")!=item["binding"]["readback_sha256"]:
                raise RuntimeError("Source changed after audit")
            with Image.open(original/"attacked.png") as image: observation=observe_image(image,assets,cfg)
            scores,weights=bank.score(observation)
            old=a.read(original/"readback.json")["scores"]
            replay_error=max(abs(x-y) for x,y in zip(scores["original"],old))
            torch.save(observation,dest/"observed_patch.tmp.pt"); (dest/"observed_patch.tmp.pt").replace(dest/"observed_patch.pt")
            a.atomic_json(dest/"scores.json",{"binding":item["binding"],"scores":scores,"weight_diagnostics":weights,
                "baseline_max_abs_error":replay_error,"baseline_replay_pass":replay_error<=settings["baseline_replay_atol"],
                "observation_origin":"frozen VAE encoding of saved attacked RGB; not embedding latent"})
            a.record(dest,"complete.json",["observed_patch.pt","scores.json"])
        except Exception as error:
            a.atomic_json(dest/"failure.json",{"type":type(error).__name__,"status":"failed"})
            print("Readback failed:",item["relative"],type(error).__name__,flush=True)
            if isinstance(error,torch.cuda.OutOfMemoryError): torch.cuda.empty_cache()
        if i%13==12 or i==len(pending)-1: print("Saved-RGB comparison",i+1,"/",len(pending),flush=True)
    return report(root,cfg,settings,items)


def carrier_roundtrip(root,cfg,settings,channels=16):
    """Model-free geometry diagnostic; no RGB generation or VAE encode/decode."""
    bank,carriers=make_bank(cfg,settings,channels)
    rows=[]; fields=[]
    for idx,label in enumerate(b.CHANNELS):
        original=carriers[idx:idx+1]
        rotated=b.rotate_carrier(original,-label)
        pre_norm=float(rotated.double().norm())
        rotated=rotated/pre_norm
        for angle in cfg["attack_angles"]:
            returned=b.rotate_carrier(rotated,angle)
            score,_=bank.score(returned)
            rows.append({"channel":label,"attack_angle":angle,"original_reader_score":score["original"][idx]})
        returned=b.rotate_carrier(rotated,label)
        feature_score,_=bank.score(returned)
        cosine=float((original.double()*returned.double()).sum()/(original.double().norm()*returned.double().norm()))
        fields.append({"channel":label,"pre_rotation_norm_before_renormalization":pre_norm,
            "return_norm_after_unit_pre_carrier":float(returned.double().norm()),"spatial_cosine_after_roundtrip":cosine,
            "original_reader_matched_score_after_roundtrip":feature_score["original"][idx],
            "latent_channels":channels,"latent_patch_side":original.shape[-1]})
    a.atomic_json(root/"carrier_roundtrip.json",{"scope":"carrier-only CPU, no model, no image detection evidence",
        "write_budget_changed":False,"results":fields})
    b.write_csv(root/"carrier_roundtrip_curves.csv",rows)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(9,4))
    for label,color in zip(b.CHANNELS,("#2166ac","#4d9221","#b2182b")):
        values=[r for r in rows if r["channel"]==label]
        ax.plot([r["attack_angle"] for r in values],[r["original_reader_score"] for r in values],".-",color=color,label=f"channel {label:+d}")
    ax.set(xlabel="Return rotation (degrees, CCW)",ylabel="Original reader correlation",title="CARRIER-ONLY CPU diagnostic — no image/model evidence")
    ax.legend(); ax.grid(alpha=.2); fig.tight_layout(); fig.savefig(root/"carrier_roundtrip.png",dpi=140); plt.close(fig)
    return fields


def report(root,cfg,settings,items):
    records={}; missing=[]; replay=[]
    for item in items:
        key=(item["source_id"],item["arm"],item["angle"])
        if item["status"]!="available" or not output_verified(root,item): missing.append(item); continue
        entry=a.read(root/"conditions"/item["relative"]/"scores.json")
        records[key]=entry["scores"]; replay.append(entry["baseline_max_abs_error"])
    curves=[]; pairs=[]; rows=[]; comparison=[]
    n=len(cfg["sources"])
    for reader in READERS:
        for s in cfg["sources"]:
            sid=s["id"]
            for arm in b.arms():
                points=[]
                for angle in cfg["attack_angles"]:
                    scores=records.get((sid,arm["id"],angle),{}).get(reader)
                    if scores is None: continue
                    for idx,label in enumerate(b.CHANNELS):
                        rows.append({"reader":reader,"source_id":sid,"arm":arm["id"],"attack_angle":angle,
                            "reader_channel":label,"score":scores[idx],"wrong_max":max(scores[3:]),
                            "rank_35":1+sum(v>=scores[idx] for j,v in enumerate(scores) if j!=idx)})
                    if arm["channel"] is not None: points.append((angle,scores[b.CHANNELS.index(arm["channel"])]))
                if arm["channel"] is None: continue
                label=arm["channel"]; idx=b.CHANNELS.index(label)
                expected=label if arm["role"]=="prerotated" else 0
                scores=records.get((sid,arm["id"],expected),{}).get(reader)
                complete=len(points)==len(cfg["attack_angles"])
                peak=b.peak_summary(points,expected,cfg["peak_tolerance_degrees"])
                if not complete: peak["peak_in_expected_window"]=None
                curves.append({"reader":reader,"source_id":sid,"arm":arm["id"],"channel":label,"complete":complete,**peak,
                    "rank_first_at_expected":None if scores is None else scores[idx]>max(v for j,v in enumerate(scores) if j!=idx)})
            for label in (-10,10):
                idx=b.CHANNELS.index(label)
                keys=[(sid,b.arm_for(label,role),angle) for role,angle in (("prerotated",label),("upright",label),("prerotated",0),("upright",0))]
                values=[records.get(key,{}).get(reader) for key in keys]
                complete=all(v is not None for v in values)
                gain=values[0][idx]-values[1][idx] if complete else None
                did=gain-(values[2][idx]-values[3][idx]) if complete else None
                pairs.append({"reader":reader,"source_id":sid,"channel":label,"complete":complete,
                    "pre_minus_upright_at_label":gain,"difference_of_differences":did})
        pre=[c for c in curves if c["reader"]==reader and c["arm"].startswith("prerotated")]
        zero=[c for c in curves if c["reader"]==reader and c["channel"]==0]
        upright=[c for c in curves if c["reader"]==reader and c["arm"].startswith("upright")]
        paired=[p for p in pairs if p["reader"]==reader]
        nulls=[scores[reader] for (sid,arm,angle),scores in records.items() if arm=="unmarked"]
        comparison.append({"reader":reader,"planned_prerotated_nonzero_curves":2*n,"complete_prerotated_curves":sum(c["complete"] for c in pre),
            "peak_in_label_window":sum(c["peak_in_expected_window"] is True for c in pre),
            "rank_first_at_label":sum(c["rank_first_at_expected"] is True for c in pre),
            "joint_peak_and_rank":sum(c["complete"] and c["peak_in_expected_window"] is True and c["rank_first_at_expected"] is True for c in pre),
            "planned_zero_curves":n,"zero_peak_near_zero":sum(c["peak_in_expected_window"] is True for c in zero),
            "zero_rank_first":sum(c["rank_first_at_expected"] is True for c in zero),
            "planned_upright_nonzero_curves":2*n,"upright_peak_near_zero":sum(c["peak_in_expected_window"] is True for c in upright),
            "upright_rank_first":sum(c["rank_first_at_expected"] is True for c in upright),
            "positive_pre_rotation_advantage":sum(p["pre_minus_upright_at_label"] is not None and p["pre_minus_upright_at_label"]>0 for p in paired),
            "planned_unmarked_conditions":n*len(cfg["attack_angles"]),"completed_unmarked_conditions":len(nulls),
            "unmarked_any_channel_beats_32_wrong":sum(max(v[:3])>max(v[3:]) for v in nulls)})
    identity=a.read(root/"run.json")
    summary={"stage":"B1_saved_RGB_reader_comparison","mode":"synthetic_engineering_only" if identity["fixture"] else "sd35_saved_RGB",
        "source_run_id":identity["source_run_id"],"status":"completed" if not missing else "incomplete",
        "planned_sources":n,"planned_unique_conditions":len(items),"completed_unique_conditions":len(records),"missing_conditions":missing,
        "baseline_replay_atol":settings["baseline_replay_atol"],"baseline_max_abs_error":max(replay) if replay else None,
        "baseline_replay_pass":bool(replay) and not missing and max(replay)<=settings["baseline_replay_atol"],
        "reader_comparison":comparison,"newly_generated_images":0,"training_updates":0,"source_read_only":True,
        "selection":"all candidates reported; no automatic winner or retuning",
        "threshold_status":"none_not_calibrated; null rank statistic is not FPR","scientific_status":"development_only_not_established",
        "automatic_expansion":False}
    a.atomic_json(root/"summary.json",summary); a.atomic_json(root/"curves.json",curves)
    b.write_csv(root/"reader_comparison.csv",comparison); b.write_csv(root/"readout.csv",rows); b.write_csv(root/"paired_controls.csv",pairs)
    plot(root,cfg,rows,comparison,identity["fixture"])
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)
    return summary


def plot(root,cfg,rows,comparison,fixture):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    prefix="SYNTHETIC ENGINEERING ONLY" if fixture else "B1 saved RGB — development sources"
    for source in cfg["sources"]:
        sid=source["id"]; fig,axes=plt.subplots(3,3,figsize=(14,10),sharex=True)
        for i,reader in enumerate(READERS):
            for j,label in enumerate(b.CHANNELS):
                ax=axes[i,j]
                definitions=[(b.arm_for(label,"prerotated"),"pre-rotated" if label else "zero/shared control","#2166ac","-"),
                    ("unmarked","unmarked","#666666",":")]
                if label: definitions.insert(1,(b.arm_for(label,"upright"),"same ID upright","#b2182b","--"))
                for arm,name,color,style in definitions:
                    selected={r["attack_angle"]:r["score"] for r in rows if r["reader"]==reader and r["source_id"]==sid and r["arm"]==arm and r["reader_channel"]==label}
                    ax.plot(cfg["attack_angles"],[selected.get(x,np.nan) for x in cfg["attack_angles"]],style,color=color,label=name,marker=".")
                ax.axvline(label,color="gray",lw=.8); ax.set_title(f"{reader} / {label:+d}",fontsize=10)
                ax.set_ylabel("Reader score"); ax.grid(alpha=.2)
                if i==2: ax.set_xlabel("Attack angle (degrees, CCW)")
                if j==0: ax.legend(fontsize=7)
        fig.suptitle(prefix+" — "+sid+"; score scales differ across readers")
        fig.tight_layout(rect=(0,0,1,.96)); fig.savefig(root/f"{sid}_reader_curves.png",dpi=130); plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for ax,key,title in zip(axes,("peak_in_label_window","rank_first_at_label"),("Peak in expected window","Identity rank first at target angle")):
        ax.bar(range(3),[r[key] for r in comparison],color=["#666666","#2166ac","#4d9221"])
        ax.set_xticks(range(3),[r["reader"].replace("_","\n") for r in comparison],fontsize=9)
        ax.set_ylim(0,2*len(cfg["sources"])); ax.set_ylabel(f"Count / {2*len(cfg['sources'])} planned nonzero curves")
        ax.set_title(title)
    fig.suptitle(prefix+" — fixed denominator, no winner selected")
    fig.tight_layout(); fig.savefig(root/"reader_comparison.png",dpi=140); plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("audit","roundtrip","compare","report"))
    parser.add_argument("--source",required=True,type=Path); parser.add_argument("--base",required=True,type=Path)
    parser.add_argument("--synthetic-fixture",action="store_true",help="Engineering tests only: read existing synthetic fixtures")
    args=parser.parse_args(); torch.set_num_threads(2)
    root,cfg,settings,identity=initialize(args.source,args.base,args.synthetic_fixture)
    a.atomic_json(root/"progress.json",{"stage":args.stage,"status":"running"})
    try:
        if args.stage=="roundtrip": carrier_roundtrip(root,cfg,settings,3 if args.synthetic_fixture else 16)
        else:
            items=audit(args.source,root,cfg)
            if args.stage=="compare": compare(args.source,root,cfg,settings,items,args.synthetic_fixture)
            elif args.stage=="report": report(root,cfg,settings,items)
        a.atomic_json(root/"progress.json",{"stage":args.stage,"status":"completed"})
    except BaseException as error:
        a.atomic_json(root/"progress.json",{"stage":args.stage,"status":"failed","type":type(error).__name__}); raise


if __name__=="__main__": main()
