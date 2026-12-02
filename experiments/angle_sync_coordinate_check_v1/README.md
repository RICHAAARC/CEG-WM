# Saved-RGB crop and blind-coordinate search check

Independent Colab: `CEG_WM_BlindCoordinate_Crop_Search_Check_Colab.ipynb`.
Source: `angle-sync-blind-coordinate-v1/runs/26ab62de3183517a44f6`.
New output: `angle-sync-coordinate-check-v1/runs/<identity>/`.

The source's 40 RGB files and 240 saved readout records are read-only. Only the
frozen VAE encoder is loaded; no trajectory cache, text encoder, transformer,
generation, optimizer, new watermark strength or quality gate is used. This is
a finite development check on four existing sources, not a new holdout trial.

## Three questions, separated evidence

1. **Crop damage:** for the 24 combined/main cases, compare known-pose marker,
   zero-reference and content reads before versus after the same off-center crop.
   These diagnostics run after blind decisions and never select them.
2. **Acquisition failure:** replay the original whole-field scanner and record
   the true identity's nearest grid-window rank, its valid-candidate rank and
   its rank after duplicate suppression. Top8 coverage is an audit, not a new
   top8 detector. A separate truth-aligned sub-grid translation probe on those
   same 24 combined/main cases checks RGB resampling/VAE phase sensitivity.
   It is not evidence of a working blind phase search.
3. **Premature angle selection:** keep the exact original two image-derived
   coarse candidates. At every angle, first perform the original 3x3 coarse
   translation lookup, then the original 5x5 RGB/VAE translation polish. Compare
   the polished reference margins across angles. Content is read once, after
   all geometry selection. No true pose or content score enters this selector.

The original reader first compares coarse translation margins across angles,
then polishes translation only at the selected angle. The new comparison changes
that ordering and adds the necessary computation. It does not widen the ±2°
angle range, alter the .5° step, remove boundary rejection, increase top2, or
change keys, the underlying correlation statistic or strict-rank rule.

## Coordinates and crop interpretation

CPU audit of the declared 12 source/pose pairs confirms the nominal radius-84px
marker disks remain inside all crops, with a minimum edge clearance of about
7.72px. The complete 192px square has corners outside the received crop in 8/12
cases. Every original origin is displaced from the observation center.

These are coordinate/support statements only. The last sampling step and VAE
may distribute signal outside the nominal disk. Disk retention does not prove
that final RGB crop damage is absent. The real VAE paired crop probe addresses
that question; no geometry-only test is promoted to readback success.

## Fixed work and cost

All two writer variants × four sources × five arms × three poses × two master
keys remain: 240 paired conditions, 480 blind decisions. Full-search wrong-key
and unmarked responses remain separate; the same 32 evaluation negative codes
are kept. The 24 crop/phase diagnostic conditions add five VAE calls each.

The blind scanner is shared within each pair. Joint-refinement standalone cost
adds back its measured shared scan time and encoder calls; actual new refinement
cost and oracle diagnostic cost are also retained. Worst-case standalone VAE
encodes are 473 (ABC) / 471 (AB reference), versus 73 / 71 originally. This can
take substantially longer than the previous reader and is not an efficiency
claim. The geometry changes do not promise an improvement.

Completed and failed units are saved without silent replacement; resume skips
existing records. Missing/failed cases remain in the 240 denominator. Input hashes
cover source run/summary, all RGB files and all prior readouts, but never require
private latent caches. Source method/code identity is checked against the exact
embedded previous notebook, including all nine root Python files.

## Interpretation

* Compare known-pose crop margins/ranks to locate actual crop damage.
* Compare nearest-grid and truth-phase-aligned marker ranks to diagnose grid/phase
  mismatch. Even a positive diagnostic does not establish blind localization.
* Correct candidates ranked 3–8 indicate truncation, without proving a larger
  search is safe. No candidate cap is automatically changed.
* Judge new refinement using content gains AND losses, pose errors, full-search
  wrong-master/unmarked acceptance and measured cost. Preserve the old result.
* Original decisions and scores replay with a declared 1e-5 numeric tolerance;
  failures are reported, never solved by silently changing tolerance. Both
  readers in the new run use the same current environment. Cross-run drift must
  be separated from within-run changes.
* No new naturalness claim: saved RGB is unchanged. No automatic expansion,
  no nine regions, no calibrated FPR or final scientific success claim.

`crop_geometry.json`, `crop_readability.csv`, `acquisition.csv`, `paired_readout.csv`
and per-case JSON keep the three evidence types separate. `test_check.py` and
`validate_notebook.py` are explicitly selected CPU engineering checks; they load
no pretrained models and provide no diffusion watermark evidence.
