# ABC45 quick marker capture screening

User-authorized replacement priority: two existing sources, one new marker-only image per source, attack angles 40..50 by one degree, 44 total marked/unmarked read conditions. No new source generation, AB development, zero-reference refinement, payload reading, calibration, multichannel coexistence or nine regions.

## Frozen design

Sources are the first two public entries of the completed 12-source run `11d258d9f4175b307e9f`: test01 and test02, selected before this run. Their original z18 trajectory caches and unmarked RGB are read-only. test01 writes original coordinate site0=(128,128), test02 site1=(384,128); both carry target cancellation angle +45. Whole marker carrier is pre-rotated **-45 degrees**, using the existing CEG rotation convention, before the original sampling-tail injection and VAE decode.

The four matched base carriers are unchanged: legacy code seed labels +/-10 are publicly remapped to direction identities +/-45 for this independent experiment. There remain 2 coordinate identities × 2 direction identities, plus 8 TRAIN or 32 disjoint EVAL wrong templates. Negative-direction identities remain valid competitors, even though both test writes are +45. The detector is not told either selected position, the source, actual channel, or attack angle. Its public angle bounds are [-90,90], not the evaluation interval [40,50].

## Marker-only objective and budget

One 24×24 latent parameter block, original keyed initialization times96, Adam lr0.08, 16 updates per source. The single objective is identity rank plus existing full-field spatial competition (margins0.015, weight1, exclusion16px), evaluated at the target +45 view. One tail/decode/encode per committed update; no training at adjacent evaluation angles, no train-phase expansion. Zero-reference, content, wrong-reference, and content-suppression losses are removed; there are no three-component mixtures. This is an independent marker-only configuration, not an unchanged old three-component writer.

To preserve the declared 0.048 comparison denominator, retain the original host norm over marker-window ∪ origin-window. Only the marker window is changed; its entire allocated norm can reach0.048 of that union norm. Also report actual marker-patch and global relative norms. This is **not** equal marker energy to the old shared three-component write and not a new interpretation of0.048 as a single-patch ratio. Stored-dtype projection enforces the cap. Pixel MSE remains zero; naturalness and visible artifacts require review.

## Geometry and readout

Both sources and arms receive identical128px gray padding on all sides (512→768), then rotation about the expanded canvas center. No crop/scale/translation is added. All original image corners and the full192px marker square stay inside for40..50; `support_geometry.json` checks both sites. This larger field increases read cost but isolates angle response from support loss. The scan remains global/unknown-position, and neither original nor received center is used as an assumed marker location.

Original-view scan, all16 fixed spatial phases, original NMS, fixedtop2. Each VAE field is reused for all36 evaluation templates; no separate key-wise geometry scan. Capture means exact coordinate/direction identity and location within16px in top2. No +/-2 degree or content half-degree gate is applied to this capture-width measurement. The45 label is a coarse angle, not evidence of fine rotation estimation.

Per angle/source report global/NMS rank, true legal-candidate margin and raw score, highest wrong-location margin and raw score, same-unit gaps, strongest wrong-identity margin and opposite-direction top2 proposals. If no true eligible candidate exists, keep null/missing, not zero. Nearest-truth phase diagnostics reuse saved score fields and are isolated after blind selection. On unmarked inputs the nominal target is only a paired diagnostic; scan peaks are not calibrated watermark acceptance/FPR.

## Execution, recovery, costs

The `run` stage loads frozen model assets once when possible, writes two images, then frees only the Transformer and retains the VAE for44 reads. Record initialization, committed forward counts/time, rendering, per-condition scan time/encodes, and peak allocated memory. Print remaining writing estimate after the first new image and a reading estimate after measured reads, explicitly as extrapolation rather than a promised runtime.

Each committed optimizer step saves parameters and Adam state. Completed images and reads are skipped. Interrupted read placeholders are archived then retried. A reserved but uncommitted writer update stops that unit for review; no automatic step17 or budget escalation. Explicit failures remain in the fixed denominator. Output lives in `angle-sync-abc45-capture-v1/runs/`; old results and caches are never overwritten. Do not run two workers against one run.

`capture_curves.csv/png`, per-condition `readout/`, `summary.json`, `writer_cost.json`, per-source optimizer checkpoints and image budget metadata provide evidence. Show original/unmarked and new marked images for explicit quality review, without a PSNR gate or automatic quality pass.

## Interpretation and stopping

If exact45 fails, investigate large-angle transfer/spatial competition before adding channels. If45 works but neighbors fail, report a narrow capture band. Report each source separately, all contiguous successful intervals on the1-degree sample grid and the interval containing45; success at40/50 is range-censored. A sampled symmetric half-width w is not a guarantee for all real angles, and2w is only an ideal no-overlap ceiling, not a recommended deployed spacing. Coexistence under a shared total budget, new sources,90degrees and coverage outside this interval remain untested.

## Engineering validation

`validate_notebook.py` executes all notebook cells with two synthetic source caches,32 ToyRuntime gradient steps and44 synthetic-scanner read conditions. The costly spatial training term is replaced only in this CPU harness. Separate checks exercise actual frozen scanner arithmetic on a bounded two-phase synthetic input, rotation sign, support geometry, actual stored budget, four legal identities/negative banks, missing-value handling and read/write interruption rules. No real model, GPU or scientific pass is claimed. See `engineering_validation.json`.
