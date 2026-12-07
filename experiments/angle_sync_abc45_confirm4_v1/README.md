# ABC45: four-source capture confirmation

Independent Run-all Colab: `notebooks/CEG_WM_ABC45_CaptureCurve_Confirm4_V1_Colab.ipynb`.

This freezes the two-source ABC45 marker-only algorithm and changes only the preselected source roster and alternating coordinate assignment. No new source generation, AB, zero reference, payload, threshold calibration, second direction channel, or nine-region experiment is executed.

## Sources and scope

Reuse read-only source run `angle-sync-confirm-resume-v1/runs/11d258d9f4175b307e9f`. Select the next four entries after the original ABC45 development pair, before observing any new capture results:

| Source | Seed | Scene | Original coordinate site |
| --- | --- | --- | --- |
| test03 | 2027010202 | red snow shovel by wooden shed | 0=(128,128) |
| test04 | 2027010203 | white lighthouse on rocky headland | 1=(384,128) |
| test05 | 2027010204 | brown rabbit by clover | 0=(128,128) |
| test06 | 2027010205 | violin and bow on velvet | 1=(384,128) |

Drive listings and source completion metadata were checked before delivery: all four existing z18 caches and corresponding ABC_spatial unmarked PNGs exist. The notebook checks the frozen roster, unique IDs/seeds/prompts across test01..test06, completion metadata, original worker hashes, and input hashes. Missing/conflicting input stops inspection; it never selects a replacement source or regenerates a cache.

These sources are new to the frozen 45-degree capture probe, but were previously used in small-angle research. This is a four-source replication of a fixed per-image optimization algorithm, not an untouched final TEST or a shared one-pass embedder's generalization result. Source selection is not based on previous per-source capture performance.

## Frozen mechanism

Same whole-marker pre-rotation -45, target attack +45, sampling z18 injection followed by the original sampling tail and VAE decoder. Same 24x24 latent marker window, keyed initialization times96, Adam lr0.08, identity and full-field spatial competition margins0.015, weight1, 16 update attempts per source. No pixel MSE or PSNR gate.

0.048 remains relative to the host norm over the old marker-window union origin-window; only the marker window changes. Actual local/global norm changes are recorded. `make_field`, `optimize`, geometry, and Assets45 are AST-identical to the original ABC45 delivery. The independent frozen worker payload is unchanged.

Four distinguishable legal identities (two coordinates times two signed direction labels), TRAIN8/EVAL32 templates, original-view scanning, 16 fixed spatial phases, original NMS/top2. Detector inputs contain received RGB and frozen assets only. Assignments and attack angles are used after blind scanning for audit. Added location-error fields do not affect ranking.

Same gray128 padding on all sides (512 to768), then rotation, all nominal marker/original-frame support retained. No crop/scale changes. Four new marker-only images, 64 updates, 40..50 degrees by1 degree for marked/unmarked: exactly88 reads.

## Outputs and stopping

Independent output: `MyDrive/CEG-WM/angle-sync-abc45-confirm4-v1/runs/`.

`capture_curves.csv/png` and per-case `readout/` preserve all failures, missing true candidates, raw/NMS ranks, raw correlation and identity margins separately, strongest false-location responses and same-unit gaps, location errors and nominal unmarked responses. Unmarked inputs always may return proposals: their failure to hit the paired nominal target is not an FPR claim.

`summary.json` reports per-source sampled intervals, center45 capture count and the four-source intersection. It does not choose a channel spacing or trigger another experiment. Check whether45 captures4/4, examine each source's neighboring margins and quality; if center capture fails, retain it and investigate before coexistence. Even common sampled intervals do not guarantee continuous angle coverage or shared-budget multichannel performance.

Four unmarked/marked pairs are displayed for quality review. Detail changes are permitted; visible watermark-like artifacts and subject damage remain important. No automatic naturalness pass.

## Costs and recovery

No new source preparation GPU cost. Inspection, model loading, per-source optimizer costs, final rendering, PNG persistence, per-condition scan and result persistence are logged. `phase_costs.json` explicitly identifies overlapping components; do not sum them as independent total wall time. Cloud synchronization and hard-interruption lost compute cannot be precisely measured. Checkpoint I/O is included in inclusive writer elapsed time, not in the optimizer compute ticks.

The run stage loads models once where possible, then frees the Transformer and retains the same VAE for all reads. One encoding is shared across all templates for a phase. Runtime estimates use actual first-image/read times, not assumed hardware speed.

Completed images/reads are reused. Read interruptions are archived and retried with unchanged rules. Reserved but uncommitted writer updates stop that unit rather than exceed16 attempts; explicit failures are not automatically retried or removed. Do not run two notebooks against one result identity concurrently.

## Engineering validation

The validator executes all17 cells using four synthetic caches,64 ToyRuntime updates and88 synthetic scan conditions, with a bounded actual-scanner arithmetic probe. It checks frozen algorithm AST equivalence, roster/case counts, stored-dtype budget, codebook size, missing candidates, source integrity, and interrupted read/write handling. CPU synthetic evidence does not establish real-model capture or image quality. User-run Colab is required for the real result.
