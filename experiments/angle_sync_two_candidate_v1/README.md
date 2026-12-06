# Saved-RGB fixed-top2 reference/content closure

Authorized independent detector diagnostic; no writing or generation. Existing CAL is `angle-sync-acceptance-cal-v1/runs/f29f630dc2d397b57f5f` (24 sources), and the diagnostic input is completed `angle-sync-confirm-resume-v1/runs/11d258d9f4175b307e9f` (12 sources). The latter was previously TEST but is no longer an independent confirmation for this new rule.

## Fixed comparison

The notebook embeds the exact previous frozen worker, keeping all writing and detection assets unchanged. New code is outside that worker directory. The public matched-codebook scan still uses 16 phases, the original NMS and at most two candidates. AB scans three views; ABC scans the received original view. No truth, original image, embedding record or private latent enters detection. The evaluation harness creates attacks and supplies RGB only; later truth auditing is separate.

Each candidate independently refines with the **unchanged** zero-reference search and reads content at its reference-selected pose. Original received RGB is used for every rectification, never a previous resampling. No extra candidate is fetched when verification fails. The old reference-highest single candidate is reconstructed using reference scores only, before consulting content. It is compared with saved old decisions and content margins. The new decision accepts exactly one passing candidate; zero is rejection and two is ambiguity. Upstream NMS is retained without a new post-refinement equivalence merge, even if two hypotheses converge nearby. This conservative choice is frozen before running.

The only new mechanism is verifying both fixed proposals rather than discarding one before content verification. The reference fine grid is unchanged, so the experiment does not claim to repair the three historical 1–1.5 degree residuals. Content does not search or optimize angles. Keep strict half-degree / 4-pixel geometry metrics separate from content acceptance.

## Calibration and counts

- Verify CAL/diagnostic seeds and prompts are disjoint, source metadata matches the frozen public roster, writer configurations match, worker hashes and original CAL identity match, and all consumed saved RGB exists. Insufficient inputs stop the notebook; it never creates replacement images.
- Run all 720 original CAL route/family/pose conditions using the new two-candidate reader. Shared threshold is max(0, every reference-eligible candidate content margin), with strict greater-than acceptance and content rank 1. Failures or missing CAL records block freezing. Threshold is not tuned from diagnostic positives.
- After the asset is frozen, evaluate all 720 diagnostic conditions (both routes, 12 sources, five arms, three poses, main/wrong keys). Report original single selector with its original threshold, the same single selector under the new threshold, and dual acceptance. The latter two separate selection effects from threshold effects.
- CAL is independent of the 12 diagnostic sources but is reused calibration data, not fresh validation. Empirical CAL zero acceptance is by construction, not a population FPR guarantee. Conditions share sources; there are 24 CAL and 12 diagnostic source clusters.
- Preserve the original per-route gate: both core localization arms 12/12, strict calibrated combined chain 12/12, no observed null accept; quality remains separate. Do not relabel 11/12 content success as precise geometry success. No automatic expansion follows any result.

## Outputs, cost and recovery

Output: `MyDrive/CEG-WM/angle-sync-fixed-top2-v1/runs/<identity>/`. Input RGB, old results, threshold and configurations are read-only. Each complete/failed condition is atomic. Hard-interrupted placeholders are archived with unknown lost time and retried; explicit failures are retained. `cal_progress.json` and `diagnostic_progress.json` update after every case. Run all again after disconnect; never run two workers concurrently.

`paired_readout.csv`, `comparison.csv`, `summary.json` and `frozen_acceptance.json` summarize results. Per-case JSON preserves both reference curves, content responses, candidate-level truth audits performed after decisions, rejection/ambiguity and cost. A no-selection/ambiguous detector does not report an invented angle. The full scan/refinement/content cost is measured for the new reader; baseline reference computations are shared, and old standalone costs are recorded separately. These are not an independently timed speed comparison on identical hardware. There are 1440 fresh VAE read conditions, which can span multiple Colab sessions. No model optimization is performed.

Current saved-image naturalness review remains a separate pending task. No new gallery or generated image is necessary for this reader-only experiment. After stable closure, rotation/retained-area estimation and new-source confirmation need their own bounded evaluation; neither nor nine-region redundancy is implemented here.

## Validation

`validate_notebook.py` executes all 19 notebook cells on CPU with four bounded synthetic conditions and a fixed synthetic scanner, exercising real reference refinement with ToyRuntime. It checks unique/reject/ambiguous semantics, strict thresholds, incomplete CAL refusal, old selector exact replay, source preservation and interrupted recovery. No actual VAE weights, Colab, remote Drive or GPU experiment is executed by this test. See `engineering_validation.json`.
