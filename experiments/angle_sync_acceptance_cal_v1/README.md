# Independent full-pipeline null calibration

This independent Colab delivery freezes matched V2 `AB_local` and `ABC_spatial`.
It changes only the final content acceptance rule. The frozen sampler writer,
union relative-L2 budget 0.048, sixteen updates, public initialization, two
windows, TRAIN8/EVAL32 assets, sixteen spatial phases, NMS/top-two and
reference-only geometry selection are reused byte for byte from the published
V2 notebook payload. AB still scans three rotation views; ABC uses the original
view. Neither route is relabeled as an equal-compute wide-angle detector.

The notebook generates 24 new CAL source trajectories, crossed six times over
four site/channel identities. Both routes run sixteen updates per source: 768
updates. They render five arms each (240 files, including duplicate clean hosts).
The writer keeps all original local/spatial losses and does not consume CAL
wrong masters, EVAL scores, or calibration results.

720 negative conditions run the complete blind pipeline: 24 sources × 2 routes
× 5 null families × 3 fixed rotation/crop poses. Families are main-key unmarked,
marker-only, reference-only, and independently wrong-master reference-only and combined. A new
CAL-only wrong-master namespace supplies one key per source. This does not
exhaust all possible negative image/key distributions; future TEST uses fresh
sources and wrong keys, and reports families separately.

## Threshold and limits

After every predefined null completes, freeze one shared threshold equal to
the maximum of zero and all selected-pose content margins. A positive requires
rank one **and strictly greater** content margin. No selected reference pose
means rejection, not an error. Failed/missing records block threshold creation.
All geometric search and reference selection occur before this one content
read; there is no oracle localization gate for negative calibration.

This is finite empirical max-null calibration, not a target-FPR guarantee.
Zero CAL accepts follows by construction. The 720 conditions are correlated
within 24 sources; source-cluster maxima and family counts are reported.
Neither geometry truth nor reference score creates positive watermark evidence.

Only after freezing, reapply the threshold to the immutable old development
CSV. Require all eight core combined full-chain successes across the two routes
to remain, and all old no-content/wrong-master accepts to disappear. This is a
development compatibility check, not new-source validation, and cannot retune
the threshold. A failed check stops progression. All new images still require
separate naturalness review; no PSNR gate or automatic human-quality PASS.

Twelve new TEST sources are **not** generated or run by this notebook. A later
independent entry must bind the exact calibration asset and pipeline identity,
verify null-record hashes, use independent sources/keys, retain failures, and
never tune on TEST. Multiple angle channels, multiple payload copies and nine
regions are not included.

## Reproducibility

Generation and optimizer reservations retain interruptions/failures. Completed
source caches and committed writer checkpoints are reused without replacement
updates. Each null result is attempted once and retains unresolved status after
an interruption. Frozen calibration records are immutable. Old notebooks and
development files remain read-only. The delivery embeds all code; no upload is
required. New CAL requires GPU, Drive and SD3.5 Medium access via HF_TOKEN.

Run `build_notebook.py` to rebuild. `test_acceptance.py` tests strict threshold
semantics, missing/failing/foreign-split rejection, and geometry independence.
`validate_notebook.py` executes every delivery cell with a bounded CPU synthetic
harness (two writer units, ten null cases), retains the full 720 denominator,
checks threshold blocking and resume integrity. These are engineering checks,
not SD3.5 scientific results.
