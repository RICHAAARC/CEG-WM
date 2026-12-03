# Original-view blind acquisition, saved ABC RGB

This isolated experiment implements the approved three-party audit proposal.
It reads saved ABC images from run `26ab62de3183517a44f6` and uses archived
five-view phase results from `b065e881a08187c0c06e` as the historical comparison.
It never writes the source folders, generates an image, runs an optimizer,
loads a transformer, or reads a private latent cache. Main content-chain code
and all older notebooks remain unchanged.

## Method and fixed denominators

The first stage processes the original attacked RGB orientation. It enumerates
all 16 spatial sampling phases `{0,2,4,6}²`, not image rotation views. Every
window competes against all four public ABC identities and 32 evaluation wrong
codes. Candidates are globally ranked, deduplicated by the frozen rule, and
truncated to two. Identity C is the coarse angle. The scanner accepts only RGB
with its runtime/key/public assets bound at construction.

There are 120 conditions: four source images, five arms, three existing poses,
and two master keys. Each generated image contains only one noncenter marker.
The primary exact-cancellation subset is confirm01/03 at −10° and confirm02/04
at +10°. Marker-only and combined each have four such conditions; these are
four independent sources, not eight. All other poses and controls remain in
the report; they are not assumed to be covered by the single marker.

Only the experiment-level gate consumes after-the-fact audit labels. It
requires all 120 acquisitions completed, unchanged inputs, and correct
identity/angle/position in top2 for both four-condition subsets (position
within 16 px). There is no per-image truth-based choice or retry. On gate
failure the entire reference/content stage is not executed and is reported
as such, with null rather than zero content counts.

When the gate passes, the same frozen `JointReferenceDetector` processes all
120 conditions. It refines C±2° with the previous angle/xy settings, selects
using the zero reference only, then makes one content decision. The original
joint tolerances remain identity correct, angle≤0.5°, marker/origin≤4 px, and
content strictly rank one. Core combined 4/4 and no new control accepts are
required for the next-stage development gate. There is no automatic expansion.

The old writer had three parameter blocks over two windows, with a joint
relative L2 cap .048 measured against the host over their union. Both variants
used that convention. This experiment changes none of the writer parameters,
the union denominator, the 16 update count, or the content evidence statistic.

## Reproducibility and outputs

The notebook embeds its complete frozen Python payload, installs pinned
non-torch dependencies, mounts Drive, and uses the existing HF access token.
No code upload, old runtime, or embedding cache is required. New outputs go to
`MyDrive/CEG-WM/angle-sync-original-view-v1/runs/<identity>/`.

`acquisition/` retains every admitted candidate, fixed top2, per-phase counts,
compressed full score lattices, and separate truth-only audit diagnostics.
`readout/` exists only for executed backend conditions. `paired_readout.csv`,
`comparison.csv`, `localization_gate.json`, and `summary.json` preserve all
planned conditions and distinguish missing, failed, unresolved, and gated-off
work. Completed and failed units are not overwritten. An interrupted started
unit remains `started_unresolved`, while subsequent pending units can resume;
the unresolved unit prevents a false completed/gate-pass result.

The run identity includes source/previous file hashes, frozen code and model
configuration, and environment. A changed environment creates an independent
run identity. Original input hashes are rechecked before execution and report.
The previous reader is not re-executed here: historical time is labeled as
historical, and no exact replay or cross-hardware timing equivalence is claimed.

First-stage cost is 16 encoder calls per condition versus 80 for the archived
five-view scanner. Full detection also includes reference refinement, which
can dominate time. All candidate/score artifacts can take several hundred MB.
The unchanged RGB yields no new naturalness claim. Strict rank decisions and
repeated wrong-key/control conditions are not calibrated FPR estimates.

## Engineering checks

Run explicit isolated tests (excluded by the repository default marker filter):

```bash
python -m pytest -o addopts= -q experiments/angle_sync_original_view_v1/test_original.py
```

`validate_notebook.py` executes every cell on 120 CPU ToyRuntime acquisitions,
checks gated execution, source immutability, complete candidate/score storage,
and immutable resume. Its archived comparison is an explicitly labeled CPU
interface fixture, not a new historical phase experiment. The unit tests also
exercise gate failure and a controlled gate-pass refinement path. These checks
are engineering evidence only; no real VAE/GPU result is claimed.
