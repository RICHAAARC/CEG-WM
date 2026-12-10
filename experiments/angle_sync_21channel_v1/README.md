# 21 dispersed direction channels with nine repeated content identities

This is a new opt-in configuration, not a change to production LF/HF attribution.
It tests the user-authorized range −20 through +20 degrees, at two-degree channel
spacing, with original-view discovery. No coarse image rotation enumeration is
used by the detector. Candidate-local reference refinement remains present.

## Fixed inputs and output

- Existing source caches: `angle-sync-confirm-resume-v1/runs/11d258d9f4175b307e9f`,
  `test03` and `test04`. No source generation.
- Four new images: each source with `nine` or `no_content`; unmarked RGB reused.
- Independent output: `angle-sync-21channel-v1/runs/<configuration digest>`.
- Notebook: `CEG_WM_21Channel_NineRegion_Coexistence_V1_Colab.ipynb`.
- Every executable dependency is embedded. Drive mount is the first code cell.
  Run all with GPU and existing SD3.5 model access/HF_TOKEN. No code upload.

## Public layout and new marker construction

`method21.POINTS` freezes 21 dispersed pixel-edge coordinates. Channel index i in
`[-20,-18,...,20]` uses site `(8*i)%21`; the whole keyed identity template is
pre-rotated by minus its channel. The legal dictionary is these 21 distinct
coordinate/direction pairs, for all sources, arms and keys. No detector receives
which source, arm or attack produced an RGB. Arbitrary numeric coordinate bit
decoding is outside this experiment.

Marker read windows are now 12×12 latent cells. Independently keyed original
24×24 carriers are center-cropped, multiplied by a radial taper with outer radius
3.5 and inner radius 2.5, and normalized. There are 32 nonzero latent cells per
marker, nominally within 56px diameter. This smaller carrier is a new method
configuration, not established by earlier 24×24-marker results.

Positions were computed before model execution by deterministic farthest-point
packing on an 8px grid, avoiding the frozen reference and content supports.
A larger radius4.5 trial could pack only19 under that greedy geometry; radius3.5
fits21. This is geometry-only feasibility, not image-outcome tuning. The final
positions are explicit constants; there is no image-adaptive placement.

The reference and all nine content banks/masks/positions are unchanged. All31
nonzero supports are disjoint; bounding read windows can overlap. The full
`(A,B,C)` table, pre-rotation, quotas and geometry checks are saved in
`public_layout.json` and `public_layout.png`. Nominal latent support does not
assert compact RGB influence of the VAE.

## Budget and optimizer

Every image starts from fixed keyed templates×96, with one Adam optimizer and
16 total committed updates. Generator/VAE parameters are frozen. The absolute
cap is exactly `.048 * norm(z18 * old_union_mask)` over the previous three24×24
windows (1600 cells), not the new support union. Squared-amplitude quotas:
markers collectively .5/21 each, reference .25, content collectively .25/9
each. No-content omits the content quota without redistributing it. Stored-dtype
joint and component caps are enforced and logged.

The inherited TRAIN-only margin spatial objective is evaluated at all21
cancellation centers (total loss weight .4). Reference/content goals share
three encodings at clean and true roundtrips−20/+20 (weight .6). Every update
therefore has24 encoded/backprop views plus one tail/decode backward. Sixteen
updates are not claimed to cost the same as the old five-view updates. Counts
are actual logical runtime calls; internal checkpoint recomputation is included
in elapsed time, not relabeled an additional logical encoder invocation.

Atomic checkpoints retain parameters, Adam state and committed costs. An
interrupted uncommitted reservation is archived and restarted from the last
committed state. Recomputed attempts are distinct from effective updates; there
are never17 effective updates. An explicit scientific/numerical failure is
retained, not automatically retried or retuned.

## Frozen evaluation

Front end: 21 channel centers +20 integer midpoints +4 fractional angles from
NumPy seed20261210,45 angles total. Two sources ×3 arms =270 physical conditions;
main/wrong keys share each16-phase VAE pass, yielding540 key conditions and
4320 planned front-end encodes. Both key banks also share feature extraction.

Legal candidate ordering is stable descending winner_score, with the previous
margin ordering as the tie order; unchanged NMS/top2. Full audit NMS uses a
spatial hash with the identical suppression predicate and stable order. Every
channel includes raw/NMS ranks, true/false score and margin gaps, positional
error, and all16 nearest-truth phase diagnostics. Truth is evaluated after blind
selection and cannot choose a candidate. Wrong-key/unmarked candidate responses
are not content false positives; no-content still has real markers.

Complete closure runs only at the predeclared−20,−9,0,+9,+20:30 physical/60 key
conditions, including10 nine/main positives and50 content-null conditions. Every
one runs regardless of capture success. Other angles explicitly have no planned
backend; they cannot be reported as closure successes. No new crop factor.

The prior backend is reused without changing reference search, pair fitting,
equivalence classes, support visibility or content decisions. Exact reference
view scores are shared and persisted across keys. Only reference chooses poses;
content cannot search or tune them. Direct, blind and truth-rectified content
decisions are all retained. The final nine-copy rule requires at least two
expected identity supports and no credible conflict in any read region; lone
readable-copy decisions are labeled separately. The old development threshold
`.027525536715984344` is unchanged, not recalibrated for this enlarged search.

Numerical pass: complete images/updates/conditions;180 marker-positive key
conditions have direction-compatible correct top2;84 center conditions capture
the corresponding center identity;10 positive closures pass content and strict
geometry; zero content accepts among50 null conditions. Strict diagnostics
remain0.5deg angle and4px origin/marker error. Failure counts never disappear.
This is a sampled-angle two-source development check, not continuous coverage,
calibrated FPR, arbitrary bits/ECC or one-pass embedding generalization.

## Delivery checks and stopping point

`validate_notebook.py` exercises actual CPU budgets, support geometry, full-phase
scanner and full frozen reference/cache equivalence. `execute_engineering.py`
runs all notebook cells with ToyRuntime, a local TRAIN spatial surrogate,
injected proposals and a reduced reference grid. These are engineering checks,
not evidence that SD3.5 supports21 simultaneous channels.

All4 new images receive whole-image and every component-window quality panels.
Naturalness, prompt compliance and visible structure remain a separate review;
pixel changes are allowed and there is no PSNR gate. After this run, stop:
do not add strength, steps, sources, crops or automatic follow-on experiments.
