# Matched-code spatial competition: independent V2 four-source 2x2

This is the authorized comparison of AB local vs spatial objectives and
pre-rotated ABC local vs spatial objectives. It reuses confirm01–04 from the
original strength-confirmation injection caches. Old notebooks and results
remain unchanged. The notebook is self-contained, needs no code uploads, and
creates `MyDrive/CEG-WM/angle-sync-spatial-matched-v2/runs/<identity>`.

V1 already records true candidate scores/margins, strongest false-location and
false-pose margins, local-phase diagnostics and ranks. V2 adds explicit gaps,
paired changes and matched four-code controls. It does not edit or replace V1.
All four V2 configurations restart their sixteen updates; nothing resumes a
V1 optimized perturbation. This is another 256-update development experiment.

## Matched codebook and its limits

Both routes use the exact same four original ABC carrier tensors, initialization
rule, eight TRAIN negatives, 32 EVAL negatives, reference/content banks and keys.
Every code is distinct; no duplicate templates are used to pad identity counts.
ABC's coordinate/direction identities and pre-rotation are unchanged. The
upright control uses the same four distinguishable code labels, without rotating
them or interpreting their labels as an observed angle. Its direction estimate
still comes from its rotation search. Thus it is an **AB plus matched identity
label control**, not V1's two-identity AB. Raw template equality is exact;
post-optimization carrier equality is neither imposed nor claimed.

The localization gate now checks the exact matched code index, including the
upright label. Geometric NMS remains unchanged: two labels proposing the same
site/angle/neighborhood compete for the same geometric candidate slot. The
backend preserves its reference-only selection and adds code-index correctness
to the after-selection joint diagnostic. The reference and content statistics
are unchanged, and code identity alone never creates a positive watermark.

## Writer semantics

All four configurations restart the frozen public initialization, with three
parameter blocks and two latent windows. The complete perturbation is capped
at relative L2 .048 against the host over the window union (1088 spatial cells,
overlap counted once). Sixteen Adam updates are shared by the parameters that
produce marker-only, reference-only, content-only, and combined images. They
are not sixteen additional updates per output image. There are 4 configs ×
4 sources × 16 = 256 updates, followed by 80 output files including 16 repeated
unmarked outputs from only four independent hosts. Thirty-two output files
are the two primary arms. New output images require renewed naturalness review.

The original CEG injection time, remaining sampling step, VAE, local identity
loss, origin-reference/content protections, initialization, update count,
learning rate .08, and zero pixel-MSE weight are retained. The local control
loss and parameter gradient are tested against the frozen original writer.
Both controls are freshly optimized; no old optimized parameter is continued.

For the spatial configuration only, the two existing marker training views
(marker-only and combined) receive an additional term:

`relu(0.015 + max_wrong_location_margin - target_identity_margin)`.

The weight is 1.0. Every 24×24 window in the existing encoded view is scored
on its original 8px lattice. A candidate margin is winner score minus runner
score, admitted only if the winner is a legitimate public identity. Wrong
locations are more than 16px from the known write-side target center. No
historical false-peak position is manually selected. TRAIN banks have eight
independent negative codes; the 32 EVAL codes and wrong evaluation master are
never consumed by optimization. A true-position wrong-identity competitor
continues to be handled by the original local loss.

This initial test adds no training rotations, crops or phase augmentation and
reuses existing marker-view VAE features. It therefore isolates an added
spatial-competition term, rather than also changing augmentation. Its feature
context is the original training view, not the full padded, rotated,
16-phase deployment search. The scoring statistic matches the detector, but
this is not a claim to optimize its complete search exactly. Failure would
apply to this finite objective configuration.

Each update retains four tail/decode forward branches and ten encoder views,
ten RGB-leaf and four tail-chain backward calls. The new objective adds two
whole-field score-map graphs and their gradients. The checkpoint logs logical
calls, all committed updates, elapsed time, and GPU peak allocated/reserved
memory. Autograd checkpoint recomputation is included in wall time and peak
memory but is not counted as a distinct logical forward call. Equal steps do
not mean equal compute. Render calls are recorded separately.

## Frozen evaluation

ABC uses only the observed image's original view, all sixteen public spatial
phases, and identity C for the coarse attack angle. AB retains its −10/0/+10
rotation views with sixteen phases each. Both retain the previous NMS, top2,
reference-only angle/translation refinement and one final content decision.
No early reference-visibility filter is added. Scan arithmetic/proposals are
tested against the respective frozen readers.

There are 480 acquisitions: 4 configurations × 4 sources × 5 arms × 3 existing
rotation/crop poses × main/wrong master. Each configuration has its own gate:
all 120 acquired and core marker-only/combined each 4/4 correct identity/pose
within top2 (position≤16px). The same core poses are used for AB and ABC:
confirm01/03 at −10°, confirm02/04 at +10°. AB does not receive C as an input.
The other poses are reported too, without treating a single pre-rotated marker
as a complete multi-channel cover. No gate changes the per-image blind path.

Only eligible configurations execute their 120 backend conditions. Content
remains the only positive evidence. Joint criteria retain correct identity,
angle≤0.5°, marker/origin≤4px and content rank one. No-content main controls
and all wrong-master responses are retained; rank counts are not calibrated
FPR. Missing/failed/gated-off rows keep their denominators and distinct status.

`acquisition/` saves full admitted candidates with scores, locations and
phases, plus separate after-selection diagnostics. Full transient score
lattices are not persisted in this larger 2x2 run. `paired_readout.csv`
compares new/old objectives within each route, including true-location score,
true margin, highest false-location and false-pose margins, global ranks,
geometry, content and costs. `optimization_log.json` records training-side
true/false margins at every update. AB and ABC still use different codebooks
and searches in V1. V2 matches the banks but retains the genuine search
difference. Raw margins still are not calibrated SNR measures.

## Response diagnostics

`response_metrics.csv` includes all 480 conditions in each of three scopes:

* Full deployed search, using its actual admitted candidates.
* Common original view, all sixteen phases inside a fixed public inscribed disk.
* One aligned view inside the same disk: AB uses the evaluation truth angle;
  ABC uses truth minus C. This is explicitly an oracle diagnostic, never a blind
  search shortcut. A view absent from deployment is missing, not newly encoded.

The disk uses the same window offsets, shape and code-bank size across routes.
It equalizes total scoring opportunities. Legal-winner counts and the number
of windows outside the true-position neighborhood may differ and are reported.
Auxiliary scopes retain all code winners without deployment angle-bound
filtering, so different direction labels do not silently change opportunities.
These are explanatory score statistics, not alternate deployed success counts.

For each scope, record the admitted true identity/pose margin, strongest
wrong-location margin (>16px), wrong identity near the true location, and wrong
angle with the correct identity near that location. The latter categories and
their union have explicit separate fields. Report highest raw correlation among
admitted wrong-location candidates separately from the raw score at the
margin-winning false location. Never subtract a raw score from an identity
margin. True-minus-false gaps are computed within each statistic only.

Even if the true identity never wins a window, keep its raw score, identity
margin and rank at the nearest true-position window at every public phase.
The best of these phases is a labelled **post-selection diagnostic**; neither
truth nor its best phase enters proposal selection. No candidate or missing
aligned view yields missing values/reasons, never fabricated zeros.

`response_pairs.csv` reports spatial-minus-local, ABC-minus-matched-upright and
marked-minus-unmarked diagnostic differences. It explicitly decomposes the
margin-gap change into target-margin change minus false-margin change, with a
numerical residual check. The notebook displays paired means with available/
planned denominators. Different selected maxima/phases, interpolation, VAE
transfer and writer adaptation still limit causal interpretation: the matched
controls do not isolate a pure pre-rotation attenuation coefficient or prove
that background alone explains a failure. Unmarked subtraction is diagnostic
only, never used for detection.

All these calculations reuse saved encoder score fields and add no VAE calls.
CPU diagnostic time is logged separately from deployed scan time. As in V1,
full admitted candidates and nearest phase records are saved; large score
lattices remain transient. The new scope summaries are saved before release.

If V1 results exist at their default Drive location, the final report cell also
creates a read-only, separately hashed snapshot supplement. It adds available
gap and within-route objective differences without a model or new images.
It does not claim to reconstruct missing equal-search diagnostics or to match
V1's unequal codebooks. Missing/failed V1 counts remain explicit. A running V1
need not be stopped; a later snapshot can include its newly completed records.

## Review and next stage

All eighty outputs receive anonymous full-image and three-public-window
panels. The comparison has no PSNR gate. Existing display/record functions
support manual naturalness, prompt-fidelity and visible-artifact review.
The private configuration map is excluded from the review ZIP.

There is no automatic winner, retuning, additional optimizer step, new-source
generation, multi-channel writing, or nine-region expansion. After development
and human quality review, any supported configuration must be frozen for a
separate twelve-source confirmation with crossed coordinate/angle identities.
That would validate the fixed per-image optimizer on new sources, not a shared
one-forward embedder. Improvements on these four sources alone do not close
the method or establish novelty.

## Engineering validation

Use explicit `python -m pytest -o addopts= -q .../test_spatial.py` selection.
Tests verify exact old-loss gradients, budget, TRAIN/EVAL separation, candidate
statistic, exact frozen scanners, per-configuration gates, and backend control.

`validate_notebook.py` runs all cells using a separate CPU-only harness: one
preselected source for each configuration, sixteen updates each (64 total),
and forty acquisitions covering all configs, five arms and both keys. The
production denominators remain 256 updates/80 outputs/480 acquisitions; the
440 unexecuted acquisitions remain missing and the report remains incomplete.
No QA restriction is embedded in the delivered notebook. Resume and protected
source/older-notebook hashes are checked. These are engineering checks, not
real SD3.5 results or a naturalness review.
