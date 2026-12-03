# Spatial competition objective: four-source 2x2 development

This is the authorized comparison of AB local vs spatial objectives and
pre-rotated ABC local vs spatial objectives. It reuses confirm01–04 from the
original strength-confirmation injection caches. Old notebooks and results
remain unchanged. The notebook is self-contained, needs no code uploads, and
creates `MyDrive/CEG-WM/angle-sync-spatial-objective-v1/runs/<identity>`.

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
and searches; their raw score margins are not equivalent SNR measures.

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
