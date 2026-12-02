# Fixed 2px phase-grid blind acquisition

Independent notebook: `CEG_WM_BlindCoordinate_Phase2px_Search_Colab.ipynb`.
Image source: `angle-sync-blind-coordinate-v1/runs/26ab62de3183517a44f6`.
Prior reader source: `angle-sync-coordinate-check-v1/runs/db97b70fff3b775776f2`.
Output: `angle-sync-phase-search-v1/runs/<identity>`.

## Frozen scope and comparison

Four existing development sources, two writer variants (ABC and AB_reference),
five arms, three rotation/crop poses, main and one independent wrong master key:
240 paired conditions and 480 blind decisions. No images are generated or
optimized. Only saved RGB and frozen VAE encoding assets are read; private latent
caches are not needed. The 0.048 union writer budget and 16 writer updates are
historical input properties and are unchanged.

The baseline is the previous **per-angle translation-polished** reader, not the
older inexpensive coarse-angle reader. Both paths use exactly the same
`JointReferenceDetector`, original angle bounds and increments, 25-point xy
polish per angle, strict ranks, boundary rejection, keys and preprocessing.
Only acquisition changes:

* Baseline: original 8px VAE-lattice scan.
* Candidate: all 16 public RGB sampling phases `{0,2,4,6}²`, encoded separately
  for every public scan view, then all windows scanned with the original marker
  correlation. This covers a 2px spatial lattice in each rotated view. It is not
  interpolation of latent features and does not modify a frequency-domain
  watermark phase or carrier.

Positive input sampling offset moves image contents toward negative output
coordinates, so the offset is added back to each detected view position before
undoing the scan-view rotation. Rectangular rotations remain isotropic in pixel
coordinates. Phase, location and identity are selected blindly from received RGB.
All phases are run for every image and key; none is chosen with truth or per-image
retuning. The best full-field candidates across phases are deduplicated by the
original rule and only top2 remain. Old candidates are not forcibly retained.
Reference-only refinement selects geometry; content is read once afterwards.

The zero phase is reused from the same observed RGB/key baseline scan, with its
original numeric values. It is neither a source-image reference nor an embedding
record. Ground truth is introduced only after both blind decisions for reporting
candidate coverage, coordinate identity, marker/origin error, angle and content.

## Cost and null responses

Full scanning uses 80 VAE calls for ABC, 48 for B, compared with 5/3 originally.
Standalone worst-case total encodes including refinement are 548/516 versus
473/471. Actual candidate visibility can change refinement cost considerably.
The shared zero scan is added back in each standalone cost, while actual paired
execution cost is also saved. No speedup or universal feasibility is assumed.

All main-key no-content arms, unmarked images and wrong-master searches remain.
`new_accepts` on these controls is an undesirable response, not a success. Larger
search can increase background competition and false accepts. Strict ranks are
not calibrated FPR. Counts remain conditions from four sources, not independent
samples, and repeated hosts must not be treated as independent null images.

## Typed historical replay

The prior report combined scores, coordinate pixels, degrees and integer fields
in one maximum. This delivery leaves those results unchanged, but reports:

* content acceptance equality;
* selection status equality;
* selected geometric pose equality;
* score-field change (possibly involving different selected views);
* coordinate-field change in pixels;
* angle-field change in degrees;
* integer-field change;
* selected score error restricted to matching selected poses.

A boolean detection match cannot establish geometric/numeric replay. Tolerance
remains 1e-5; it is not loosened to force a pass. Comparisons in the new run use
the same environment. The original two runs and their failures remain intact.

## Outputs and stopping point

`paired_readout.csv` holds case-level ranks, margins, geometry errors, candidate
coverage and costs. `scan_phase_counts.csv` retains the fixed phase coverage.
Each result JSON stores both complete blind paths, retained phase candidates,
replay details and actual pair cost. `summary.json` retains all planned 240
conditions, including missing/failed cases. Resume skips saved success/failure
records; no hidden replacement, winner selection or nine-region expansion occurs.
Source images are unchanged; this run adds no image-naturalness claim.

## Engineering validation boundary

`test_phase.py` checks public phase enumeration, offset/rotation coordinate
mapping, zero-phase reuse, blind inputs, typed replay and preserved missing
denominators. `validate_notebook.py` executes every notebook cell on **20
predeclared synthetic cases**, covering both writer variants, all five arms,
both keys, all four sources and all three poses. No pretrained model is loaded.

The QA-only harness limits only its read execution, outside the delivered
notebook. The normal 240 denominator is retained; the other 220 are explicitly
missing and the QA production summary correctly says incomplete. Baseline replay
and immutable resume are verified for the 20 executed cases. This is bounded
engineering evidence, not a claim that all 240 were executed locally or that the
watermark works. The delivered Colab contains no QA case limit and runs all 240.
