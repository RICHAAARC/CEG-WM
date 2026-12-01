# Blind coordinate synchronization pilot

Independent delivery: `notebooks/CEG_WM_BlindCoordinate_ABC_vs_ABReference_Colab.ipynb`.
This replaces the *next experiment*, not previous outputs. The unexecuted fixed-center
two-component draft is retained separately; it is not this comparison.

## What is compared

* **ABC**: a noncentral marker identifies original site `(A,B)` and channel `C`.
  The entire marker is pre-rotated by `-C`. An origin reference and content coexist.
* **AB_reference**: the same spatial role is filled by a canonical AB reference,
  without an extra angle identity. Origin reference and content remain.

Both have three learned per-image parameter patches and two spatial windows.
“Reference + content” names chains, not two physical patches. B retains spatial
identity, the public original layout and the same unknown-position problem.
The origin is not the center of the received crop. The reader's API accepts RGB
only, with a key and public assets bound in its constructor. Source assignment,
private trajectory, actual crop and actual angle are evaluation/writer inputs only.

## Finite design

Four **existing development sources**, confirm01–04, cover two noncentral sites
and two C identities. These are not four new held-out sources. One marker per
image, original 512 square, fixed scale. Three declared rotation/off-center-crop
poses retain the origin and marker; no arbitrary crop, scale, perspective or nine
zone claim. The zero-reference center differs from the observed image center in
all three poses, including zero rotation.

Each route starts from public keyed carriers and uses 16 Adam updates (lr .08),
4 writer branches and 10 VAE views/update. Models remain frozen. This is per-image
optimization at the original CEG sampling injection state, followed by its final
sampling step and VAE decode. It is neither shared training nor VAE-only injection.

Total relative L2 is 0.048 over the union of the two 24x24 latent windows (1088
spatial cells), with overlap counted once. All components share it; single arms
reuse the same scale. Actual dtype norms and whole-latent norms are recorded.
The union denominator differs from the old single-window experiment; this is not
an assertion of equal absolute strength to that experiment. Circular support,
new spatial codebooks and layout are common new assets. Their performance must be
measured; no old success or naturalness result transfers automatically.

No pixel MSE penalty or PSNR gate. All 40 outputs are reviewed anonymously with
the full image and all three public candidate/reference windows. Duplicate
unmarked outputs correspond to four independent hosts, not eight.

## Read and evaluate

Both readers scan the entire observed latent field with stride one (8 RGB pixels).
ABC uses five view angles and AB_reference three. ABC obtains theta=view+C; B
obtains theta=view. Both have public theta range ±12°, at most two proposals,
reference-only angle refinement ±2° by .5°, coarse xy offsets ±8/0 and RGB/VAE
translation polishing ±4 by 2 pixels. All view warps start from the received RGB.
Rectangular rotation uses isotropic pixel coordinates, not normalized square
affine coordinates. Only after geometry is frozen is content read once.

This implementation **does not claim early angle-search reduction from C**.
Compare actual encoder calls, wall time, successful restoration and quality.
Potential maximum encoder calls per detector are 73 (ABC) and 71 (B), with early
rejections reducing these. Oracle diagnostics are separate from detector cost.

For each of 4 sources × 2 methods × 5 arms × 3 poses, rerun the complete detector
with the main key and one independent wrong master key: 240 planned detector runs.
Training uses 8 negative keys per bank; evaluation uses a separate 32-key namespace.
The single wrong-master control is a small diagnostic, not a calibrated FPR study.
Content, marker and reference banks remain fixed throughout candidate processing.
A strict rank is not a calibrated positive watermark decision.

Full blind results are retained regardless of oracle performance. Known-pose
checks execute **after** blind decisions and may diagnose failure only. Report
proposal coverage, site/channel correctness, marker and predicted-origin error,
angle error, reference rank/margin, content rank/margin and full-search controls.
The joint diagnostic uses correct identity, ≤4 px marker/origin errors, ≤.5° angle
error, and content strict first. Actual content success is also separate, so this
pose tolerance cannot overwrite a failed content read or hide an otherwise good
content decision. These tolerances are declared diagnostics, not proven universal
requirements. Control rows are not genuine-chain success evidence even if random
geometry happens to resemble the assigned truth.

## Decision after this run

1. If oracle reference/content are unreadable, diagnose the new joint writer first.
2. If oracle works but proposals miss the marker/identity, diagnose spatial
   acquisition, rather than increasing the number of regions.
3. If acquisition works but the origin/content fail, use reported position and
   angle errors to separate geometry refinement from readback sensitivity.
4. Only compare direction utility once both have an operating blind chain under
   the same attack range. Keep losses, control responses, costs and all image
   quality reviews. No automatic winner, retuning, larger-angle or nine-zone run.

## Engineering

`build_notebook.py` freezes the previously published runtime payload and current
pilot code into a compressed, hash-checked notebook. Old notebooks are unchanged.
`test_coordinate.py` tests transforms, support, actual-dtype budget, blind API,
independent banks, gradients, spatial acquisition, read ordering and failure counts.
`validate_notebook.py` explicitly executes all cells with a CPU surrogate, then
checks source hashes and immutable resume. Neither uses real models or constitutes
watermark evidence. Colab is run by the user; writing needs the old source caches
and model access, while the read stage loads the encoder only.

Completed updates resume. An uncommitted reserved update remains a failure, rather
than silently adding another optimization attempt. Completed/failed detector rows
are retained and not replaced by hidden retries. Cumulative committed-call writer
time, complete stage logs and GPU peak allocation are preserved. A hard process
kill may leave the final interval unmeasured; the started process record remains.
