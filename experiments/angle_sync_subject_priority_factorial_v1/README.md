# Subject-priority 21-channel carrier-size × synchronization-energy factorial

This is the **runnable writing/detection experiment**, not the previous 128px geometry-only notebook. The independent output root is `CEG-WM/angle-sync-subject-priority-factorial-v1`. No old image, result, or notebook is overwritten.

## Frozen geometry

Full-frame legal public 8px grid, centers48..464. The objective first maximizes supports entirely within the saved subject mask, then minimizes the sum of squared maximum full-support distances to the subject. There is no128px distance cutoff. This is not a minimax objective. Both source layouts have feasible21-marker packings with the existing reference/content positions unchanged; therefore the authorized movable-content fallback was not needed. Maximum distances are147.868px/test03 and199.249px/test04. The finite MILP reports optimality for its objective on this grid, not arbitrary continuous geometry.

Large support:12×12latent window with radial outer4.5/inner3.5,60nonzero cells. Small support:outer3.5/inner2.5,32cells, same read window. Every marker support is disjoint from other marker/reference/content supports; read windows may overlap. Original content masks, including their historical fixed cutouts, and positions remain exact. Post-rotation support multiplication is preserved.

Two layouts are merged into one40-identity public dictionary. Each identity uniquely maps to a public position and direction. Every detection asset includes the entire dictionary, independent of the input source or actual layout. The reference/nine-content public positions are common to both layouts, so there is no private downstream layout selection. Source assignments are used only by the writer and post-detection truth audit. Saved final unmarked RGB masks do not establish injection-time adaptive layout selection or crop robustness.

## Four arms and costs

| Arm | Carrier radius | Synchronization squared-amplitude multiplier | Content |
|---|---:|---:|---|
| A |3.5|1|Nine copies|
| B |4.5|1|Nine copies|
| C |3.5|4|Nine copies|
| D |4.5|4|Nine copies|
| D_no_content |4.5|4|None; quota unused|

Two sources×five writes=10images,16committed updates each=160. All31components (or22without content) are optimized together from fixed keyed initialization. Frozen SD3.5/VAE, unchanged sampling trajectory injection and loss. This is per-image optimization, not one-forward shared embedding.

Let B=.048×the old1600-cell host-union norm. Original marker/reference/content squared-norm quotas are.5/.25/.25×B²; stronger marker quota2×B² with reference/content unchanged. Stronger total bound is.048√2.5≈.075895 in the old denominator. Actual stored-dtype component and full-field norms are checked; no source-specific quota tuning, step extension, or content-quota redistribution.

Each update uses21marker-center views and3reference/content views; planned3840training encodes and4000backward calls. Same16steps does not imply old runtime. The runtime loads the diffusion model once when writing is pending, releases it before reading, and reuses the VAE.

## Blind evaluation

45frontend angles:21centers+20integer midpoints+four frozen seed20261210 fractional angles.540physical conditions;1260key/template conditions. Unmarked images use one shared16-phase encoding for both radii and both keys. Discovery never rotates the input; fixed winner_score/NMS/top2. Angles are inputs only to attack generation and later audit.

Backend runs only[-20,-9,0,9,20]:60physical conditions,140key/template paths,40positive core paths and100content-null paths. Original joint/single proposal handling, zero-reference refinement, actual support visibility, nine-copy decision and threshold remain unchanged. Direct/blind/oracle decisions and strict≤.5degree/≤4px geometry are distinct. Expanded dictionary/rules are not independently FPR-calibrated.

`capture_curves.csv` includes real off-direction top2 and strongest real off-direction responses. `channel_curves.csv` preserves all16near-truth phase diagnostics and legal-candidate score/margin, false peaks, same-unit gaps and ranks. Truth-nearest diagnostics never feed detection. `factorial_channel_pairs.csv` compares B−A/C−A/D−B/D−C with explicit missing values; `factorial_closure_pairs.csv` preserves gains and losses. `candidate_paths.csv` and `region_readout.csv` retain every backend path and copy.

## Delivery and validation

Run all in Colab with the existing Drive source cache and HF_TOKEN. All worker code and frozen public layout are embedded; no uploads. Completed paths skip, interrupted writes restore the last committed parameters/Adam state, explicit failures remain terminal, and backend scalar caches resume. No seventeenth update. Use one process per result directory.

`validate_notebook.py` tests real CPU geometry, stored-dtype budgets, gradients, the full16-phase four-bank scanner with ToyRuntime, and direction-aware audits. `execute_engineering.py` executes all notebook cells using explicitly labeled ToyRuntime, local spatial-loss surrogate, synthetic candidates, and reduced reference grid; this is not real-model evidence. `check_resume.py` verifies interrupted checkpoint equivalence and retained failure denominators. Real SD3.5 outcomes and all10new-image naturalness reviews remain pending user execution.

The geometry solver and old128px failure are retained separately. This experiment does not add crops, extra channels, extra budget levels, or new sources automatically.
