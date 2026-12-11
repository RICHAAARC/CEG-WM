# 21-channel objective ablation V1

Independent opt-in Colab experiment. This does not change the production LF/HF
content chain or the previous factorial notebook. No discovery-stage rotation
enumeration. No new sources, carrier structures, budgets or extra update steps.

## Three objectives

1. **D**: exact archived baseline from `957dc03e84795f2fbd49`.
2. **score**: retain the identity rank constraint; replace margin-based spatial
   competition with correlation-score competition matching `winner_score`.
3. **direction**: add competition against real but direction-incompatible marker
   candidates. At simulated attack angle alpha, actual channels with
   `abs(C-alpha)<=2` are compatible and may support one another.

For each of the unchanged 21 training views, the score term is
`relu(.015 + max_false_winner_score - target_identity_score)`.
Wrong locations are outside the existing 16px neighborhoods of all actual
markers. Legal, positive-margin candidates are selected using TRAIN templates.
The added direction term is
`relu(.015 + max_incompatible_real_winner_score - max_compatible_own_score)`.
The incompatible candidate must win its real identity within16px of that real
marker's position. Empty negative collections use0, as in the old spatial loss.
Both terms have weight1 before the unchanged marker weight `.4/21`.
Identity loss and reference/content objectives are unchanged. No EVAL key or
test score is used in optimization. Training uses the old single encoded phase,
not additional16-phase optimization. The actual reader still uses16 phases.

This is a finite test of aligning the objective and adding direction competition,
not a guarantee of top2 coverage. Training may use known simulated geometry;
the detector remains RGB + key + frozen public assets only.

## Fixed configuration

Two cached sources test03/test04; identical public D layout and40-identity
dictionary,21 channels, radius4.5,12x12 marker windows. Keep zero reference and
nine copies at their prior positions. The large support and all masks remain
identical. The dictionary is shared between both sources and all arms.

Let N be the host norm over the old1600-cell union and B=.048N.
Squared-norm limits remain marker2B², reference.25B², content.25B².
Total relative limit is `.048*sqrt(2.5)`, **not .048**.
No-content arms omit content allocation without redistributing it. Each new
image starts from the same deterministic initialization and runs16 committed
Adam updates. This remains a per-image optimizer, not one-pass learned embedding.

## Reuse and fixed denominators

- Reuse original D and D_no_content images/readouts and large-template unmarked
  readouts. Verify baseline run hash, source, dependencies, reader and invariants.
  A mismatch stops; the code never silently regenerates the baseline.
- Each of score/direction has nine-content and no-content arms for each source:
  **8 new images /128 updates /3072 logical training encoding views**.
- Full comparison:630 physical frontend conditions,1260 key records.
  Reused270 physical/540 key records; new360 physical/720 key records with5760
  frontend encodes. Forty-five original center/midpoint/fractional attack angles.
- Backend fixed at `[-20,-9,0,9,20]`:140 key records,60 reused and80 new.
  Positive core30; content-null110, including all wrong keys, all no-content
  arms, and unmarked. Direct/blind/oracle routes retained for every planned case.
- Four reused marked images carry64 historical updates, never charged as new
  committed work. Timing tables keep archived records distinct from new cost logs.

Archive candidate paths and hashes remain referenced in `baseline_reuse.json`
and the copied capture records; large gzip candidate files are not duplicated or
rescanned. Original files remain read-only. New artifacts have an independent run
identity. Re-running all cells skips completed reads/images and resumes the
parameter/Adam checkpoint; terminal failures remain in denominators.

## Decisions and outputs

Detector ordering, NMS/top2, zero-reference refinement, actual support visibility,
content threshold, two-support/no-conflict rule, and strict.5degree/4px diagnostic
are unchanged. Controls and every failure are retained. Original thresholds are
development diagnostics, not independently calibrated FPR for this configuration.

`competition_readout.csv` separates compatible true score/margin, maximum false
location response, maximum incompatible real-marker response and same-unit gaps.
`channel_curves.csv` preserves all per-channel ranks and16-phase truth-nearest
diagnostics. `factorial_channel_pairs.csv` / `factorial_closure_pairs.csv` compare
score−D, direction−score, direction−D. `candidate_paths.csv` and
`region_readout.csv` preserve the complete backend. `summary.json` distinguishes
center/midpoint/fractional capture, incompatible real top2 occupancy, nonzero-angle
content recovery, oracle readability, failures and controls.

Naturalness review is required for all8 new images, especially the test04 sky.
Natural detail changes are allowed; no PSNR hard gate. If only local true scores
increase while compatible blind capture remains poor, do not increase budget,
relax labels, or automatically extend the experiment. This notebook stops after
reporting. No automatic new-source validation.

## Engineering checks

`validate_notebook.py`: notebook/schema, unchanged frozen assets and reader,
writer/optimizer AST equality, dtype budget constraints, compatible-neighbor
gradient semantics, full new spatial loss gradients and TRAIN/EVAL separation.
`execute_engineering.py`: all-cell CPU run with explicitly disclosed ToyRuntime,
local loss surrogate, synthetic proposals, and reduced reference grid; no SD3.5
claim. `check_resume.py`: completed-run zero-work, repeated inspection, checkpoint
restart and fixed failure denominators. Real results await user-run Colab.
