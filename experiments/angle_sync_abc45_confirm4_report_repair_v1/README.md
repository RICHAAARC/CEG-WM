# ABC45 confirm4 report-only repair

Original run: `angle-sync-abc45-confirm4-v1/runs/ffd7bfbe2b6e5ab82142`.
The user log shows four completed images,64 committed updates and88 completed reads. Drive `read_progress.json` independently records processed88/remaining0. The original report crashed during CSV serialization, before final summary generation; the partial CSV is not a complete result table.

## Cause

The original reporter filtered dictionary/list values from each audit row, but a missing `correct_candidate` is `None`, so that structural field leaked into only some CSV rows. The writer took its columns from the first row, then rejected later rows containing the extra key. The earlier CPU harness gave every condition the same missing-candidate shape, so it did not exercise this mixed schema. The requires-grad-to-scalar warning in the budget check is not the exception that stopped this run.

## Repair and scope

`repair_report.py` has no model, Torch, VAE, optimizer or original experiment execution imports. It reads the pre-existing JSON/PNGs, checks frozen run/code identity and source hashes, then reconstructs the same summary, curves and costs. Structural fields are excluded by name even when null; scalar CSV columns are the union across all rows. Missing scalar values stay empty, failures/missing cases stay in the fixed88 denominator.

Outputs are independent under the original run's `report_repair_v1/`. Original run.json, partial CSV, source images, readouts, optimization records and logs are unchanged. A repair receipt records input hashes checked, no new generation, no optimization updates and no model calls. No scientific acceptance rule or source selection changes.

Colab notebook: `CEG_WM_ABC45_Confirm4_ReportRepair_V1_Colab.ipynb`. CPU runtime, same Drive, Run all; no HF_TOKEN or model download. It also displays the four existing marked/unmarked pairs for quality review. The notebook does not rerun the original `run` stage or automatically continue research.

## Validation

The regression reproduces the old mixed dictionary/null CSV exception, tests both record orders plus failed rows, preserves missing scalars, executes all9 notebook cells with synthetic persisted records, and compares every frozen original summary field against the repaired report. Original fixture files are hash-identical afterward. Real Drive method outcomes are not inferred from this CPU regression.
