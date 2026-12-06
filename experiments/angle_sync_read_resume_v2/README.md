# Detection-only resume V2

Target: existing run `11d258d9f4175b307e9f`. User confirmed runtime disconnected.
Notebook restores the exact V1 embedded worker and imports it unchanged. The new driver lives outside that frozen worker directory. No generation, prepare, restore or optimization stage is exposed.

Run all on a GPU runtime, mount the same Drive, provide HF_TOKEN. Reuse T4 when available. Completed results and explicit failures are retained. Only `started_unresolved` records are copied into `read_resume_history/<event>/`, byte-verified, then removed from the active slot to allow the unchanged reader to retry. Missing conditions are read normally. A subsequent disconnection uses the same procedure. Do not run two workers concurrently.

The driver checks the existing run identity, frozen worker hashes, CAL assets, 24 completed writing units and 120 saved image paths. Existing reader checks image hashes when reading. Old aggregate reports are archived once before recomputation. Read attempt environment and abandoned read attempts are separate logs. Lost interrupted compute remains unknown; the earlier additional write attempt remains in resume accounting.

Validation: `validate_delivery.py` checks unchanged embedded worker, stage list, placeholder archival, completed/failed preservation, repeat recovery and corruption rejection using CPU fixtures. All code cells compile. No real model, Colab or GPU execution was performed in delivery validation; full 720-condition and visual-review results remain pending.
