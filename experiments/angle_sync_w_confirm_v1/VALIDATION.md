# W replication delivery checks — 2026-11-30

This delivery does not contain a real SD3.5/GPU experiment. It prepares the user-run Colab experiment only.

- 7 targeted CPU tests passed using pinned diffusers 0.35.1 and local torch 2.5.1 CPU. They verify unchanged scientific budgets, 12 disjoint prompt/seed sources, disjoint error-key sets, 27 distinct fractional-angle cache names, bit-identical original 35 scores under the extended reader, strict ranks/ties, missing-curve treatment, separate coarse/dense peaks, fixed offset denominators, missing-input prechecks, and incomplete PNG handling.
- The new notebook's embedded `frozen/` files are verified byte-for-byte (decoded source text) against every file embedded in the previous four-route MemoryFix notebook. The new wrapper invokes its W optimization function directly; new keys and angle offsets are evaluation-only.
- The final notebook executed top-to-bottom from an empty external output directory on differentiable CPU toy models: 2 fixture sources, 2 updates per identity, 12 total W updates. All 648 route conditions and 594 unique image/angle conditions completed; all offset groups have complete denominators. Real defaults remain 12 sources, 16 updates, 576 total updates, 3888 route conditions / 3564 unique conditions.
- A repeated prepare/write/read run preserved checkpoint, PNG, and per-angle score-file bytes. The stage-start audit record correctly changes on a new invocation; it is excluded from immutable scientific-cache checks. The initial engineering validator mistakenly included `execution/read_started.json` in that set; the validator was corrected without changing the experimental implementation.
- Both previous four-route notebook files remained byte-identical. The old experiment folders were not inputs to this validation and were not modified.
- Notebook schema validation and all code-cell compilation passed. The first code cell only mounts Drive. The original loading repair and parent process return-code logging are retained.
- Inspected the rendered two-panel offset plot: original/W labels, offset axis in degrees, fixed-denominator fraction axis, and separate 35/163-key panels are visible. The displayed values are surrogate engineering output, not scientific evidence.

Engineering artifact:
`D:/CodexData/artifacts/angle-sync-w-confirm-v1-20261130/engineering-final/ENGINEERING_ONLY_executed.ipynb`

Fixture run:
`engineering-final/results/runs/1a042f853023030c1250`

Real GPU memory, new-source directional response, added wrong-key competition, image quality and slight-angle tolerance remain to be measured by the user's Colab run. No automated success threshold or expansion is introduced.
