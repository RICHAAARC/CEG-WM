# Engineering validation — 2026-11-30

This delivery has NOT run SD3.5 weights, Colab, or a GPU. No scientific success is claimed.

- 9 explicit CPU tests passed with the Colab-pinned diffusers 0.35.1 (local PyTorch 2.5.1 CPU). Covers actual-dtype budget and gradient, four-call public-conditioned reverse solver, analytic rotation sign/peak, disjoint source/key sets, bounded update reservation, missing-condition reporting, the L background class, a differentiable surrogate end-to-end chain, and a real tiny SD3Transformer plus the actual FlowMatchEuler scheduler/CFG step with backward gradients. The tiny transformer is randomly initialized and is not a real watermark experiment.
- The final embedded notebook executed top to bottom on independent 512-pixel synthetic RGB fixtures and a differentiable toy runtime. R_original/R/CW_original/C/W each completed 312/312 conditions. L_fixed and L each completed 312 pilot + 78 development + 78 held-out fixture conditions. All 2,496 planned fixture conditions completed. Toy training uses 2 train, 1 new dev, 1 test, 4 pilot sources and shortened updates; real defaults remain 32/4/12/4 sources and 16 W / 400 L updates.
- Input fixture file hashes before and after the complete notebook were identical. No Stage B real result was modified.
- Notebook nbformat validation and every code-cell compilation passed. Embedded code is self-contained. First real code cell only mounts Drive.
- Inspected the generated summary chart: route labels, /8 development denominator and separate L background acceptance overlay are visible. It is explicitly labeled DEVELOPMENT, not generalization.
- Existing tracked A/B/B1 and earlier notebooks were not edited.

Executed engineering notebook and raw fixtures are outside the repository:
`D:/CodexData/artifacts/angle-sync-four-routes-v1-20261130/engineering/ENGINEERING_ONLY_executed.ipynb`.
Final full-notebook fixture run: `engineering/results/runs/6ed6155c1a1751c1c78b`.

Remaining validation is the actual user-run Colab execution: gated model access, GPU/RAM capacity, real remaining-step gradient behavior, actual RGB quality, blind direction response and held-out shared-writer behavior. A fixed-budget negative result must not be interpreted as impossibility of the whole route or of sufficiently trained networks.
