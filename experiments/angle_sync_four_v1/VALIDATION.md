# Engineering validation — 2026-11-30

## Memory-loading repair after the first user-run Colab attempt

The user-run `d9eca06be5ef087f8b7c` has zero completed evaluation conditions. Both preparation logs end during checkpoint shard loading, with no Python exception/completion record. R subsequently lacks the public empty conditioning, and L lacks all 32 training sources. Host-memory termination is plausible, not confirmed: the old notebook did not retain process exit codes. This is an execution failure, not a negative watermark result.

The independent `CEG_WM_AngleSync_FourRoutes_RLWC_MemoryFix_Colab.ipynb` streams one text encoder at a time directly to GPU, caches exact pipeline conditioning, releases all text encoders, then loads a transformer-only latent-output pipeline. It keeps all three encoders, original precision policy, model revision, source roster, and scientific budgets. It disables unrelated TF/Flax imports. The previous notebook and failed run remain intact.

- 13 CPU tests pass under pinned diffusers 0.35.1. New coverage compares sequential conditioning bit-for-bit with the original `encode_prompt`, using randomly initialized tiny CLIP/T5 models; it then executes 20 actual pipeline scheduler steps with precomputed conditioning, all encoders/VAEs absent, and callback18 capture. No downloaded SD3.5 weights are used.
- A loader lifecycle test verifies at most one encoder is resident, direct-device/low-memory loading arguments, and completed-conditioning cache reuse.
- Dependency tests verify missing public/training/source caches fail before model allocation. Missing-observation report tests preserve denominators and use null metrics rather than zero successes.
- A child-process SIGKILL test verifies the notebook's parent records return code -9 and the signal name. A signal alone is not treated as proof of OOM.

- The repair notebook executed every cell on CPU toy models: all 2,496 planned conditions completed, all route/split statuses were completed, and input fixture hashes stayed unchanged. Artifact: `D:/CodexData/artifacts/angle-sync-four-routes-v1-20261130/memory-fix-engineering/ENGINEERING_ONLY_executed.ipynb`; fixture run `2507553e81bb6ee6d40c`. The final delivery only edits introductory Markdown after this execution; its embedded-code payload is identical.

The tests below describe the original delivery. Real T4 weight-loading capacity and real four-route results remain unverified locally.

## Original delivery validation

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
