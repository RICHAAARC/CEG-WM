# Saved RGB carrier-support eligibility comparison

Source: `angle-sync-nine-region-v1/runs/ed8e5de512aea702b3ab`.
New notebook: `CEG_WM_NineRegion_SupportVisibility_V1_Colab.ipynb`.

Only eligible content regions change. Project every corner of each nonzero public
latent-mask cell through the archived reference-selected transform. A region is
eligible iff all those corners are inside received bounds (1e-9 numerical
tolerance). This is nominal carrier support, not a statement that VAE RGB
receptive fields stop at those boundaries. No threshold/margin is tuned to the
observed slot6 failure.

All saved top2 proposals, poses, geometry classes, representatives and existing
content scores are immutable. The original acceptance function is reused without
changes: same keys/banks, threshold, two supports, conflict rule, single-copy
category and ambiguity handling. Added regions may increase support OR introduce
conflicts. Removed regions and their old scores remain in the audit. Original
full-window geometry diagnostics retain their exact definition.

32 physical conditions, 128 key-mode conditions, 384 direct/blind/oracle paths,
96 negative key-mode conditions per path. No arm or true crop/pose is available to
eligibility; evaluation reconstructs received RGB from the archived saved image
and fixed attack. Truth support sets are computed only after detector decisions.
Unmarked RGB is read from the original source run referenced by source `run.json`;
no private latent or generation cache is read.

Existing scores are reused bit-for-bit. Exact saved views needed by new slots are
encoded once and shared across regions/keys. Content scores are checkpointed per
view, with completed/failed conditions retained across resumes. Overlapping old
regions are rescored only to measure cross-hardware drift, never to replace old
evidence. Missing old inputs, modified hashes, mismatched frozen source code or
baseline decisions stop the inspection. Source hashes are rechecked after reads.

No model generation, decoding, optimization, acquisition or reference search is
called. Frozen modules include old writer definitions for import compatibility;
they are not invoked. Only the VAE encoder is used. Outputs use an independent
content-addressed run directory. The notebook is self-contained, Run all, with
Drive mount/HF token and a Colab GPU. Engineering validation is separate from
real VAE results; quality and independent FPR calibration remain pending.

The two-source source set and new eligibility rule are development diagnostics.
This does not repair 45.5-degree acquisition, prove arbitrary rotation, or
establish bit-message decoding. No new experiment stage is automatically run.
