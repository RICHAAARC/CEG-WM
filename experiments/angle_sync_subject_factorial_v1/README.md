# Subject-nearby carrier-size × synchronization-energy comparison: geometry gate

Current status: **stopped before writing**. The authorized large-carrier prerequisite failed.

The two frozen subject masks are exact copies of run `c3880fa294a0e45ac791`. On the public 8px grid (centers 48..464), retaining the old reference/nine-content supports, radius 4.5 carriers cannot fit 21 disjoint actual supports within the predeclared 128px maximum neighborhood. Binary set packing found and certified maximum counts **18 (test03)** and **15 (test04)**. This is a finite-grid geometric result, not a global impossibility theorem or watermark result.

`solve_layout.py` checks the declared 0/32/64/96/128px distance sequence, then computes a maximum-cardinality witness at the same final limit. Distance is measured for all pixels of each nonzero latent support. `assets/public_layout.json` retains the solver states and witnesses; its public 21-channel dictionary is empty because the gate failed. The witness supports are not an approved 18/15-channel substitute.

The independent self-contained Colab embeds the exact masks and CPU scripts, saves a new run, verifies witnesses again in pixel space, displays capacity diagrams, and supports resuming completed geometry records. It does not generate, optimize, encode, or crop images. It **does not implement or run the four-arm writer**. It records all ten planned images and 160 planned updates as not executed. Do not describe it as the completed factorial GPU notebook.

Planned comparison remains A radius3.5/original synchronization energy, B radius4.5/original, C radius3.5/4× synchronization squared amplitude, D radius4.5/4×, plus D no-content. Reference/content absolute allocations and old 1600-cell norm denominator stay fixed. The enhanced total cap is `.048*sqrt(2.5)`, not four independent module caps. The original-view discovery protocol would remain unchanged. These budget and detector definitions are plans, not executed measurements.

No silent increase of neighborhood, decrease of carrier/count, support overlap, or alteration of reference/content layout is permitted. A new structural decision is required before a matched four-arm write can be implemented. Existing experiments and failures remain untouched.

Build with `python build_preflight.py`; execute the actual CPU notebook and its resume check with `python verify_preflight.py OUTPUT_DIRECTORY`. Only Drive mounting/install cells differ between local and Colab execution, detected by environment; no geometry surrogate is used.
