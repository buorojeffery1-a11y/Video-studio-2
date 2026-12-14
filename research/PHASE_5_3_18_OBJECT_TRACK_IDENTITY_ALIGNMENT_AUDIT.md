# Phase 5.3.18 — Native/3D Object Track Identity Alignment Audit

This validation-only phase investigates the persistent MOVi-E clip 18 / object 7 mismatch from Phase 5.3.17.

For every validation clip, it compares each native 2D box track against the projection of every 3D box row over shared annotated frames. It records the identity (same-index) match and the best cross-index geometry match, including the top five candidates for the focus track.

## Interpretation

- If the same-index match is best, object-row identity is supported for that track; investigate geometry, visibility, occlusion, or projection assumptions next.
- If a different 3D row consistently matches much better, object indexing/alignment becomes a candidate explanation.
- Cross-matches are not causal proof: nearby or overlapping objects can produce ambiguous matches.
- A low matching score is not a real-world accuracy claim.

Uses MOVi-C and MOVi-E validation splits only, up to 32 clips each. Does not train, access test splits, create model/optimizer/checkpoint state, or modify shared projection code.
