# Phase 5.3 — Variable-object scene architecture proposal

## Status and safety boundary

Design and tensor-contract stage only. This phase does **not** instantiate a model, load a checkpoint, create an optimizer, train, fine-tune, or write model weights. P4-C5 and its checkpoint remain frozen and unchanged. The existing Phase 5.2 adapter remains a read-only source-data preservation layer.

## Why a new architecture is needed

P4-C5 consumes a fixed 25-channel image tensor with ten instance-mask channels and synthetic appearance channels. MOVi-C/E can contain more than ten objects and do not supply the P4-C5 material/shape/size appearance labels. Directly forcing MOVi-C/E into that tensor would either discard objects or fabricate labels. The new model must therefore use a variable-size object set, not a fixed stack of object-mask channels.

The existing `BuorinTinyMotion` family is a compact frame-warp / flow-completion research baseline. It predicts displacement and visibility from an image; it is not a general text-to-video generator and cannot synthesize unseen scene content by itself. The Phase 5.3 design is a separate successor proposal, not a replacement claim.

## Proposed architecture: object-centric two-stream renderer

1. **Dense visual stream** — encode observed RGB frames plus explicitly decoded geometry channels (depth, normals, object coordinates) and camera features. Keep source encodings and decoded values separately traceable.
2. **Object-token stream** — create one token per metadata row. Candidate inputs are category ID as a categorical value, scale, 3D position, quaternion, linear/angular velocity, visibility, image position, 2D/3D boxes, physical properties, and `is_dynamic` when present. Missing values carry explicit validity masks; they are not silently replaced with invented labels.
3. **Object visual pooling** — pool dense image features using the original segmentation IDs, associating object row `i` with segmentation ID `i+1`. Preserve metadata rows even when an object is fully occluded or not visible in a particular frame.
4. **Set interaction block** — use permutation-equivariant self-attention over object tokens. Batch padding is only to the largest object count in that batch and is paired with a strict attention mask. There is no global ten-object cap or top-k truncation.
5. **Camera/temporal block** — condition on camera pose and per-object trajectories across frames. MOVi-E camera movement must be evaluated separately from static-camera MOVi-C so camera motion is not mistaken for object motion.
6. **Spatial fusion and RGB decoder** — project object tokens into spatial feature maps using masks, geometry, and depth-aware occlusion, fuse with the dense background stream, then decode an RGB frame. This is a proposed research architecture; visual quality is not established.

## First training target (future, requires separate approval)

Start with controlled next-frame / short-horizon RGB prediction on synthetic MOVi clips, not free-form prompt-to-video. Use train for fitting, validation for model selection, and keep test read-only until a design is frozen. Compare against the frozen P4-C5 control on matched clips and report MAE, PSNR, SSIM, temporal consistency, object-presence recall, and object-ID/trajectory consistency. Report results by object-count bucket and by camera-motion condition.

## Canonical tensor contract

- Per scene: object feature matrix `[N_i, F]`, where `N_i` is the true object count.
- Per batch: features `[B, N_max, F]`, boolean valid-object mask `[B, N_max]`, and true counts `[B]`; `N_max` is computed from the current batch only.
- The attention mask must exclude padding keys and queries. Losses and object metrics must also exclude padded rows.
- Segmentation tensors keep original integer IDs: background `0`, object row `i` maps to ID `i+1`. Never compact or reorder IDs without an explicit mapping table.
- Geometry tensors must be decoded using the dataset's documented ranges/encoding metadata before normalization. uint16 depth, normals, and flow must not be treated as already-physical float values.
- `asset_id` is retained for traceability but should not be a default learned shortcut feature; assess held-out-asset generalization. Do not infer human-readable meanings for numeric category IDs without the official label map.
- Any missing field has a value plus validity mask (or is omitted from the feature vector with schema recorded); never synthesize appearance labels that MOVi-C/E do not provide.

## Risks and required checks before implementation

- **Identity alignment:** verify segmentation ID ↔ metadata row mapping for every clip and every frame.
- **Occlusion:** invisible metadata rows remain present; object losses use visibility masks without deleting tokens.
- **Variable counts:** test scenes below, at, and above ten objects, including the observed high-count range.
- **Camera motion:** separate MOVi-C and MOVi-E metrics and camera-conditioned ablations.
- **Encoding:** decode depth/normal/flow with official dataset ranges; validate against source values before model use.
- **Shortcut learning:** avoid raw asset-ID memorization and evaluate held-out assets/backgrounds.
- **Synthetic-domain gap:** success on Kubric/MOVi is not evidence of real-world video understanding or photorealistic generation.

## Phase 5.3 acceptance gates (no training in this commit)

1. Pure tensor-contract tests pass for variable counts, padding masks, and segmentation IDs.
2. A read-only dataset preflight confirms object counts, source-field availability, encoding ranges, and camera-motion coverage.
3. A separate architecture implementation proposal specifies exact feature normalization, attention masking, loss masking, and parameter budget.
4. Only after the user explicitly approves a training experiment may any optimizer or training workflow be enabled.

## Current implementation in this phase

`research/p53_variable_object_contract.py` implements only dynamic batch padding and segmentation-ID validation using NumPy. It has no model imports or training side effects.
