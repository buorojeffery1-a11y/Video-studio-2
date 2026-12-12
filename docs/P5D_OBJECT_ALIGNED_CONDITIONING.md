# P5-D — Object-Aligned Attribute Conditioning (Design + Data Verification)

## Status

**Design and deterministic data-preparation tests only. No training is authorized or started.** This phase is isolated on `research/p5c-film-conditioning`. The trusted P4-C5 checkpoint, its source, and the main branch remain unchanged.

## Why P5-C did not establish prompt following

P5-C supplied one global 15-value multi-hot vector. It could say that a scene contains a small object, a blue object, and a sphere, but it could not say which attributes belong together or which object they describe. Meanwhile, its 25-channel scene input already contained object-aligned appearance maps. The matched and shuffled prompt results were consequently almost identical.

## P5-D data representation

Keep the original 12 geometry/depth channels unchanged:

- 10 instance-mask channels (one slot per selected object)
- 1 normalized depth channel
- 1 depth-validity channel

Build the appearance/conditioning maps from the structured attributes for each object, aligned to that object's segmentation mask. Preserve the established P4-C4/P4-C5 channel order:

1. RGB colour: 3 channels
2. Material: one channel per training vocabulary value plus an unknown channel
3. Shape: one channel per training vocabulary value plus an unknown channel
4. Size: one channel per training vocabulary value plus an unknown channel

For every selected segmentation ID `oid`, its metadata row is `instances[oid - 1]`. Write that object's colour and one-hot category values only inside pixels where the resized segmentation equals `oid`. Background and unselected objects remain zero in these appearance maps.

The expected P4-C5 input is still 25 channels (12 geometry/depth + 13 appearance). The implementation must assert this when using the P4-C5 vocabulary; it must not silently reorder or resize channels.

## Controls that must be tested

All controls keep the same segmentation masks and geometry/depth channels fixed:

- **Correct attributes:** each object's own descriptor is rasterized inside its own mask.
- **Object-swapped attributes:** descriptors are permuted between object IDs while masks remain fixed. This directly tests whether object-to-attribute binding matters.
- **Zero attributes:** appearance maps are zeroed as a stress/control condition. Because P4-C5 was trained with appearance channels, this is an out-of-distribution ablation and must not be treated as a fair baseline by itself.

Use held-out scenes and report per-scene results. Do not shuffle whole clips as a substitute for object-level swaps. Ensure test scenes contain at least two visible objects with distinct descriptors; otherwise the swap control is uninformative.

## Verification gates before any model experiment

1. Unit tests prove each object's maps occupy only its own mask.
2. Unit tests prove swapping descriptors swaps the attribute maps without changing segmentation.
3. Unit tests cover unknown categories, invalid IDs, mismatched metadata lengths, malformed RGB values, and shape/channel counts.
4. A data-only verification run confirms 12 + 13 = 25 channels and no changes to the checkpoint hash.
5. Only after those gates pass should a separate proposal define a frozen-checkpoint evaluation. Any training or fine-tuning requires fresh, explicit approval.

## Scope and limitations

This is structured per-object attribute conditioning for synthetic MOVi-A scenes, not unrestricted natural-language understanding, arbitrary photographs, reference-image conditioning, or general-purpose text-to-video. A later natural-language layer would need to parse user instructions into object-specific descriptors and resolve object references; that is not part of this phase.
