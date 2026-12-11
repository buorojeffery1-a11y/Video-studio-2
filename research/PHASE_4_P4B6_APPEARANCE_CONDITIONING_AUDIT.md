# Phase 4 P4-B6 — Appearance-Conditioning Source Audit

Date: 2026-12-11

## Purpose

Explain why the P4-B5 12-epoch generator still produces soft, colour-inaccurate images, and identify a safe next step. This is a read-only source audit. No training, workflow dispatch, checkpoint change, or Phase 5 work was performed.

## Confirmed implementation facts

The current P4-B generator receives exactly 12 channels:

- 10 binary instance-mask slots;
- normalized depth;
- a depth-validity mask.

The ten instance slots are assigned by sorting visible instance IDs by total visible area within each clip. The model does not receive a semantic class label, object material, object colour, texture descriptor, lighting parameters, or reference-image appearance features.

The network is a compact U-Net with three encoder/downsampling stages, transposed-convolution decoder stages, and a sigmoid RGB output at 96×96.

The current reconstruction objective is global RGB L1 plus 0.1 image-gradient L1. It does not explicitly tell the model which appearance attributes belong to each individual instance.

The existing P4-A annotation audit checks RGB, segmentation IDs, depth decoding, and an object-count/visibility cardinality comparison. It explicitly warns that cardinality agreement does not prove exact segmentation-ID-to-object metadata mapping.

## Interpretation

This makes the current task under-conditioned for reliable object appearance. A mask and depth map can describe where an object is and its approximate depth, but they do not uniquely specify whether that object should be yellow, green, metallic, matte, textured, or illuminated in a particular way.

The model can learn dataset-level correlations, but it has no explicit per-object appearance input at inference. More epochs or a more elaborate pixel loss alone cannot reliably supply information that is absent from the conditioning input.

This is a stronger and more fundamental explanation for the colour/detail gap than simply assuming the decoder or loss is defective. It does not prove that the missing appearance channels are the only cause; limited data, 96×96 resolution, and model capacity also constrain quality.

## Evidence from the latest evaluation

The two P4-B5 12-epoch checkpoints were visually reviewed using representative frames from both seeds. The generated RGB panels remain soft and have noticeable colour/appearance mismatches relative to the target panels.

P4-C3 also showed the same direction across both seeds:

- generated boundary edge strength about 0.0501 versus target about 0.0774;
- generated boundary contrast about 0.0546 versus target about 0.0761;
- object-region mean RGB error about 0.1073.

These are low-level synthetic-data proxies, not semantic object-recognition scores or real-world quality measures.

## Recommendation — do not launch another training run yet

The next useful step is a read-only MOVi-A metadata feasibility audit:

1. Inspect the actual per-object metadata fields available in MOVi-A samples.
2. Determine whether colour/material/shape or other appearance descriptors exist.
3. Verify whether each metadata object can be mapped reliably to the exact segmentation instance ID across frames.
4. Check missing values, stability over time, and whether the fields are available at inference without reading target RGB pixels.
5. Only if this passes, design a small controlled experiment adding legitimate per-instance appearance conditioning while keeping the original P4-B checkpoint and test split untouched.

Do not derive appearance hints from target RGB pixels for model inputs; that would leak the answer into the conditioning data. If suitable metadata is unavailable or cannot be mapped reliably, document that limitation and consider a separate reference-image conditioning design later, under the user's explicit Phase 5 approval.

## Scope boundary

This audit does not approve or start P4-D, Phase 5, new model training, a new workflow, or a change to the official checkpoint. The 12-epoch P4-B5 checkpoint remains the strongest current candidate, not a completed general-purpose image generator.
