# Phase 4 — P4-B3 Visual Review

Date: 2026-12-11

## Purpose

Record the human-readable visual review of the labelled P4-B/P4-B3 comparison artifact. This review does not train models or modify checkpoints.

## Evidence reviewed

Artifact: `p4b-p4b3-labelled-visual-comparison`  
Workflow run: [48784711034](https://github.com/buorojeffery1-a11y/Video-studio-2/actions/runs/48784711034)  
Contact sheets:
- `CONTACT_SHEET_seed_20261230.jpg`
- `CONTACT_SHEET_seed_20261231.jpg`

Each sample shows, left to right: input instance mask, target MOVi-A RGB frame, original P4-B output, P4-B3 baseline output, and P4-B3 region/boundary-improved output.

## Visual findings

### Seed 20261230

- The P4-B3 improved output has a visible green/olive colour shift relative to the yellow target object.
- It does not show a convincing improvement in target colour reproduction or fine detail over the matched P4-B3 baseline.
- Both P4-B3 outputs remain visibly smooth and under-detailed compared with the target.

### Seed 20261231

- The P4-B3 improved output shows a conspicuous dotted/checkerboard-like texture on the main object across the displayed samples.
- This is an undesirable visual artifact and is not present to the same degree in the matched P4-B3 baseline.
- The baseline is smoother, although it still has colour and detail errors.

### Original P4-B reference

- The original P4-B output is also blurred and colour-inaccurate relative to the target.
- In these samples it does not show the same pronounced checkerboard artifact seen in the seed 20261231 P4-B3 improved output.

## Decision

**Do not promote the P4-B3 improved loss/checkpoints as the Phase 4 reference.** Keep the original P4-B checkpoint as the reference and preserve P4-B3 baseline/improved checkpoints as experimental artifacts.

The numerical results previously showed improvements in object-region colour, boundary-error and contrast proxies, but the visual review reveals a cross-seed stability problem and a visible artifact. The numerical proxy gains are therefore insufficient to justify promotion.

## Limitations

- This is a qualitative review of 12 displayed held-out samples per seed, not a complete perceptual evaluation.
- Data are synthetic MOVi-A at 96×96.
- No real-world image generalization is established.
- The visual evidence does not identify the exact technical cause of the checkerboard pattern. It should be investigated, not assumed to be caused by a particular layer or operation.

## Next recommended work

Before another training run, inspect the P4-B3 loss implementation and training outputs for causes of the cross-seed artifact. If a follow-up experiment is approved, isolate one change at a time, retain matched seeds and the original checkpoint, and evaluate both numeric metrics and labelled previews. Do not begin P4-D sequence consistency testing until the image generator is visually stable enough to justify it.
