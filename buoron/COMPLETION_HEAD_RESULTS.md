# BUORIN Completion-Head Experiment v0.1 — Results

**Status:** CPU experiment passed; metrics and visual preview uploaded.

- Workflow run: https://github.com/buorojeffery1-a11y/Video-studio-2/actions/runs/47909292928
- Evaluator change: commit `b9f27e3eeb8ca1842962d1aa771d37780c7a2677`
- Model: `BuorinTinyMotionCompletion-v0.1`
- Artifact: `buoron-completion-head-v0-1` (includes checkpoint, validation/test JSON, preview GIF, and generated test data summary).

## Held-out results

| Metric | Validation | Test |
|---|---:|---:|
| Clips | 8 | 8 |
| Frame pairs | 88 | 88 |
| Whole-frame MAE improvement vs copy-source | 38.59% | 39.82% |
| Changed-region MAE improvement vs copy-source | 42.43% | 43.01% |

Raw scores:

- Validation whole-frame MAE: model `0.03513`; copy-source `0.05722`.
- Test whole-frame MAE: model `0.02937`; copy-source `0.04880`.
- Validation changed-region MAE: model `0.16973`; copy-source `0.29483`.
- Test changed-region MAE: model `0.16094`; copy-source `0.28241`.

## What changed-region means

A pixel is included when the mean RGB absolute difference between target and source is greater than `8/255`. This is a proxy for changed/moving pixels. It is **not** a ground-truth occlusion mask and does not isolate newly revealed content perfectly.

## Dataset and limitations

The benchmark is synthetic only: 64 procedural clips, 12 frames per clip, 64×64 RGB, 48 train / 8 validation / 8 test. The clips contain geometric shapes moving across simple backgrounds. The results show improved reconstruction compared with copying the source frame on this benchmark; they do not prove realistic video generation, semantic understanding, prompt following, or reliable inpainting on real footage.

## Next engineering gate

Before treating this model as a real image-to-video engine, test on rights-cleared real video clips with a held-out split and evaluate motion consistency, newly revealed regions, temporal flicker, and visual quality. Then assess export size, latency, and memory on the target Android device. Do not promote this checkpoint as production-ready based only on synthetic results.
