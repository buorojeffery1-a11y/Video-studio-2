# P4-C5 Frozen Checkpoint Inference Smoke Test

This is a manual, inference-only compatibility check. It downloads the already-trained
`p4c5-ssim_detail-seed-20261231` artifact from workflow run `48873035385`, verifies
the SHA256 of `best_model.keras`, prepares one 24-frame prompt-conditioning clip, and
calls Keras `predict()` once.

## Run it

1. Open **Actions** in the GitHub repository.
2. Select **P4-C5 Frozen Checkpoint Inference Smoke Test**.
3. Choose **Run workflow**. The defaults select the research adapter branch and the
   existing P4-C5 checkpoint run.
4. Wait for the job to finish, then open the `p4c5-frozen-inference-smoke` artifact.
   It contains `preview.gif`, `prediction.npz`, `metrics.json`, and the scene JSON.

## Safety boundaries

- The workflow is triggered only by `workflow_dispatch`.
- It downloads a prior artifact; it does not launch or depend on a training workflow.
- The script checks the checkpoint SHA256 before loading.
- The model is loaded with `compile=False` and used only through `predict()`.
- No optimizer, `fit()`, gradient update, checkpoint save, or fine-tuning is performed.
- The test does not modify the original checkpoint.

## Interpretation

A passing result proves that the saved model can be loaded and that the new procedural
conditioning tensor satisfies its input/output contract. It does **not** prove useful
prompt understanding or good generated-video quality. The adapter uses synthetic flat
depth and explicit unknown material/shape/size categories, which may be out-of-distribution
for the MOVi-A-trained model. The GIF is a diagnostic preview, not a quality benchmark.
