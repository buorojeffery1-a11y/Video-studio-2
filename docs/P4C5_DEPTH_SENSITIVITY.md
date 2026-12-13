# P4-C5 Frozen Depth Sensitivity Diagnostic

This manual-only diagnostic compares two constant values in input channel 10
while keeping every other input channel unchanged:

- `0.50`: the existing procedural adapter's synthetic flat-depth placeholder.
- `0.1798378807`: the global mean normalized depth measured in the 256-clip
  MOVi-A training-input audit.

The second value is only a sensitivity probe. It is **not** a reconstructed
scene depth map and should not be treated as a better default without further
evidence.

## Run

1. Open **Actions** in the GitHub repository.
2. Select **P4-C5 Frozen Depth Sensitivity Diagnostic**.
3. Choose **Run workflow**. The defaults use the existing adapter branch and
   previously completed checkpoint run.
4. Open the completed run's `p4c5-depth-sensitivity` artifact.

The report includes each output's range, mean and standard deviation, plus
MAE/RMSE/max-absolute difference between the two predictions.

## Safety and interpretation

- Trigger: `workflow_dispatch` only.
- Downloads an already-trained checkpoint; it does not start a training run.
- Verifies the checkpoint SHA256 before inference.
- Loads with `compile=False` and `safe_mode=True`.
- Calls `predict()` only. No `fit()`, optimizer, gradient update, checkpoint
  save, or fine-tuning.
- The checkpoint is not modified.
- Output differences measure sensitivity to the input depth value only.
  They do not establish correct geometry, prompt understanding, or video
  generation quality.
- The categorical metadata remains explicitly unknown; no semantic category
  mapping is guessed.
