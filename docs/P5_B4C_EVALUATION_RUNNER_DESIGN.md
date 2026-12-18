# P5-B4C Evaluation Runner Design

## Purpose

Define a reproducible, inference-only evaluation of a P5-B4 checkpoint after a separately approved training run. This document does not authorize training or checkpoint creation.

## Inputs

- One explicitly selected checkpoint produced by an approved P5-B4 experiment.
- The existing bounded MOVi-A official validation prefix (16 clips for the pilot).
- The exact tokenizer vocabulary and model configuration saved with that experiment.
- A deterministic evaluation configuration and seed.

The runner must refuse to proceed if the checkpoint, vocabulary, model configuration, or validation split metadata are missing or inconsistent. It must not silently initialize random weights and describe the result as trained-model evaluation.

## Required safeguards

- Validation split only; never enumerate or open the TFDS test split.
- No optimizer, backward pass, gradient updates, scheduler, or checkpoint writes.
- Load model weights strictly; fail on missing or unexpected keys.
- Use evaluation/inference mode and disable gradient tracking.
- Record checkpoint hash, source commit, dataset identifier/split, clip count, tokenizer/config hashes, seed, and software versions.
- Keep the pilot bounded to the 16 official validation clips.
- Do not fit or expand tokenizer vocabulary using validation captions.
- Write metrics/reports only to a designated output directory.

## Metrics

1. Visible-point trajectory MAE (normalized x/y coordinates), with the visibility mask applied.
2. Visibility precision, recall, and F1 at a declared threshold.
3. Per-example and aggregate counts; report the number of visible points used.
4. Caption counterfactual: compare predictions for the original caption and a direction-flipped caption while holding video/track input fixed. Report paired per-example deltas and a bootstrap confidence interval. This is diagnostic, not proof of causal understanding.
5. Report failure/skip counts and reasons. Never silently drop malformed examples.

## Interpretation

- Compare against a clearly defined non-trained baseline.
- Report metrics and uncertainty; do not claim capability from a small pilot alone.
- A direction-flip result near zero or with uncertainty spanning zero means directional conditioning is not demonstrated.
- Validation results are for model selection/diagnosis only; do not tune repeatedly against this tiny prefix and present it as an unbiased final benchmark.

## Exit criteria

The runner is ready only when unit tests cover strict checkpoint loading, split enforcement, no-gradient inference, masking, deterministic paired evaluation, and report metadata. Actual execution requires a valid checkpoint from a separately approved training run.

## Explicit non-actions

This stage creates no model weights, optimizer state, checkpoints, or training jobs and does not access the held-out test split.
