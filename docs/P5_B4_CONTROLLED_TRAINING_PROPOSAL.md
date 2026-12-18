# P5-B4 controlled training experiment proposal

**Status:** Proposal only — NOT approved or executed  
**Prepared:** 2026-12-18  
**Branch:** `research/framegen-stage2-batch-01`

## 1. Purpose

Run one small, reproducible experiment to determine whether the P5-B4 text-conditioned video/trajectory model can learn useful motion-conditioned trajectory predictions from the real MOVi-A training data.

This is a research gate, not a product-training run. A successful loss decrease alone is not evidence that the model follows the requested direction.

## 2. Evidence available before training

The following checks have passed:

- Real MOVi-A inference smoke: 64 training clips and 16 official validation clips loaded; four distinct clips per split were forwarded through the model; video tensor shape was `[4, 8, 3, 32, 32]`.
- Read-only integrity audit: 64 training clips, 444 object tracks and 9,993 visible trajectory points; 16 official validation clips, 85 object tracks and 1,945 visible trajectory points; zero integrity errors.
- The caption adapter intentionally filters tracks that do not meet its visibility, continuity, motion-label and grounded-attribute requirements. The smoke currently yields 265 captioned training tracks and 54 captioned validation tracks.
- Vocabulary is derived from training data only. The validation-only word `upward` must remain unknown unless it independently occurs in training data; validation must never be used to expand the vocabulary.

These bounded prefixes are sufficient for a first pipeline/learning pilot, not for a general capability claim.

## 3. Proposed experiment — pending explicit approval

| Setting | Proposed limit |
|---|---|
| Dataset | MOVi-A, bounded prefixes only |
| Training split | First 64 clips; training examples only |
| Validation split | First 16 official validation clips; evaluation only |
| Test split | Never access |
| Video input | 8 sampled frames, 32×32 RGB, normalized to [0, 1] |
| Batch size | 4 (matches the verified smoke batch; reduce only if memory requires it) |
| Optimizer steps | Maximum 300 |
| Random seed | 17 for the first pilot |
| Compute | CPU-only hosted runner; no GPU requirement |
| Run limit | One run; stop if the configured job timeout or memory limit is reached |
| Checkpoints | Only if training is separately approved; temporary research artifact, never a release |
| Data handling | No raw dataset or private source media committed to Git |

The run must use the existing train-only motion-balanced sampler. Validation must remain sequential and must not use training weights or optimizer updates.

## 4. Required measurements

Record, at minimum:

1. Training and validation loss by step.
2. Normalized trajectory MAE on official validation examples.
3. Visibility precision, recall and F1 (with the chosen threshold recorded).
4. Direction-class accuracy and a per-class breakdown for classes represented in validation.
5. A counterfactual direction check: compare the same validation examples under the correct caption, a direction-flipped caption and a shuffled caption.
6. A simple non-learning baseline (for example, stationary/constant-position prediction) evaluated on the same validation examples.

Report sample counts and skipped examples beside every metric. Do not report a metric for a class with no valid validation examples.

## 5. Pass/fail gates

The pilot is **not** a success merely because training loss falls.

A result can advance only if all of these are true:

- The run completes within the declared compute limits without NaN/Inf values.
- Validation trajectory error improves over the simple baseline.
- Correct captions produce a measurable and repeatable advantage over direction-flipped captions on matched examples; report uncertainty and per-class results.
- Visibility metrics are reported and do not reveal a collapse hidden by trajectory averages.
- The report clearly separates observed results from hypotheses and limitations.

If the direction-control comparison is inconclusive, record the result as inconclusive/failed for directional control. Do not tune against validation repeatedly. Any follow-up experiment needs a new written plan and separate approval.

## 6. Safety and reproducibility rules

- This document does not start training, dispatch a workflow, create a checkpoint, or authorize a future run.
- Obtain explicit user approval for this exact experiment before any optimizer step or checkpoint creation.
- Never access the MOVi-A test split.
- Do not use validation captions to build or expand the tokenizer vocabulary.
- Record the source commit, dataset prefix bounds, configuration, seed, dependency versions and workflow run URL in the final report.
- Do not promote or distribute a pilot checkpoint as a finished model.
- If any data-integrity, split-isolation or resource-limit check fails, stop and report the failure.

## 7. Decision after the pilot

If the pilot passes every gate, present the measured results and propose the next experiment separately. If it fails or is inconclusive, diagnose the evidence before changing the architecture or increasing the dataset size. No automatic second seed, larger run, or production training is authorized by this proposal.
