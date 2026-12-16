# P5-B3F — Frozen Counterfactual Direction-Control Audit

## Purpose
Test whether frozen P5-B3E models generate different and more target-aligned clips when grounded MOVi-A direction captions are changed to counterfactual opposite directions.

## Method
- Load the three frozen P5-B3E checkpoints for each of seeds 17 and 29.
- Reconstruct the exact vocabulary from the same 256 MOVi-A training captions.
- Use the same 64 official validation clips and grounded captions.
- For each caption containing a directional label, create a counterfactual caption by reversing its direction words (left/right, up/down, and diagonal opposites).
- Compare each checkpoint's generated output under the correct and direction-flipped captions against the unchanged validation target.
- Report paired MAE differences, a deterministic bootstrap interval, temporal-difference MAE, and generated-output difference.
- Produce contact sheets for human review.

## Safeguards
- Read-only evaluation; no training, optimizer, checkpoint writes, or promotion.
- Only MOVi-A train captions for vocabulary reconstruction and official validation clips for evaluation.
- Never access the TFDS test split.
- Checkpoints remain research-only.

## Interpretation gate
A consistent positive counterfactual-minus-correct MAE difference for the matched-caption model, stronger than the shuffled and ablated controls across both seeds, would be encouraging evidence of direction-specific prompt alignment. It is not proof of semantic understanding; the images still require human inspection and the dataset is synthetic.
