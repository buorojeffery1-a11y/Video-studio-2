# P5-B4E — MOVi track supervision adapter

Status: pure adapter and CPU tests committed. No TFDS loading or model training performed.

## Input contract

Consumes the in-memory clip rows produced by the P5-B4A2 audit. Each clip has `split`, `clip_index`, and `objects`. Each object track uses `object_id`, `caption`, and `centroid_path_normalized`; the centroid path is one normalized `[x,y]` coordinate or `null` per source frame.

## Output contract

One example is produced per captioned object track:
- caption and tokenizer-supplied token IDs;
- resampled normalized `[T,2]` trajectory targets;
- `[T]` visibility mask;
- split, clip index and within-clip object ID for traceability.

The collator right-pads token IDs with zero and returns PyTorch tensors:
- `token_ids: [B,L]`
- `trajectory_target: [B,T,2]`
- `visibility_target: [B,T,1]`

Missing source observations remain masked and use zero coordinates only as a placeholder. The future trajectory loss must use the visibility mask.

## Resampling rule

The adapter linearly resamples across the source clip timeline. Exact source-frame samples require only that source frame to be visible; interpolated samples require both endpoints. It does not invent coordinates across gaps.

## Boundaries

- No TensorFlow Datasets dependency or dataset download is invoked.
- No train/validation split is opened or mixed by this adapter.
- No tokenizer vocabulary is assumed; the caller supplies token IDs.
- No optimizer, training loop, checkpoint write, checkpoint promotion or TFDS test split access.
- This is data-shape integration, not evidence of successful motion learning.
