# P5-B4B — Text-to-Motion Architecture Prototype

## Status
Architecture implementation only. No training loop was added or run. No optimizer, dataset loader, checkpoint writer, promotion, or TFDS test-split access is included. Existing P5-B3E checkpoints remain untouched.

## Components
- Token embedding and bidirectional GRU retain contextual features per token.
- Learned per-frame queries cross-attend to non-padding token features.
- A trajectory head predicts normalized image-plane x/y coordinates and visibility.
- The decoder uses the model-predicted trajectory and text features to emit each RGB frame.
- Ground-truth trajectories are not accepted by the generator forward method.
- A masked smooth-L1 helper is provided for a later separately approved training implementation.

## Interface
Input: LongTensor [B,L] token IDs. Outputs: video [B,T,3,H,W], trajectory [B,T,2], visibility [B,T,1], and temporal text features [B,T,D]. Coordinates are normalized to [0,1], with x increasing right and y increasing down.

## Validation
Unit tests cover output shapes/ranges, padding and dtype rejection, gradient flow through text attention and trajectory prediction, and masked trajectory loss. These are architecture checks only; they do not establish learned motion control or video quality.

## Safeguards
No training or optimizer creation; no dataset loading or TFDS split access; no checkpoint creation, modification, or promotion. Existing generator modules remain unchanged. Separate user approval is required before any P5-B4 training pilot.