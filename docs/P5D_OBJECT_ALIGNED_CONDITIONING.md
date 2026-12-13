

## Larger inference-only validation (32 validation clips)

The follow-up evaluator uses the same frozen P4-C5 checkpoint and the same
training-only vocabulary construction (first 256 MOVi-A training clips), but
evaluates the first 32 clips of the disjoint MOVi-A validation split. Each clip
has 24 frames. No training, fine-tuning, optimizer step, or checkpoint write is
performed.

Three conditions are reported:
- **Correct:** each object receives its own metadata.
- **Swapped:** metadata is rotated among selected object IDs while masks,
  geometry/depth, and RGB targets remain fixed.
- **Zero appearance (OOD diagnostic):** all 13 appearance channels are zeroed.
  This is out-of-distribution for P4-C5 and must not be interpreted as a fair
  standalone baseline.

The report includes aggregate and per-clip MAE, PSNR, and SSIM; counts of clips
where correct attributes win/tie/lose on MAE; checkpoint SHA-256; and assertions
that geometry and targets remain identical across conditions. A better correct
condition supports sensitivity to structured object-aligned attributes on
synthetic MOVi-A only. It does not demonstrate free-form language understanding,
real-world video understanding, or general text-to-video generation.
