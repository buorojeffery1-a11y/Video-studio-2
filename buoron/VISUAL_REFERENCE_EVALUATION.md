# BUORIN visual reference evaluation (research foundation)

`buoron_core.reference_eval.compare_images(reference, candidate)` computes three low-cost CPU metrics: normalized RGB pixel error, 64-bit difference-hash distance, and RGB color-histogram intersection. It is intended as a baseline evaluation utility for comparing a reference image with generated scene frames.

**Important limitation:** these metrics do not recognize faces, verify identity, or establish that two frames show the same character. Pose, crop, expression, lighting, background, and clothing can change the scores. Use them as diagnostic signals alongside human review, not as a pass/fail identity guarantee.

The module uses Pillow, already listed in `buoron/requirements.txt`. It does not call an external API, download a model, use a GPU, or train on user media.
