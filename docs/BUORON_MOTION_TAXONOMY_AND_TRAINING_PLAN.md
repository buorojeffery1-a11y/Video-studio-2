# BUORON Motion Taxonomy and Training Plan

Status: research and implementation plan. This document does not mean the model has learned these motions yet.

## 1. Goal

Develop BUORON as an original image-to-video system. The first milestone is a short, low-resolution clip generated from one input image. Improve motion quality, temporal consistency, and scene understanding in stages before increasing resolution or duration.

The current BUORON TinyMotion baseline predicts an image-space flow field and visibility mask and warps the input image. It is a useful pipeline baseline, but it cannot invent unseen content or reliably generate complex object motion. A broader generative architecture and suitable training data are required.

## 2. Motion taxonomy

### A. Human motion
- Whole-body locomotion: stand, sit, walk, run, jump, crawl, climb, kneel, fall, recover.
- Body actions: reach, lift, push, pull, carry, throw, catch, kick, dance, wave, clap.
- Articulation: torso bend and twist; shoulder, elbow, wrist, hip, knee, and ankle movement.
- Face and head: blink, gaze shift, head turn, nod, speaking-like mouth motion, smile and other expressions.
- Interaction: handshake, hug, pass an object, group movement, coordinated actions.

### B. Animals
- Walking, running, hopping, crawling, slithering, swimming, flying, landing, taking off.
- Wing, tail, ear, head, and body articulation.
- Animal-to-object and animal-to-environment interactions.

### C. Rigid objects and machines
- Translation, rotation, rolling, sliding, bouncing, swinging, spinning, opening, closing.
- Vehicles: driving, turning, braking, accelerating, passing, wheel rotation.
- Mechanisms: gears, hinges, levers, doors, fans, robotic arms and other repeated mechanical cycles.

### D. Deformable materials and objects
- Cloth, hair, flags, curtains, paper, soft objects, plants and flexible structures.
- Stretching, bending, folding, fluttering, swaying, twisting and settling.

### E. Fluids, particles and natural phenomena
- Water flow, ripples, waves, splashes, pouring, dripping and waterfalls.
- Smoke, steam, fog, dust, sand, sparks, embers and fire.
- Rain, snow, leaves, grass, clouds and other environmental movement.

### F. Camera and viewpoint motion
- Pan, tilt, zoom, dolly in/out, truck, orbit, tracking, crane, aerial movement.
- Handheld shake, stabilization, roll, rotation, viewpoint change and parallax.
- Separate camera motion from independent object motion whenever possible.

### G. Interactions and events
- Contact, collision, bouncing, breaking, scattering, picking up, putting down, pouring and spilling.
- Occlusion: an object passes behind or in front of another object.
- Multi-object motion, cause-and-effect sequences and coordinated scene changes.

### H. Scene and appearance changes
- Lighting changes, moving shadows, reflections, weather changes and background motion.
- Day-to-night and other large appearance changes should be treated as advanced tasks, not confused with simple motion.

## 3. Motion primitives

Labels should describe the underlying movement as well as the action name:
- Translation: direction, distance and speed.
- Rotation: axis, direction, angle and angular speed.
- Scale or depth change: approach, retreat and apparent size change.
- Articulation: joint or part movement.
- Deformation: non-rigid shape change.
- Periodic motion: cycle, phase and frequency.
- Impulsive motion: start, impact, bounce and settling.
- Acceleration profile: start, speed up, slow down and stop.
- Stochastic motion: irregular but physically plausible variation.
- Camera motion: camera path separated from object trajectories.

## 4. Training labels and representations

Use only labels that can be produced reliably for a given dataset. Do not fabricate ground-truth labels.

| Signal | Purpose |
| --- | --- |
| Frame timestamps and clip identity | Preserve temporal order and group splits |
| Action and motion tags | Describe what moves and how |
| Sparse point trajectories | Track selected points through time |
| Point visibility / occlusion | Mark when tracked points disappear or reappear |
| Optical flow | Represent per-pixel apparent movement |
| Object masks | Identify which pixels belong to each moving object |
| Human/animal keypoints | Represent articulated pose where available |
| Depth maps | Help distinguish near/far movement and parallax |
| Camera-motion estimates | Separate camera movement from scene-object movement |
| Optional text descriptions | Connect natural-language prompts to motion and scene content |

A future training sample may contain an input frame, target frames, timestamps, and whichever valid auxiliary labels are available. Missing labels must be marked as missing, not treated as zero-valued ground truth.

## 5. Dataset collection and rights

1. Begin with a small, controlled set of videos that the project owner created or has explicit permission to use.
2. Add synthetic or procedurally generated scenes for controlled motion experiments. Clearly label synthetic data and its generation settings.
3. Consider public research datasets only after checking the original dataset page and exact licence, permitted use, attribution, redistribution terms, consent/privacy conditions, and any restrictions on commercial use or model training.
4. Keep a source register containing dataset name, original source URL, version, licence text or reference, access date, allowed uses, attribution requirements, and approval status.
5. Do not assume a dataset is usable merely because it is publicly downloadable or appears in a dataset catalogue.
6. Do not commit private source videos, personal filenames, faces, or other sensitive source material to the public repository. Keep training media in local or appropriately access-controlled storage.

No external dataset is pre-approved by this document.

## 6. Dataset structure and split rules

The existing preparation script extracts ordered frames into per-video folders and writes a manifest. Extend the manifest over time with:
- stable clip ID and source ID;
- source rights/approval record ID;
- frame rate, frame dimensions, frame count and timestamps;
- scene/action/motion tags;
- available annotation paths and annotation types;
- synthetic/real indicator and generation metadata where applicable;
- train/validation/test split.

Split by source video or source identity, not by individual frames. Adjacent frames from one clip must not leak across training and evaluation sets. Keep a held-out test set that is not used to tune training.

## 7. Progressive training stages

### Stage 0 — Pipeline and data validation
- Verify video decoding, frame ordering, timestamps, dimensions and manifests.
- Reject corrupt clips, duplicate frames, unsupported formats and unapproved sources.
- Confirm train/validation/test splits are source-disjoint.
- Run a tiny overfit test on a very small approved sample to verify that the loss can decrease.

### Stage 1 — Basic controlled motion
- Train and evaluate simple translation, rotation, scale, camera pan/zoom and short smooth trajectories.
- Use synthetic controlled scenes and approved clips.
- Measure whether the model follows the intended direction and timing.

### Stage 2 — Objects and camera movement
- Add rigid objects, camera paths, parallax, depth changes and occlusion.
- Evaluate camera motion separately from object motion.

### Stage 3 — People and animals
- Add pose/keypoint and identity/appearance consistency where suitable labels and rights exist.
- Start with simple actions before complex interactions.

### Stage 4 — Natural and deformable motion
- Add water, cloth, plants, smoke, particles and weather as separate focused subsets.
- Do not mix all phenomena into one undifferentiated label.

### Stage 5 — Multi-object scenes and interactions
- Add contact, collisions, object hand-offs, group actions and cause-and-effect sequences.
- Evaluate object permanence, occlusion and temporal coherence.

### Stage 6 — Generalization and mobile deployment
- Test on unseen scenes, subjects, objects and camera paths.
- Only after quality is measured, optimize the model for the target Android device using quantization, memory-aware execution and supported accelerators.

## 8. Evaluation

Use a combination of automatic measurements and human review:
- Flow or trajectory endpoint error where reliable ground truth exists.
- Motion-direction and motion-magnitude agreement with labels.
- Frame reconstruction/perceptual similarity where a target frame exists.
- Temporal consistency and flicker measurements.
- Appearance/identity consistency for subjects across frames.
- Occlusion handling and object permanence.
- Human ratings for naturalness, prompt/motion adherence, unwanted distortion and scene coherence.
- Runtime, peak memory, output size, heat and battery use on the actual target phone.

A metric should only be reported when its inputs and evaluation split are documented. A successful export or unit test is not evidence of good video-generation quality.

## 9. Current training readiness

- Model baseline: BUORON TinyMotion v0.1 exists; it is a limited image-warping model.
- ONNX export and numerical parity: verified in GitHub Actions.
- Android CPU test APK: build completed successfully in GitHub Actions. Device installation and inference still need to be verified on the actual phone.
- Video frame preparation script: committed; real-world data preparation has not yet been demonstrated on an approved dataset.
- Motion training dataset: not yet supplied or approved.
- Broad generative video training: not ready to start.

## 10. Immediate next actions

1. Complete a small approved starter dataset with several short clips covering a few basic motions, not every category at once.
2. Run the existing local video preparation script and inspect its manifest and extracted frames.
3. Check the trainer against the actual prepared-data format; add validation, checkpointing, reproducible seeds and validation metrics before a longer run.
4. Train a small baseline and evaluate on held-out clips.
5. Expand categories gradually, preserving a record of which motions are actually represented in the training data.

Do not launch a long or costly training run until the data, rights, trainer input format and resource limits are checked. GitHub Actions currently verifies code and packaging; it is not a substitute for a suitable video dataset or a dedicated training machine.
