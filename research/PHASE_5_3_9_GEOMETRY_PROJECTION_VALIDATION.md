# Phase 5.3.9 — MOVi-C/E 3D geometry projection validation

## Goal
Project each visible object's world-space 3D bounding-box corners into the camera and compare the resulting normalized 2D bounds with the dataset's annotated 2D bounding boxes. Also compare projected object positions with normalized image_positions.

## Conventions
The Kubric MOVi README documents:
- Camera pose quaternions can be converted with pyquaternion Quaternion(camera_quaternions), whose input order is scalar-first (w,x,y,z).
- Camera pose is camera-to-world: p_world = R p_camera + t.
- Camera axes: +Y up, +Z backward from the scene into the camera, +X left.
- Object 3D bounding-box corners are world-space.
- 2D bboxes are normalized [ymin, xmin, ymax, xmax] and indexed by bbox_frames.
- image_positions are normalized image-space object centers.
Source: https://github.com/google-research/kubric/blob/main/challenges/movi/README.md

Projection uses the documented focal_length and sensor_width; sensor height is derived from image aspect ratio. World points are transformed by the inverse camera pose. Projected bounds are clipped to the normalized image rectangle before comparison.

## Scope
- Manual workflow_dispatch only, CPU-only.
- One clip from each validation split.
- No test split access.
- No model loading, optimizer, training, fine-tuning, or checkpoint writes.
- Reports normalized image-coordinate absolute errors, comparison counts, and behind-camera exclusions.

## Interpretation
This is a coordinate/projection consistency diagnostic against synthetic ground-truth annotations. It is not a learned-model score, not proof of general 3D reconstruction accuracy, and not validation on real-world footage. If errors are large, inspect convention assumptions and annotations before changing model code.
