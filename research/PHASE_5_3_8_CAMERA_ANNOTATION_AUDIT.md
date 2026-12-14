# Phase 5.3.8 — MOVi-C/E camera annotation audit

## Purpose
Extend the Phase 5.3.7 schema inventory to include the nested camera annotation mapping, including focal length, sensor width, field of view, per-frame positions and quaternions.

## Authoritative conventions checked
The official Kubric MOVi README documents:
- Camera positions and quaternions are per-frame camera pose annotations.
- The camera extrinsic transform is camera-to-world: `p_world = T p_camera`.
- The default camera coordinate axes are +Y up, +Z backward from the scene into the camera, and +X left.
- Instance object positions are in world coordinates; 3D bounding-box corners are world-space.

Source: https://github.com/google-research/kubric/blob/main/challenges/movi/README.md

The MOVi-C source also describes object positions, quaternions, velocities, angular velocities and 3D bounding boxes:
https://github.com/google-research/kubric/blob/main/challenges/movi/movi_c.py

## Scope and safety
- Manual workflow_dispatch only; CPU-only dependencies.
- One clip from each validation split.
- No test split access.
- No model, optimizer, training, fine-tuning or checkpoint writes.
- Camera field names, shapes, dtypes, finite fractions and numeric ranges are inventoried.
- The audit requires the camera mapping and the five expected fields to exist.

## Limits
This confirms schema presence and documents conventions from Kubric. It is not a geometry-accuracy benchmark. Do not assume object quaternion ordering or physical units without explicit source confirmation. Projection/reconstruction comparisons still need numerical tests against validation annotations.
