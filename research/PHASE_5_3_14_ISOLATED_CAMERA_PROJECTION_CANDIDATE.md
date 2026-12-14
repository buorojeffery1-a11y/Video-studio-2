# Phase 5.3.14 — Isolated Camera Projection Candidate

## Evidence entering this phase

Phase 5.3.13 evaluated 32 validation clips from each of MOVi-C and MOVi-E. The same convention won on all 64 clips:

- Quaternion order: `wxyz`
- Rotation matrix: not transposed
- Camera forward axis: `-Z`
- Screen X sign: `+1`
- Screen Y sign: `-1`

Aggregated normalized native-box coordinate errors:

| Dataset | Candidate MAE | Candidate P95 | Previous screen-X sign MAE |
|---|---:|---:|---:|
| MOVi-C | 0.05913 | 0.23768 | 0.27672 |
| MOVi-E | 0.04117 | 0.16037 | 0.28496 |

The candidate changes the horizontal screen-axis sign relative to the previous shared projection function. It does not change quaternion order, rotation handling, camera forward direction, or vertical sign.

## Scope

This phase adds an isolated experimental projection helper and compares it with the legacy function on multiple validation clips. The shared projection implementation remains unchanged.

The workflow is CPU-only, validation-split-only, and performs no training, model loading/creation, optimizer creation, checkpoint writing, or test-split access.

A passing result is evidence for the candidate on these synthetic Kubric datasets only. It is not proof of real-world camera geometry accuracy and does not authorize replacing shared projection code. High-tail errors and outliers must still be investigated.
