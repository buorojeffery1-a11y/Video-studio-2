# PairFlow Research Experiment Report

**Project:** Video-studio-2  
**Research track:** BUORIN pilot — temporal motion estimation  
**Report date:** 2026-12-09  
**Status:** Experimental research; not a production video-generation model

## 1. Executive summary

PairFlow is an experimental, supervised backward optical-flow estimator. It receives a short sequence of RGB frames and predicts pixel motion between adjacent frames. It is one research component that could contribute to a larger video-understanding or video-generation system; it is **not** a text-to-video generator and does not generate new video frames.

The strongest current configuration is **PairFlow v8**: a three-frame temporal model trained and evaluated at 96×96 resolution. Two independent training seeds produced held-out test improvements of **40.12%** and **40.43%** over a zero-motion baseline on the same fixed MOVi-A test sample. The difference between those two runs is about **0.31 percentage points**, which is encouraging repeatability evidence on this sample.

The result is promising, but it is not proof of broad generalization or scientific novelty. Both runs use the same 32 held-out clips from the official TFDS validation split. More datasets, scenes, motion types, and independent evaluation are still required.

## 2. Task and evaluation

- **Task:** Estimate backward optical flow between adjacent video frames.
- **Dataset:** Kubric MOVi-A, exported as a fixed research sample.
- **Split:** 256 training clips, 32 validation clips, and 32 held-out test clips.
- **Clip format:** 24 frames per clip at 12 frames per second.
- **Test source:** The test clips are drawn from the official TFDS validation split and are separate from the training/validation clips used in this experiment.
- **Baseline:** Zero motion (predict no displacement at every pixel).
- **Primary metric:** Endpoint error (EPE), evaluated on valid flow pixels. Lower EPE is better.
- **Reported improvement:** Percentage reduction in EPE relative to the zero-motion baseline.

The test set contains 704 adjacent frame pairs for the three-frame v6–v8 evaluation setup. The same clips and pair count make the v6/v7/v8 comparisons more controlled, although v8 uses a different image resolution.

## 3. Model progression

### PairFlow v6 — three-frame temporal context

- **Resolution:** 64×64.
- **Input:** Previous, current, and following RGB frames.
- **Architecture:** Shared feature encoder, local feature-correlation information for adjacent frame pairs, temporal context exchange, and a shared flow decoder.
- **Training:** 12,000 CPU steps; batch size 4; learning rate 1e-4; seed 20261212 for the first run.
- **Loss:** Supervised flow endpoint error with a small smoothness term.
- **Evaluation:** Predicts the current-to-following backward-flow field from each triplet.

Results:
| Seed | Validation improvement | Held-out test improvement |
|---|---:|---:|
| 20261212 | 40.67% | 36.98% |
| 20261213 | 38.05% | 36.43% |

The two held-out test results are close, giving a useful repeatable baseline.

### PairFlow v7 — wider local search

- **Resolution:** 64×64.
- **Change from v6:** Increased local feature-correlation search radius from 3 to 5.
- **Training:** 12,000 CPU steps; seed 20261212.
- **Purpose:** Test whether a wider local search captures larger displacements more effectively.

Results:
| Seed | Validation improvement | Held-out test improvement |
|---|---:|---:|
| 20261212 | 38.23% | 36.82% |

The wider search did not improve the held-out result over the v6 runs. Keep v7 as a useful controlled comparison, not as the preferred model.

### PairFlow v8 — higher spatial resolution

- **Resolution:** 96×96.
- **Architecture:** Returns to the v6 radius-3 temporal architecture; the main experiment change is higher input resolution.
- **Training:** 12,000 CPU steps per run; batch size 4; learning rate 1e-4.
- **Seeds:** 20261212 and 20261213.
- **Dataset split:** Same 256/32/32 clip split.

Results:
| Seed | Validation EPE improvement | Held-out test EPE improvement | Test pairs |
|---|---:|---:|---:|
| 20261212 | 42.22% | 40.12% | 704 |
| 20261213 | 41.45% | 40.43% | 704 |
| **Mean** | **41.84%** | **40.27%** | **704 per run** |

The two v8 test improvements differ by approximately 0.31 percentage points. On this fixed sample, v8 is the strongest tested configuration so far.

## 4. Comparison

| Version | Main change | Resolution | Test improvement vs zero motion |
|---|---|---:|---:|
| v6, seed 20261212 | Three-frame temporal context | 64×64 | 36.98% |
| v6, seed 20261213 | Repeatability run | 64×64 | 36.43% |
| v7, seed 20261212 | Correlation radius 3 → 5 | 64×64 | 36.82% |
| v8, seed 20261212 | Higher resolution | 96×96 | 40.12% |
| v8, seed 20261213 | Repeatability run | 96×96 | 40.43% |

**Interpretation:** The v8 runs outperform the v6/v7 results on the current held-out sample. The evidence supports keeping v8 as the current experimental baseline. It does not yet establish that higher resolution will improve performance on other datasets or real-world footage.

## 5. Reproducibility and artifacts

Preserve the source code, workflow files, logs, metrics, and model checkpoints for each run.

| Experiment | GitHub Actions run | Artifact ID |
|---|---|---|
| v6, 12k steps, seed 20261212 | 48173700818 | 16224063129 |
| v6 repeat, seed 20261213 | 48242479001 | 16255719149 |
| v7, 12k steps, seed 20261212 | 48260322742 | 16264670920 |
| v8, 12k steps, seed 20261212 | 48271320573 | 16270796343 |
| v8 repeat, 12k steps, seed 20261213 | 48283669085 | 16275135712 |

Artifacts are temporary GitHub Actions artifacts and have expiry dates. Download and archive the checkpoints and reports in a durable location before expiry. Do not assume an artifact remains available indefinitely.

## 6. Limitations

1. The test sample contains only 32 clips from one dataset family. It does not establish generalization to diverse real-world videos.
2. The repeated seeds use the same held-out clips. They test training-seed stability, not independent dataset replication.
3. v8 changes resolution relative to v6/v7. Resolution is the intended experimental variable, but this also changes the number of pixels and details available to the model.
4. Improvement over zero motion is a useful first baseline, not a comparison against established optical-flow systems.
5. The current model estimates motion fields. It does not synthesize realistic frames, follow text prompts, preserve generated character identity, or produce complete videos.
6. MOVi-A dataset and asset licenses must be reviewed before redistribution or commercial use of data, checkpoints, or derived assets.
7. No claim of novelty, state-of-the-art performance, or a Guinness World Records achievement is made by this report.

## 7. Recommended next research steps

1. **Freeze v8 as the reference baseline.** Preserve both checkpoints, exact source revisions, run logs, and evaluation outputs.
2. **Design one isolated v9 hypothesis before coding.** A promising direction is object-aware motion learning using the dataset's object/segmentation information, if the exported masks are verified to be available to the training pipeline. Do not assume they are already being used by the model.
3. **Keep the evaluation protocol fixed.** Use the same split and metrics for the first controlled v9 comparison; then add new held-out data for broader validation.
4. **Run more than one seed.** Report every run, including failures and regressions, rather than selecting only the best result.
5. **Compare with stronger published optical-flow baselines** when feasible, and document differences in data, resolution, and evaluation protocol.
6. **Do not integrate PairFlow as a complete video-generation model.** Treat it as a research component until it has been tested on broader data and connected to other necessary capabilities.

## 8. Current conclusion

PairFlow v8 is the strongest experimental motion-estimation baseline in this project so far. Two seeds achieved 40.12% and 40.43% lower held-out EPE than zero motion on the same 32-clip MOVi-A test sample. This is encouraging evidence of repeatable progress on the defined task. The next stage should test a carefully isolated object-aware motion hypothesis while preserving v8 as the benchmark.

---
*Prepared from the recorded experiment configurations and run metrics in the project history. This report should be updated if the underlying logs or artifacts reveal any discrepancy.*


## PairFlow v10 — temporal motion-change supervision (experiment pending)

- **Hypothesis:** explicitly supervising the change between the two adjacent predicted flow fields may improve temporal motion consistency across a three-frame sequence.
- **Single main change from v9:** add a temporal-change loss: the predicted flow difference (second adjacent pair minus first) is matched to the corresponding ground-truth flow difference, only where both flow masks are valid. Weight: 0.1.
- **Held fixed:** v9 segmentation-aware architecture and smoothness term, 96×96 resolution, 256/32/32 MOVi-A clips, 12,000 CPU steps, batch size 4, learning rate 1e-4, max normalized flow 0.45, same evaluation protocol.
- **Important limitation:** comparing flow changes at corresponding image-grid coordinates is a simplified temporal regularizer; it is not a physically exact trajectory constraint and may penalize legitimate acceleration. This is an experiment, not an assumed improvement.
- **Decision rule:** compare against v8 and v9 on the same held-out clips; repeat with a second seed. Keep v8 as the reference unless v10 demonstrates stable improvement.
- **Status:** implementation created; training results pending.
