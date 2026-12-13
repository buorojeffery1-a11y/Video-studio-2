# P4-C5 Training Input Distribution Audit

This manual-only workflow reads the same MOVi-A training split and calls the original
P4-C4/P4-C5 preprocessing code. It measures normalized depth, object-mask coverage,
appearance RGB, and the exact raw category label frequencies used by the frozen model.

It does not construct or load a neural network, run model inference, train, fine-tune,
or modify any checkpoint.

## Run

Open GitHub Actions → **P4-C5 Training Input Distribution Audit** → **Run workflow**.
The default inspects the original 256 training clips used for P4-C5.

Download the `p4c5-training-input-distribution` artifact to inspect the JSON report.

## Interpretation

The category labels in this dataset are numeric identifiers. Their human meanings must
not be guessed. This audit reports the original identifiers and frequencies, plus the
depth distribution produced by the exact training preprocessor. Those measurements can
guide a later prompt adapter without changing the frozen model.
