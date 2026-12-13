import numpy as np
import pytest

from research.p53_geometry_validation import validate_archive


def _archive(path, *, bad_shape=False, empty=False):
    t, h, w = 3, 8, 9
    seg = np.zeros((t, h, w, 1), dtype=np.uint8)
    if not empty:
        seg[:, 2:6, 2:7, 0] = 1
    depth = np.full((t, h, w, 1), 30000, dtype=np.uint16)
    normal = np.zeros((t, h, w, 3), dtype=np.uint16)
    normal[..., 2] = 65535
    coords = np.zeros((t, h, w, 3), dtype=np.uint16)
    coords[..., 0] = np.arange(w, dtype=np.uint16)[None, None, :] * 65535 // max(1, w - 1)
    # For a symmetric [-2, 2] metadata range, uint16 midpoint decodes to ~0.
    flow = np.full((t, h, w, 2), 32768, dtype=np.uint16)
    arrays = dict(video=np.zeros((t, h, w, 3), dtype=np.uint8), depth=depth,
                  normal=normal, object_coordinates=coords, forward_flow=flow,
                  backward_flow=flow, segmentations=seg)
    if bad_shape:
        arrays["normal"] = normal[:-1]
    np.savez_compressed(path, **arrays)


def test_valid_archive_reports_internal_checks(tmp_path):
    path = tmp_path / "sample.npz"
    _archive(path)
    report = validate_archive(path, [1.0, 10.0], [-2.0, 2.0], [-2.0, 2.0])
    assert report["status"] == "PASS_INTERNAL_CONSISTENCY"
    assert report["dataset_checks"]["foreground_object_id_count"] == 1
    assert report["dataset_checks"]["forward_backward_flow_consistency"]["median_cycle_error_px"] < 0.001
    assert report["training_performed"] is False


def test_missing_segmentation_is_rejected(tmp_path):
    path = tmp_path / "sample.npz"
    _archive(path)
    with np.load(path) as z:
        arrays = {k: z[k] for k in z.files if k != "segmentations"}
    np.savez(path, **arrays)
    with pytest.raises(ValueError, match="segmentations"):
        validate_archive(path, [1, 2], [-1, 1], [-1, 1])


def test_misaligned_feature_is_rejected(tmp_path):
    path = tmp_path / "sample.npz"
    _archive(path, bad_shape=True)
    with pytest.raises(ValueError, match="normal"):
        validate_archive(path, [1, 2], [-1, 1], [-1, 1])


def test_empty_foreground_is_reported(tmp_path):
    path = tmp_path / "sample.npz"
    _archive(path, empty=True)
    report = validate_archive(path, [1, 2], [-1, 1], [-1, 1])
    assert report["status"] == "FAIL_EMPTY_FOREGROUND"
