import importlib.util
from pathlib import Path
import numpy as np

SCRIPT = Path(__file__).resolve().parents[1] / "research" / "p52_variable_object_adapter.py"
spec = importlib.util.spec_from_file_location("variable_object_adapter", SCRIPT)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

def fixture(n=13):
    t, h, w = 2, 4, 5
    seg = np.zeros((t, h, w, 1), dtype=np.uint8)
    for i in range(1, n + 1):
        seg[:, (i - 1) % h, (i - 1) % w, 0] = i
    return {
        "video": np.zeros((t, h, w, 3), np.uint8),
        "segmentations": seg,
        "depth": np.zeros((t, h, w, 1), np.uint16),
        "normal": np.zeros((t, h, w, 3), np.uint16),
        "object_coordinates": np.zeros((t, h, w, 3), np.uint16),
        "forward_flow": np.zeros((t, h, w, 2), np.uint16),
        "backward_flow": np.zeros((t, h, w, 2), np.uint16),
        "instances": {
            "asset_id": np.array([f"asset-{i}".encode() for i in range(n)]),
            "category": np.arange(n, dtype=np.int64),
            "positions": np.zeros((n, t, 3), np.float32),
            "scale": np.ones((n,), np.float32),
        },
        "metadata": {"num_frames": np.int32(t), "num_instances": np.int32(n)}
    }

def test_preserves_more_than_ten_objects_and_all_ids():
    arrays, summary = mod.adapt_sample(fixture(13))
    assert summary["object_count"] == 13
    assert summary["segmentation_ids"] == list(range(14))
    assert len(summary["object_table"]) == 13
    assert arrays["instances__positions"].shape == (13, 2, 3)
    assert summary["unrepresented_object_rows"] == []

def test_preserves_objects_even_when_not_visible():
    sample = fixture(12)
    sample["segmentations"][:] = 0
    arrays, summary = mod.adapt_sample(sample)
    assert summary["object_count"] == 12
    assert len(summary["object_table"]) == 12
    assert len(summary["unrepresented_object_rows"]) == 12

def test_rejects_segmentation_id_without_metadata():
    sample = fixture(3)
    sample["segmentations"][0, 0, 0, 0] = 4
    try:
        mod.adapt_sample(sample)
    except ValueError as exc:
        assert "outside" in str(exc)
    else:
        raise AssertionError("Expected out-of-range segmentation ID to fail")

def test_rejects_non_finite_numeric_metadata():
    sample = fixture(3)
    sample["instances"]["positions"][0, 0, 0] = np.nan
    try:
        mod.adapt_sample(sample)
    except ValueError as exc:
        assert "non-finite" in str(exc)
    else:
        raise AssertionError("Expected non-finite values to fail")
