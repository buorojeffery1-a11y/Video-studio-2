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


def test_preserves_unlisted_ragged_and_nested_instance_fields():
    sample = fixture(3)
    boxes = np.empty((3,), dtype=object)
    frames = np.empty((3,), dtype=object)
    extra = np.empty((3,), dtype=object)
    boxes[0] = np.array([[0, 1, 2, 3]], dtype=np.float32)
    boxes[1] = np.array([[1, 2, 3, 4], [2, 3, 4, 5]], dtype=np.float32)
    boxes[2] = np.empty((0, 4), dtype=np.float32)
    frames[0] = np.array([0], dtype=np.int32)
    frames[1] = np.array([0, 1], dtype=np.int32)
    frames[2] = np.array([], dtype=np.int32)
    extra[0] = {"track": [1, 2], "label": b"alpha"}
    extra[1] = {"track": [3], "label": b"beta"}
    extra[2] = {"track": [], "label": b"gamma"}
    sample["instances"]["bboxes"] = boxes
    sample["instances"]["bbox_frames"] = frames
    sample["instances"]["custom_nested"] = extra

    arrays, summary = mod.adapt_sample(sample)
    rows = summary["object_table"]
    assert rows[0]["bboxes"] == [[0.0, 1.0, 2.0, 3.0]]
    assert rows[1]["bboxes"] == [[1.0, 2.0, 3.0, 4.0], [2.0, 3.0, 4.0, 5.0]]
    assert rows[2]["bboxes"] == []
    assert rows[0]["bbox_frames"] == [0]
    assert rows[1]["custom_nested"] == {"track": [3], "label": "beta"}
    assert "bboxes" in summary["instance_field_schema"]
    assert summary["instance_field_schema"]["bboxes"]["storage"] == "json_object_table"
    assert "instances__positions" in arrays
    assert "instances__bboxes" not in arrays

def test_rejects_non_finite_values_inside_ragged_instance_metadata():
    sample = fixture(2)
    ragged = np.empty((2,), dtype=object)
    ragged[0] = np.array([0.0, np.nan], dtype=np.float32)
    ragged[1] = np.array([1.0], dtype=np.float32)
    sample["instances"]["ragged_values"] = ragged
    try:
        mod.adapt_sample(sample)
    except ValueError as exc:
        assert "non-finite" in str(exc)
    else:
        raise AssertionError("Expected nested non-finite values to fail")



def test_finite_check_handles_deeply_nested_metadata_without_recursion_error():
    nested = 1.25
    for _ in range(2500):
        nested = [nested]
    mod.assert_finite(nested, "deep")


def test_finite_check_handles_cyclic_metadata_and_still_checks_values():
    cyclic = []
    cyclic.append(cyclic)
    cyclic.append({"safe": 1.0})
    mod.assert_finite(cyclic, "cycle")
    cyclic.append(float("nan"))
    try:
        mod.assert_finite(cyclic, "cycle")
    except ValueError as exc:
        assert "non-finite" in str(exc)
    else:
        raise AssertionError("Expected non-finite cyclic metadata to fail")
