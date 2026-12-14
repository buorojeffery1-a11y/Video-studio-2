import numpy as np
from research.p53_geometry_annotation_audit import summarize_value

def test_nested_pose_arrays_keep_shapes():
    value = {"positions": np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float32),
             "quaternions": np.array([0, 0, 0, 1], dtype=np.float32)}
    result = summarize_value(value)
    assert result["fields"]["positions"]["shape"] == [2, 3]
    assert result["fields"]["quaternions"]["values_preview"] == [0.0, 0.0, 0.0, 1.0]

def test_large_arrays_are_summarized():
    result = summarize_value(np.arange(100, dtype=np.float32))
    assert result["shape"] == [100]
    assert result["min"] == 0.0 and result["max"] == 99.0
    assert "values_preview" not in result

def test_nonfinite_values_are_counted():
    result = summarize_value(np.array([1.0, np.nan, np.inf], dtype=np.float32))
    assert result["finite_fraction"] == 1 / 3
    assert result["min"] == 1.0 and result["max"] == 1.0

def test_recursion_depth_is_bounded():
    result = summarize_value({"nested": {"deeper": np.ones(1)}}, max_depth=1)
    assert result["fields"]["nested"]["kind"] == "depth_limit"

def test_camera_schema_summary_includes_pose_shapes():
    camera = {"positions": np.zeros((24, 3), np.float32),
              "quaternions": np.zeros((24, 4), np.float32),
              "focal_length": np.float32(35),
              "sensor_width": np.float32(32),
              "field_of_view": np.float32(0.85)}
    result = summarize_value(camera)
    assert result["fields"]["positions"]["shape"] == [24, 3]
    assert result["fields"]["quaternions"]["shape"] == [24, 4]
