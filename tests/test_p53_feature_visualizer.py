import json

import numpy as np
import pytest
from PIL import Image

from research.p53_feature_visualizer import visualize_archive


def _write_sample(path, frames=3, height=8, width=10):
    video = np.zeros((frames, height, width, 3), dtype=np.uint8)
    video[..., 1] = 120
    depth = np.full((frames, height, width, 1), 32768, dtype=np.uint16)
    normal = np.zeros((frames, height, width, 3), dtype=np.uint16)
    normal[..., 2] = 65535
    coords = np.full((frames, height, width, 3), 32768, dtype=np.uint16)
    forward = np.zeros((frames, height, width, 2), dtype=np.uint16)
    backward = np.zeros((frames, height, width, 2), dtype=np.uint16)
    forward[..., 1] = 65535
    backward[..., 1] = 0
    np.savez_compressed(
        path, video=video, depth=depth, normal=normal,
        object_coordinates=coords, forward_flow=forward,
        backward_flow=backward,
    )


def test_visualizer_writes_contact_sheets_and_report(tmp_path):
    source = tmp_path / "sample.npz"
    output = tmp_path / "visuals"
    _write_sample(source)
    report = visualize_archive(source, output, [1.0, 10.0], [-2.0, 2.0], [-2.0, 2.0], 2)
    assert report["status"] == "VISUALIZATION_CREATED"
    assert report["frames_rendered"] == [0, 2]
    assert report["training_performed"] is False
    assert (output / "frame_0000.png").is_file()
    assert (output / "frame_0002.png").is_file()
    assert Image.open(output / "frame_0000.png").size == (30, 64)
    saved = json.loads((output / "visualization_report.json").read_text())
    assert saved["outputs"] == report["outputs"]


def test_visualizer_rejects_misaligned_feature_shapes(tmp_path):
    source = tmp_path / "bad.npz"
    _write_sample(source)
    with np.load(source) as data:
        values = {key: data[key] for key in data.files}
    values["depth"] = values["depth"][:-1]
    np.savez_compressed(source, **values)
    with pytest.raises(ValueError, match="must align with video"):
        visualize_archive(source, tmp_path / "out", [1.0, 10.0], [-2.0, 2.0], [-2.0, 2.0])


def test_visualizer_rejects_non_uint16_feature_data(tmp_path):
    source = tmp_path / "bad_dtype.npz"
    _write_sample(source)
    with np.load(source) as data:
        values = {key: data[key] for key in data.files}
    values["normal"] = values["normal"].astype(np.float32)
    np.savez_compressed(source, **values)
    with pytest.raises(TypeError, match="normal and object_coordinates"):
        visualize_archive(source, tmp_path / "out", [1.0, 10.0], [-2.0, 2.0], [-2.0, 2.0])


def test_visualizer_requires_all_feature_arrays(tmp_path):
    source = tmp_path / "missing.npz"
    np.savez(source, video=np.zeros((1, 2, 2, 3), dtype=np.uint8))
    with pytest.raises(ValueError, match="missing required arrays"):
        visualize_archive(source, tmp_path / "out", [1.0, 2.0], [0.0, 1.0], [0.0, 1.0])
