from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "buoron" / "src"))

from buoron_core.text_scene import parse_prompt
from buoron_core.p4c5_conditioning import scene_to_p4c5_clip


def test_scene_maps_to_exact_p4c5_input_contract():
    scene = parse_prompt("A red ball and a blue car moving left to right")
    clip = scene_to_p4c5_clip(scene, frame_count=4)
    assert clip.shape == (4, 96, 96, 25)
    assert clip.dtype == np.float32
    assert np.isfinite(clip).all()
    assert clip.min() >= 0.0 and clip.max() <= 1.0
    assert np.all(clip[..., 10] == 0.5)
    assert np.all(clip[..., 11] == 1.0)


def test_object_masks_and_unknown_categories_are_object_aligned():
    scene = parse_prompt("A red ball and a blue car")
    clip = scene_to_p4c5_clip(scene, frame_count=1)
    frame = clip[0]
    for slot in (0, 1):
        region = frame[..., slot] > 0.5
        assert region.any()
        assert np.all(frame[..., 17][region] == 1.0)
        assert np.all(frame[..., 21][region] == 1.0)
        assert np.all(frame[..., 24][region] == 1.0)
    assert np.all(frame[..., 2:10] == 0.0)


def test_motion_changes_conditioning_masks_over_time():
    scene = parse_prompt("A yellow ball moving left to right")
    clip = scene_to_p4c5_clip(scene, frame_count=5)
    first = np.argwhere(clip[0, ..., 0] > 0.5)
    last = np.argwhere(clip[-1, ..., 0] > 0.5)
    assert first.size and last.size
    assert last[:, 1].mean() > first[:, 1].mean()


def test_static_scene_has_identical_conditioning_frames():
    scene = parse_prompt("A green tree in a green field")
    clip = scene_to_p4c5_clip(scene, frame_count=3)
    assert np.array_equal(clip[0], clip[1])
    assert np.array_equal(clip[1], clip[2])


def test_adapter_rejects_more_than_ten_objects():
    scene = parse_prompt(" ".join(["red ball"] * 11))
    try:
        scene_to_p4c5_clip(scene, frame_count=1)
    except ValueError as exc:
        assert "at most 10" in str(exc)
    else:
        raise AssertionError("expected object-slot limit to be enforced")
