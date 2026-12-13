from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "buoron" / "src"))

from buoron_core.text_scene import (
    export_mp4, object_position, parse_prompt, render_frame, render_frames,
)


def test_prompt_becomes_structured_scene():
    scene = parse_prompt("A red ball and a blue car moving left to right across a blue sky")
    assert len(scene.objects) == 2
    assert scene.objects[0].kind == "ball"
    assert scene.objects[0].color == "red"
    assert scene.objects[1].kind == "car"
    assert scene.objects[0].motion == "left_to_right"
    assert scene.background == (145, 205, 245)


def test_sunset_background_has_priority_over_blue_sky_phrase():
    scene = parse_prompt("A yellow sun at sunset over a blue sky")
    assert scene.background == (245, 155, 105)


def test_rendered_frames_are_valid_and_motion_changes():
    scene = parse_prompt("A yellow ball moving left to right")
    frames = render_frames(scene, frame_count=5)
    assert len(frames) == 5
    assert all(frame.size == (128, 128) for frame in frames)
    assert all(frame.mode == "RGB" for frame in frames)
    assert frames[0].tobytes() != frames[-1].tobytes()


def test_static_scene_keeps_object_position():
    scene = parse_prompt("A green tree in a green field")
    first = render_frame(scene, 0, 4)
    last = render_frame(scene, 3, 4)
    assert first.tobytes() == last.tobytes()


def test_vertical_and_diagonal_trajectories():
    down = parse_prompt("A blue bird moving top to bottom").objects[0]
    assert down.motion == "top_to_bottom"
    assert object_position(down, 0, 5)[1] == 0.10
    assert object_position(down, 4, 5)[1] == 0.90

    diagonal = parse_prompt("A red ball moving diagonally down").objects[0]
    assert diagonal.motion == "diagonal_down"
    assert object_position(diagonal, 0, 5) == (0.10, 0.10)
    assert object_position(diagonal, 4, 5) == (0.90, 0.90)


def test_bounce_returns_to_start_position():
    ball = parse_prompt("A yellow ball bouncing horizontally").objects[0]
    assert ball.motion == "bounce_horizontal"
    start = object_position(ball, 0, 9)
    middle = object_position(ball, 4, 9)
    end = object_position(ball, 8, 9)
    assert start == end
    assert middle[0] == 0.90


def test_mp4_export_creates_nonempty_file(tmp_path):
    scene = parse_prompt("A red ball moving left to right")
    output = export_mp4(scene, tmp_path / "test.mp4", frame_count=4, fps=4)
    assert output.exists()
    assert output.stat().st_size > 100
