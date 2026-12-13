"""Deterministic text-to-scene renderer for CPU-only pipeline tests.

This is a procedural prototype, not a learned text-to-video model.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import re
from pathlib import Path

from PIL import Image, ImageDraw

PALETTE = {
    "red": (220, 55, 55), "blue": (55, 115, 220),
    "green": (55, 165, 90), "yellow": (245, 205, 65),
    "orange": (235, 135, 45), "purple": (145, 85, 190),
    "pink": (235, 125, 165), "white": (245, 245, 245),
    "black": (30, 30, 35), "brown": (130, 85, 55),
    "gray": (135, 140, 145), "grey": (135, 140, 145),
}
OBJECTS = ("ball", "sun", "moon", "car", "person", "cat", "dog",
           "tree", "house", "cloud", "star", "bird")
BACKGROUND = {
    "sunset": (245, 155, 105), "night sky": (18, 25, 55),
    "blue sky": (145, 205, 245), "green field": (125, 185, 105),
    "white background": (248, 248, 248), "black background": (18, 18, 22),
}


@dataclass
class SceneObject:
    object_id: str
    kind: str
    color: str
    x: float
    y: float
    size: float = 0.13
    motion: str = "none"


@dataclass
class Scene:
    prompt: str
    width: int
    height: int
    background: tuple[int, int, int]
    objects: list[SceneObject]

    def to_dict(self) -> dict:
        return {
            "prompt": self.prompt, "width": self.width, "height": self.height,
            "background": list(self.background),
            "objects": [asdict(item) for item in self.objects],
        }

    def save_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")


def _motion_from_prompt(text: str) -> str:
    if "bounce" in text or "bouncing" in text:
        if "vertical" in text or "up and down" in text:
            return "bounce_vertical"
        return "bounce_horizontal"
    if "diagonal" in text or "diagonally" in text:
        if "up" in text:
            return "diagonal_up"
        return "diagonal_down"
    if ("top to bottom" in text or "downward" in text
            or "moving down" in text or "moves down" in text):
        return "top_to_bottom"
    if ("bottom to top" in text or "upward" in text
            or "moving up" in text or "moves up" in text):
        return "bottom_to_top"
    if ("left to right" in text or "moves right" in text
            or "moving right" in text):
        return "left_to_right"
    if ("right to left" in text or "moves left" in text
            or "moving left" in text):
        return "right_to_left"
    if any(word in text for word in ("moving", "moves", "rolling", "flying")):
        return "left_to_right"
    return "none"


def parse_prompt(prompt: str, width: int = 128, height: int = 128) -> Scene:
    """Parse a deliberately small, explicit English prompt vocabulary."""
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a non-empty string")
    if not (32 <= width <= 1024 and 32 <= height <= 1024):
        raise ValueError("width and height must be between 32 and 1024")

    text = prompt.lower()
    background = (220, 225, 230)
    for phrase, rgb in BACKGROUND.items():
        if phrase in text:
            background = rgb
            break

    direction = _motion_from_prompt(text)
    matches = []
    pattern = re.compile(
        r"\b(?:(red|blue|green|yellow|orange|purple|pink|white|black|brown|gray|grey)\s+)?"
        r"(ball|sun|moon|car|person|cat|dog|tree|house|cloud|star|bird)\b"
    )
    for match in pattern.finditer(text):
        kind = match.group(2)
        color = match.group(1)
        if not color:
            color = {
                "sun": "yellow", "moon": "white", "tree": "green",
                "car": "red", "cloud": "white", "star": "yellow",
                "house": "orange", "bird": "blue",
            }.get(kind, "orange")
        matches.append((kind, color))

    if not matches:
        raise ValueError(
            "No supported object found. Try a prompt with a ball, sun, moon, "
            "car, person, cat, dog, tree, house, cloud, star, or bird."
        )
    if len(matches) > 10:
        raise ValueError("This prototype supports at most 10 objects per scene")

    objects = []
    for index, (kind, color) in enumerate(matches):
        x = 0.18 + (0.64 * (index / max(1, len(matches) - 1)))
        y = {
            "sun": 0.22, "moon": 0.22, "cloud": 0.28, "bird": 0.34,
            "tree": 0.68, "house": 0.70, "car": 0.76, "person": 0.68,
            "cat": 0.78, "dog": 0.78, "ball": 0.58, "star": 0.30,
        }[kind]
        moving = direction if direction != "none" and (
            len(matches) == 1 or index == 0 or kind in ("car", "ball", "bird")
        ) else "none"
        objects.append(SceneObject(
            object_id=f"object_{index + 1}", kind=kind, color=color,
            x=x, y=y, motion=moving,
        ))
    return Scene(prompt=prompt.strip(), width=width, height=height,
                 background=background, objects=objects)


def object_position(item: SceneObject, frame_index: int,
                    frame_count: int) -> tuple[float, float]:
    """Return a moving object's normalized (x, y) position for one frame."""
    if frame_count < 1 or not 0 <= frame_index < frame_count:
        raise ValueError("frame_index must be inside a positive frame_count")
    progress = frame_index / max(1, frame_count - 1)
    x, y = item.x, item.y
    if item.motion == "left_to_right":
        x = 0.10 + 0.80 * progress
    elif item.motion == "right_to_left":
        x = 0.90 - 0.80 * progress
    elif item.motion == "top_to_bottom":
        y = 0.10 + 0.80 * progress
    elif item.motion == "bottom_to_top":
        y = 0.90 - 0.80 * progress
    elif item.motion == "diagonal_down":
        x, y = 0.10 + 0.80 * progress, 0.10 + 0.80 * progress
    elif item.motion == "diagonal_up":
        x, y = 0.10 + 0.80 * progress, 0.90 - 0.80 * progress
    elif item.motion == "bounce_horizontal":
        x = 0.10 + 0.80 * (1.0 - abs(2.0 * progress - 1.0))
    elif item.motion == "bounce_vertical":
        y = 0.10 + 0.80 * (1.0 - abs(2.0 * progress - 1.0))
    return x, y


def _draw_object(draw: ImageDraw.ImageDraw, item: SceneObject,
                 cx: float, cy: float, scale: float) -> None:
    color = PALETTE[item.color]
    r = max(3, int(item.size * scale))
    box = (int(cx-r), int(cy-r), int(cx+r), int(cy+r))
    if item.kind in ("ball", "sun", "moon", "star"):
        draw.ellipse(box, fill=color)
        if item.kind == "star":
            draw.line((cx-r, cy, cx+r, cy), fill=(255, 255, 255), width=1)
            draw.line((cx, cy-r, cx, cy+r), fill=(255, 255, 255), width=1)
    elif item.kind == "cloud":
        draw.ellipse((cx-r, cy-r//2, cx, cy+r//2), fill=color)
        draw.ellipse((cx-r//3, cy-r, cx+r//2, cy+r//2), fill=color)
        draw.ellipse((cx, cy-r//2, cx+r, cy+r//2), fill=color)
    elif item.kind == "car":
        draw.rectangle((cx-r, cy-r//3, cx+r, cy+r//2), fill=color)
        draw.polygon([(cx-r//2, cy-r//3), (cx-r//4, cy-r),
                      (cx+r//2, cy-r), (cx+r//2, cy-r//3)], fill=color)
        draw.ellipse((cx-r//2, cy+r//3, cx-r//5, cy+r*2//3), fill=(35, 35, 40))
        draw.ellipse((cx+r//4, cy+r//3, cx+r*3//5, cy+r*2//3), fill=(35, 35, 40))
    elif item.kind == "tree":
        draw.rectangle((cx-r//5, cy, cx+r//5, cy+r), fill=(115, 75, 45))
        draw.ellipse((cx-r, cy-r, cx+r, cy+r//2), fill=color)
    elif item.kind == "house":
        draw.rectangle((cx-r, cy-r//3, cx+r, cy+r), fill=color)
        draw.polygon([(cx-r-r//5, cy-r//3), (cx, cy-r-r//2),
                      (cx+r+r//5, cy-r//3)], fill=(125, 65, 55))
        draw.rectangle((cx-r//5, cy+r//3, cx+r//5, cy+r), fill=(90, 65, 45))
    elif item.kind == "person":
        draw.ellipse((cx-r//3, cy-r, cx+r//3, cy-r//3), fill=color)
        draw.line((cx, cy-r//3, cx, cy+r//2), fill=color, width=max(2, r//3))
        draw.line((cx, cy, cx-r//2, cy+r//3), fill=color, width=max(2, r//4))
        draw.line((cx, cy, cx+r//2, cy+r//3), fill=color, width=max(2, r//4))
        draw.line((cx, cy+r//2, cx-r//3, cy+r), fill=color, width=max(2, r//4))
        draw.line((cx, cy+r//2, cx+r//3, cy+r), fill=color, width=max(2, r//4))
    else:
        draw.ellipse(box, fill=color)
        draw.ellipse((cx-r//2, cy-r, cx-r//5, cy-r//2), fill=(30, 30, 30))
        draw.ellipse((cx+r//5, cy-r, cx+r//2, cy-r//2), fill=(30, 30, 30))


def render_frame(scene: Scene, frame_index: int = 0, frame_count: int = 24) -> Image.Image:
    if frame_count < 1 or not 0 <= frame_index < frame_count:
        raise ValueError("frame_index must be inside a positive frame_count")
    image = Image.new("RGB", (scene.width, scene.height), scene.background)
    draw = ImageDraw.Draw(image)
    for item in scene.objects:
        x, y = object_position(item, frame_index, frame_count)
        _draw_object(draw, item, int(x * scene.width),
                     int(y * scene.height), min(scene.width, scene.height))
    return image


def render_frames(scene: Scene, frame_count: int = 24) -> list[Image.Image]:
    if not 1 <= frame_count <= 600:
        raise ValueError("frame_count must be between 1 and 600")
    return [render_frame(scene, i, frame_count) for i in range(frame_count)]


def export_mp4(scene: Scene, output_path: str | Path,
               frame_count: int = 24, fps: int = 8) -> Path:
    """Encode generated RGB frames as H.264 MP4 using a bundled CPU ffmpeg."""
    if not 1 <= fps <= 60:
        raise ValueError("fps must be between 1 and 60")
    import imageio_ffmpeg

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    process = imageio_ffmpeg.write_frames(
        str(output), (scene.width, scene.height), pix_fmt_in="rgb24",
        pix_fmt_out="yuv420p", fps=fps, codec="libx264",
        quality=7, macro_block_size=2,
    )
    process.send(None)
    try:
        for frame in render_frames(scene, frame_count):
            process.send(frame.tobytes())
    finally:
        process.close()
    if not output.exists() or output.stat().st_size == 0:
        raise RuntimeError("MP4 encoder did not produce an output file")
    return output
