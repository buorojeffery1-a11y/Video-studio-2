"""BUORIN story planning and continuity primitives (deterministic v0).

This module validates structured storyboards and tracks declared character and
prop continuity. It does not perform visual recognition or generate images.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass(frozen=True)
class Character:
    character_id: str
    name: str
    appearance: str
    default_clothing: str = ""
    voice_description: str = ""
    personality: str = ""

    def __post_init__(self) -> None:
        if not self.character_id.strip() or not self.name.strip():
            raise ValueError("character_id and name are required")
        if not self.appearance.strip():
            raise ValueError(f"character {self.character_id!r} needs an appearance description")


@dataclass
class Scene:
    scene_id: str
    summary: str
    location: str
    characters: List[str] = field(default_factory=list)
    actions: List[str] = field(default_factory=list)
    clothing_overrides: Dict[str, str] = field(default_factory=dict)
    prop_changes: Dict[str, Optional[str]] = field(default_factory=dict)
    camera: str = ""
    dialogue: List[str] = field(default_factory=list)
    transition: str = ""


@dataclass
class Storyboard:
    title: str
    characters: Dict[str, Character]
    scenes: List[Scene]
    global_style: str = ""

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Storyboard":
        raw_characters = data.get("characters", [])
        character_items = raw_characters.values() if isinstance(raw_characters, dict) else raw_characters
        chars = {
            str(item["character_id"]): Character(**item)
            for item in character_items
        }
        scenes = [Scene(**item) for item in data.get("scenes", [])]
        board = cls(
            title=str(data.get("title", "Untitled story")),
            characters=chars,
            scenes=scenes,
            global_style=str(data.get("global_style", "")),
        )
        board.validate()
        return board

    def validate(self) -> None:
        if not self.scenes:
            raise ValueError("storyboard must contain at least one scene")
        seen = set()
        for scene in self.scenes:
            if not scene.scene_id.strip() or scene.scene_id in seen:
                raise ValueError("scene IDs must be non-empty and unique")
            seen.add(scene.scene_id)
            if not scene.summary.strip() or not scene.location.strip():
                raise ValueError(f"scene {scene.scene_id!r} needs summary and location")
            unknown = set(scene.characters) - set(self.characters)
            if unknown:
                raise ValueError(f"scene {scene.scene_id!r} references unknown characters: {sorted(unknown)}")
            override_unknown = set(scene.clothing_overrides) - set(self.characters)
            if override_unknown:
                raise ValueError(f"scene {scene.scene_id!r} has clothing overrides for unknown characters: {sorted(override_unknown)}")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "title": self.title,
            "global_style": self.global_style,
            "characters": {key: vars(value) for key, value in self.characters.items()},
            "scenes": [vars(scene) for scene in self.scenes],
        }


@dataclass
class ContinuityIssue:
    scene_id: str
    code: str
    message: str
    severity: str = "warning"


def check_continuity(board: Storyboard) -> List[ContinuityIssue]:
    """Check declared clothing/prop continuity; explicit changes are permitted.

    A clothing override is treated as an intentional change and becomes the
    remembered outfit for later scenes. Prop changes similarly update state;
    use None to indicate that a prop is no longer present.
    """
    board.validate()
    issues: List[ContinuityIssue] = []
    last_clothing = {
        cid: char.default_clothing for cid, char in board.characters.items()
        if char.default_clothing
    }
    last_props: Dict[str, Optional[str]] = {}
    previous_location: Optional[str] = None

    for scene in board.scenes:
        if previous_location and scene.location != previous_location and not scene.transition.strip():
            issues.append(ContinuityIssue(
                scene.scene_id, "location_change_without_transition",
                f"Location changes from {previous_location!r} to {scene.location!r} without a transition note.",
            ))
        previous_location = scene.location

        for cid, outfit in scene.clothing_overrides.items():
            if cid not in scene.characters:
                issues.append(ContinuityIssue(
                    scene.scene_id, "outfit_override_for_absent_character",
                    f"Clothing changes for {cid!r}, but that character is not listed in this scene.",
                ))
                continue
            if not outfit.strip():
                issues.append(ContinuityIssue(scene.scene_id, "empty_clothing_override", f"Empty outfit override for {cid!r}."))
                continue
            last_clothing[cid] = outfit

        for cid in scene.characters:
            if cid in last_clothing and cid not in scene.clothing_overrides:
                # The remembered outfit is available to the generation prompt.
                pass

        for prop_id, new_state in scene.prop_changes.items():
            if prop_id in last_props and last_props[prop_id] != new_state:
                # Explicit prop_changes are intentional state transitions.
                pass
            last_props[prop_id] = new_state

    return issues


def build_scene_context(board: Storyboard, scene_index: int) -> Dict[str, Any]:
    """Build a compact generation context with persistent character/prop state."""
    board.validate()
    if scene_index < 0 or scene_index >= len(board.scenes):
        raise IndexError("scene_index out of range")
    clothing = {cid: char.default_clothing for cid, char in board.characters.items() if char.default_clothing}
    props: Dict[str, Optional[str]] = {}
    for scene in board.scenes[: scene_index + 1]:
        clothing.update({cid: outfit for cid, outfit in scene.clothing_overrides.items() if outfit.strip()})
        props.update(scene.prop_changes)
    scene = board.scenes[scene_index]
    return {
        "story_title": board.title,
        "global_style": board.global_style,
        "scene_index": scene_index,
        "scene_count": len(board.scenes),
        "scene": vars(scene).copy(),
        "character_references": {
            cid: {
                **vars(board.characters[cid]),
                "current_clothing": clothing.get(cid, board.characters[cid].default_clothing),
            }
            for cid in scene.characters
        },
        "prop_state": dict(props),
        "previous_scene_summary": board.scenes[scene_index - 1].summary if scene_index > 0 else None,
        "next_scene_summary": board.scenes[scene_index + 1].summary if scene_index + 1 < len(board.scenes) else None,
    }
