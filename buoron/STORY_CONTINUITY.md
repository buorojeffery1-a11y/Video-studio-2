# BUORIN Story Memory and Character Continuity (v0)

This is a deterministic, structured foundation for story planning. It is not yet a learned storyboard-understanding model or a visual identity recognizer.

## Current capabilities

- Character Bible records: stable character ID, name, appearance, default clothing, voice description and personality.
- Ordered scenes: location, summary, participating character IDs, actions, camera description, dialogue and transition note.
- Continuity state: carries declared clothing and prop states into later scene contexts.
- Validation: rejects duplicate scene IDs, unknown character references and incomplete scene descriptions; warns when a location changes without a transition note.
- Scene context: provides the selected scene, persistent character references, prop state, and adjacent scene summaries for a future generation model.

## Minimal example

```python
from buoron_core.story import Storyboard, build_scene_context, check_continuity

story = Storyboard.from_dict({
    "title": "The Lost Key",
    "global_style": "cinematic, natural light",
    "characters": [{
        "character_id": "maya", "name": "Maya",
        "appearance": "young woman with curly black hair",
        "default_clothing": "red jacket"
    }],
    "scenes": [{
        "scene_id": "scene-1", "summary": "Maya searches the kitchen",
        "location": "kitchen", "characters": ["maya"],
        "actions": ["searches the table"], "prop_changes": {"key": "on table"}
    }]
})

issues = check_continuity(story)
context = build_scene_context(story, 0)
```

## Important limitations and next research steps

- Character descriptions are user/developer supplied metadata; this module does not compare generated faces or detect identity drift in pixels.
- Storyboards must currently be supplied as structured data; natural-language story parsing is not implemented here.
- Continuity checks only cover declared locations, clothing changes, character references and prop state. They cannot infer plot contradictions from arbitrary prose.
- Next: add a text-to-structured-storyboard parser, then image-based character reference embeddings and scene-level visual consistency evaluation. Keep those as separate measurable experiments.
