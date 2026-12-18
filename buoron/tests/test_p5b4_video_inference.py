from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from buoron_core.p5b4_tokenizer import P5B4Tokenizer
from buoron_core.text_to_motion import P5B4TextToMotion
from generate_p5b4_video import load_generator, render_prompt


def make_checkpoint(path: Path) -> None:
    tokenizer = P5B4Tokenizer.from_training_examples([
        {"split": "train", "caption": "a red ball moves right"},
        {"split": "train", "caption": "a blue cube moves left"},
    ])
    config = {
        "vocab_size": tokenizer.vocab_size,
        "pad_token_id": tokenizer.PAD_ID,
        "frames": 4,
        "image_size": 16,
        "width": 32,
        "heads": 4,
    }
    model = P5B4TextToMotion(**config).cpu().eval()
    torch.save({
        "format": "p5b4-checkpoint-v1",
        "model_config": config,
        "tokenizer": tokenizer.to_dict(),
        "model_state_dict": model.state_dict(),
    }, path)


def test_load_generator_uses_checkpoint_tokenizer_and_model(tmp_path: Path) -> None:
    checkpoint = tmp_path / "model.pt"
    make_checkpoint(checkpoint)
    model, tokenizer = load_generator(checkpoint)
    assert isinstance(model, P5B4TextToMotion)
    assert tokenizer.vocab_size == model.token_embedding.num_embeddings


def test_prompt_renders_gif_and_metadata(tmp_path: Path) -> None:
    checkpoint = tmp_path / "model.pt"
    output = tmp_path / "preview.gif"
    make_checkpoint(checkpoint)
    result = render_prompt(checkpoint, "a red ball moves right", output, fps=4)
    assert result["status"] == "RESEARCH_VIDEO_RENDERED"
    assert result["frames"] == 4
    assert output.exists()
    assert output.with_suffix(".gif.json").exists()
    with Image.open(output) as gif:
        assert gif.n_frames == 4
        assert gif.size == (16, 16)


def test_rejects_empty_prompt_and_wrong_extension(tmp_path: Path) -> None:
    checkpoint = tmp_path / "model.pt"
    make_checkpoint(checkpoint)
    with pytest.raises(ValueError, match="prompt"):
        render_prompt(checkpoint, "  ", tmp_path / "out.gif")
    with pytest.raises(ValueError, match="extension"):
        render_prompt(checkpoint, "a ball", tmp_path / "out.webm")


def test_mp4_requires_ffmpeg_when_not_installed(monkeypatch, tmp_path: Path) -> None:
    checkpoint = tmp_path / "model.pt"
    make_checkpoint(checkpoint)
    monkeypatch.setattr("generate_p5b4_video.shutil.which", lambda _: None)
    with pytest.raises(RuntimeError, match="ffmpeg"):
        render_prompt(checkpoint, "a ball moves", tmp_path / "out.mp4")
