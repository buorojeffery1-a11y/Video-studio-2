"""Authenticated CPU-only HTTP wrapper for the P5-B4 research renderer."""
from __future__ import annotations

import os
import tempfile
import threading
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import FileResponse
from starlette.background import BackgroundTask
from pydantic import BaseModel, Field

from scripts.generate_p5b4_video import render_prompt

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = Path(os.environ.get("BUORON_P5B4_CHECKPOINT", str(ROOT / "checkpoints" / "p5b4-pilot-seed-17.pt")))
API_TOKEN = os.environ.get("BUORON_INFERENCE_TOKEN", "")
MAX_CONCURRENT = max(1, min(2, int(os.environ.get("BUORON_MAX_CONCURRENT", "1"))))
_slots = threading.BoundedSemaphore(MAX_CONCURRENT)

app = FastAPI(title="BUORON P5-B4 Research Inference", version="0.1.0")


class GenerateRequest(BaseModel):
    prompt: str = Field(min_length=3, max_length=1000)
    fps: int = Field(default=8, ge=1, le=12)
    format: Literal["gif", "mp4"] = "gif"


def require_token(authorization: str | None = Header(default=None)) -> None:
    if not API_TOKEN:
        raise HTTPException(status_code=503, detail="Inference service token is not configured.")
    if authorization != f"Bearer {API_TOKEN}":
        raise HTTPException(status_code=401, detail="A valid bearer token is required.")


@app.get("/health")
def health():
    return {
        "service": "buoron-p5b4-research",
        "status": "ready" if CHECKPOINT.is_file() else "checkpoint_missing",
        "checkpoint_available": CHECKPOINT.is_file(),
        "device": "cpu",
        "max_concurrent_generations": MAX_CONCURRENT,
        "model_notice": "Research pilot; visual quality and prompt adherence are not production-validated.",
    }


@app.post("/generate", dependencies=[Depends(require_token)])
def generate(request: GenerateRequest):
    if not CHECKPOINT.is_file():
        raise HTTPException(status_code=503, detail="P5-B4 checkpoint is not installed on this server.")
    if not _slots.acquire(blocking=False):
        raise HTTPException(status_code=429, detail="The research renderer is busy. Try again shortly.")
    temp_dir = tempfile.mkdtemp(prefix="buoron-p5b4-")
    output = Path(temp_dir) / ("preview." + request.format)
    try:
        render_prompt(CHECKPOINT, request.prompt.strip(), output, fps=request.fps)
        if not output.is_file() or output.stat().st_size < 128:
            raise RuntimeError("Renderer did not produce a valid output file.")
        media_type = "image/gif" if request.format == "gif" else "video/mp4"
        return FileResponse(
            output,
            media_type=media_type,
            filename=output.name,
            background=BackgroundTask(_cleanup, temp_dir),
        )
    except RuntimeError as exc:
        _cleanup(temp_dir)
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        _cleanup(temp_dir)
        raise HTTPException(status_code=500, detail="P5-B4 inference failed. Check server logs.") from exc
    finally:
        _slots.release()


def _cleanup(path: str) -> None:
    import shutil
    shutil.rmtree(path, ignore_errors=True)
