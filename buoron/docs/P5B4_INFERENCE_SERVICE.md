# BUORON P5-B4 CPU inference service (experimental)

This service exposes the existing P5-B4 research renderer over authenticated HTTP. It does not train a model and does not use a GPU.

## Required checkpoint

Place the matching pilot checkpoint at `buoron/checkpoints/p5b4-pilot-seed-17.pt`, or set `BUORON_P5B4_CHECKPOINT` to its absolute path. The checkpoint must be the matching `p5b4-checkpoint-v1` payload, including its tokenizer and model configuration.

## Run locally

```bash
python -m venv .venv
. .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.5.1
pip install -r buoron/requirements-inference.txt
export BUORON_INFERENCE_TOKEN='replace-with-a-long-random-secret'
export BUORON_P5B4_CHECKPOINT='/absolute/path/to/p5b4-pilot-seed-17.pt'
PYTHONPATH=buoron/src:buoron uvicorn service.app:app --app-dir buoron --host 0.0.0.0 --port 8000
```

## API

- `GET /health`: readiness and checkpoint presence; no secret required.
- `POST /generate`: bearer-token protected. JSON body: `{"prompt":"A red kite flying over a quiet beach","fps":8,"format":"gif"}`. Returns a GIF or MP4 file. MP4 requires FFmpeg.

Example:

```bash
curl http://localhost:8000/generate \
  -H "Authorization: Bearer $BUORON_INFERENCE_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"prompt":"A red kite flying over a quiet beach","fps":8,"format":"gif"}' \
  --output preview.gif
```

## Limits and security

- CPU inference only; one concurrent generation by default (configurable up to two).
- Prompt length 3–1000 characters; FPS 1–12.
- Keep the bearer token in server-side secret storage. Never put it in browser code or commit it.
- The service is not deployed by this commit. Deploy it to a CPU-capable Python host before connecting a Supabase Edge Function.
- P5-B4 is a small research pilot trained on a bounded MOVi-A sample. Visual quality, prompt adherence, temporal stability, latency and commercial readiness have not been validated. This is not a production text-to-video model.
