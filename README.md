# Wakeel (وكيل)

CYRKIL's supervised AI meeting delegate. **Phase 0** covers the foundation and the measurement tools: local GPU speech recognition for two streams at once, a WER and latency bake-off harness, and the turn-taking data protocol. No avatar, voice, agents or dashboard yet.

Read **[CLAUDE.md](CLAUDE.md)** first, especially the non-negotiable rules. Architecture: [ADR 0001](docs/adr/0001-architecture.md), [ADR 0002](docs/adr/0002-stt-scope-and-speakers.md). Compliance drafts (for DPO review): [compliance/](compliance/).

## Quickstart (Windows 11, NVIDIA GPU)
```powershell
uv sync                                   # Python 3.12 env with CUDA libs (cuBLAS/cuDNN wheels)
copy .env.example .env                    # then set POSTGRES_PASSWORD and N8N_ENCRYPTION_KEY
docker compose up -d                      # redis :6379, postgres :5433, n8n :5678 (localhost only)
uv run python -m pre_commit install       # ruff, gitleaks (docker), large-file guard
uv run python -m pytest -q                # unit tests, no GPU needed
```
On machines with Windows Application Control, the venv's `.exe` shims are blocked. Always run tools as `python -m <tool>`.

### Speech recognition service
```powershell
uv run python -m stt.server               # ws://127.0.0.1:8010/ws/transcribe, GET /health
uv run python -m stt.client --file talk.wav --stream-id meetingA --partials
uv run python -m stt.client --device 1 --stream-id meetingB   # microphone (--list-devices)
```
- **One WebSocket = one participant track.** The client sends 16 kHz mono int16 PCM, then the text frame `end`.
- **Events** (`stt/events.py`, schema v1):
  - `segment_partial` carries the LocalAgreement-2 stable and unstable text.
  - `segment_committed` carries the text, language, confidence and `endpointing_ms` + `compute_ms` = `latency_ms`, plus the reasons for any hallucination-guard drops.
  - `stream_lagging` is sent when the backlog passes `STT_HIGH_WATER_S`. Partials pause; audio is never dropped.
- **First start** downloads `large-v3-turbo` (~1.6 GB) and warms up the GPU.

### Bake-off (`eval/`)
```powershell
uv run python -m eval.run eval/data/manifest.jsonl --engine whisper --concurrency 2 --out eval/data/results/whisper.json
```
- **Manifest** is JSONL: `{"audio", "reference", "language": "ar|fr|en|mixed", "dialect"?, "synthetic"?}`.
- **Report:** corpus WER per language/dialect (mixed-language rows include a detected-language breakdown), flicker rate, and endpointing, compute and total latency as p50/p95.
- **Synthetic audio** (e.g. TTS) is marked **SYNTHETIC — NOT VALID**. Only consented real recordings count.

### Voxtral Realtime (second engine, bake-off only)
vLLM is Linux-only, so this engine runs in WSL2. It is FP8 because the official model needs ≥16 GB of GPU memory in BF16.
```powershell
wsl -d Ubuntu -- bash stt/engines/voxtral_wsl.sh setup
wsl -d Ubuntu -- bash stt/engines/voxtral_wsl.sh serve       # ws://127.0.0.1:8011/v1/realtime
uv run python -m eval.run eval/data/manifest.jsonl --engine voxtral
```
Stop the Whisper server first: the 12 GB dev GPU holds one engine at a time.

### Turn-taking research data
```powershell
uv run python -m research.turn_taking.auto_label research/turn_taking/data/session_001
uv run python -m research.turn_taking.label_cli  research/turn_taking/data/session_001
```
See [research/turn_taking/SPEC.md](research/turn_taking/SPEC.md). Labeling refuses to run without every participant's consent in `consent.json`.

## Layout
| Folder | Phase 0 content |
|---|---|
| `capture/` | file (real-time paced) and microphone sources |
| `stt/` | segmenter, streaming Silero VAD, Whisper + Voxtral engines, guards, intake, WebSocket server/client |
| `eval/` | WER, flicker, latency harness |
| `research/turn_taking/` | spec, auto-labeler, correction CLI |
| `compliance/` | consent, disclosure (EN/FR/AR), recording notice, DPIA outline (drafts) |
| `agents/ gate/ avatar/ dashboard/ integrations/` | placeholders for later phases |
