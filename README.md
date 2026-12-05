<div align="center">

# Wakeel · وكيل

**A supervised AI delegate that attends video meetings on its principal's behalf: in two meetings at once, in Arabic, French and English, without ever committing to anything the principal hasn't approved.**

[![ci](https://github.com/Ahmed-Farouk10/cyrkil-ambassador/actions/workflows/ci.yml/badge.svg)](https://github.com/Ahmed-Farouk10/cyrkil-ambassador/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.12-blue)
![status](https://img.shields.io/badge/phase-0%20complete-success)
![tests](https://img.shields.io/badge/tests-passing-brightgreen)

[Principles](docs/PRINCIPLES.md) · [Acceptance tests](docs/ACCEPTANCE.md) · [Claims & evidence](docs/CLAIMS.md) · [Architecture decisions](docs/adr/) · [Evaluation datasets](eval/DATASETS.md) · [Compliance drafts](compliance/)

</div>

---

## Why this exists

Senior people in cross-border business keep running into the same wall: the meetings that matter overlap, they happen in different languages, and each one needs someone in the room who can speak for the company. The usual options are to decline, to send someone who can't commit, or to attend one meeting with an interpreter and miss the other.

Wakeel is built for the middle ground. It joins meetings as a **disclosed** AI delegate, with the principal's consented avatar and voice. The principal watches every meeting from one screen, showing the live transcript, an Arabic translation and a suggested reply, and steers privately in writing or by voice. **Nothing committal is said without their approval**, and they can stop, correct or take over at any moment.

> Other tools either *listen for* you (note-takers) or *act as* you (autonomous avatars).
> Wakeel *speaks for* you, in several rooms and languages at once, while every committal word stays your decision.

## Where it stands

Stage 1 starts with the foundation everything else depends on: **real-time multilingual speech recognition that is fast, honest about its errors, and measured on real data**.

| | Result | Evidence |
|---|---|---|
| Accuracy, FLEURS public benchmark (≈30 min per language) | Whisper large-v3-turbo **6.9 %** WER overall (AR 10.5 · FR 6.2 · EN 5.0) | ✅ [evidence bundle](eval/evidence/runs/whisper-fleurs-fast-20261205/) |
| Two meetings at once | Two independent streams, one shared GPU model · **1.7 GB** peak VRAM on a laptop RTX 5070 Ti (12 GB) | ✅ same bundle |
| Service security | Signed-token WebSocket auth, origin allow-list, server-issued stream ids, connection caps, authenticated diagnostics | ✅ [tests](tests/test_server_security.py) |
| Engineering | Automated tests, typed and versioned events, ADRs, CI, compliance templates | ✅ `pytest` · CI |
| Live mic test (principal's own voice, AR / FR / EN) | Correct language on every sentence · 750–950 ms from end of speech to final text | ⚠️ unverified: one manual session, not recorded |
| Second engine, Voxtral Realtime (FP8, local vLLM) | 10.8 % WER · 0 % flicker (append-only) · 718 ms p50 end-of-speech → text | ⚠️ unverified: earlier run, no saved record |

Every claim and its evidence (or why it is unverified) is listed in [docs/CLAIMS.md](docs/CLAIMS.md).

<sub>The 500 ms of every latency figure is deliberate: the silence the system waits for before deciding someone has finished speaking. The Voxtral numbers come from a 12 GB GPU, below the 16 GB its model card asks for, so treat them as a lower bound on what it can do. FLEURS is read speech; dialects and real meetings need our own consented recordings, and the eval harness keeps those tiers apart.</sub>

## How it works

```mermaid
flowchart LR
    P["Meeting platform<br/>Teams · Zoom · Meet"] --> C["Connector<br/>audio · roster · output"]
    C --> S["Speech + identity<br/>who said what"]
    S --> U["Understanding<br/>addressed to Wakeel?"]
    K["Knowledge base<br/>scoped to the meeting"] --> U
    U --> G{{"Approval gate<br/>founder's console"}}
    G -->|approved only| V["Voice + avatar<br/>consented"]
    V --> C
    U --> D["Meeting dashboard<br/>after the meeting"]
    D --> X["Company systems<br/>projects · tasks"]

    classDef built fill:#d8f3dc,stroke:#2d6a4f;
    class S built;
```

<sub>Green = built: the speech layer (recognition, with its security baseline). Identity, the connector and everything to its right are planned in the stages below.</sub>

Every meeting runs its **own** pipeline. Only stateless resources are shared (the speech and language models), so a fault or heavy load in one meeting cannot affect another.

**Four principles** ([details](docs/PRINCIPLES.md)): decisions stay with the founder (one approval gate, identity from the session); presence is always disclosed; company data stays under company control; every claim must be checkable ([claims](docs/CLAIMS.md), [acceptance tests](docs/ACCEPTANCE.md)).

## Engineering decisions worth a look

**Latency is measured from when audio *arrives*, not when it is processed.** The first measurements looked great: 297 ms (a historical figure; see [claims](docs/CLAIMS.md)). That was impossible, since the system waits 500 ms of silence by design. Timestamps were being taken after processing, so whenever the engine fell behind, its own lag disappeared from the number. Every chunk is now stamped on receipt, and latency is split into `endpointing_ms` (waiting for the speaker) and `compute_ms` (producing text).

**No audio is ever dropped.** Intake is lossless, with a high-water mark. When a stream falls behind, the system sheds *optional* work (live previews), emits a `stream_lagging` event and records queue depth, but never discards speech.

**The screen doesn't flicker.** Live previews use *LocalAgreement-2*: a word is shown as stable only once two consecutive hypotheses agree. It is tested as a property: stable words are never retracted.

**Hallucinations are guarded, and every drop is logged.** Whisper invents text in silence: "Thank you.", "Merci.", and Arabic subtitle credits such as «ترجمة نانسي قنقر» learned from subtitled video. The guards combine the model's own no-speech and repetition signals with a per-language blocklist. Courtesy phrases that people really say in meetings are dropped only at low confidence, and every drop is logged with its reason.

**Arabic is first-class, down to the code point.** Shared normalisation removes tashkeel and tatweel, unifies alef forms and Eastern Arabic digits, folds presentation forms and strips invisible bidi marks. The tests are written from hex code points, so terminal rendering can't hide a bug. They did catch one: an RLM-wrapped hallucination slipped past the blocklist.

**Two engines sit behind one interface, chosen by evidence.** Whisper decodes each utterance with the highest accuracy. Voxtral streams append-only text, ideal for live previews. A bake-off harness, not opinion, decides routing. The first Voxtral run showed 22–46 % "flicker" (historical; see [claims](docs/CLAIMS.md)); it was our bug, sub-word pieces treated as whole words, fixed and covered by a test before re-measuring.

**Rules are structural, not conventions.** Only the gate service may emit the event that makes Wakeel speak. The turn-taking layer can always silence it. No accent inference (a GDPR Art. 9 proxy), no emotion recognition, ever.

## Quickstart

Requirements: Windows 11 or Linux, Python 3.12 with [uv](https://docs.astral.sh/uv/), Docker, an NVIDIA GPU (CPU works for tests).

```bash
uv sync                                    # env + CUDA libraries (cuBLAS / cuDNN wheels)
cp .env.example .env                       # set POSTGRES_PASSWORD and N8N_ENCRYPTION_KEY
docker compose up -d                       # redis :6379 · postgres :5433 · n8n :5678 (localhost only)
uv run python -m pytest -q                 # the test suite, no GPU needed
```

**Talk to it** (one WebSocket = one participant track; run two clients for two meetings):

```bash
export STT_AUTH_SECRET=$(python -c "import secrets; print(secrets.token_urlsafe(48))")
uv run python -m stt.server                                    # ws://127.0.0.1:8010/ws/transcribe
export STT_TOKEN=$(uv run python -m stt.auth issue --client me)    # signed, 5 min, one stream id
uv run python -m stt.client --device 1 --partials                  # your microphone
uv run python -m stt.client --file talk.wav                         # a recording, paced in real time
```

**Run the bake-off:**

```bash
uv run python -m eval.public fleurs --minutes 30 --seed 13       # reproducible public subset
uv run python -m eval.run eval/data/public/fleurs/manifest.jsonl --engine whisper --concurrency 2
```

<details>
<summary>Second engine: Voxtral Realtime on vLLM (WSL2)</summary>

vLLM is Linux-only, so Voxtral runs in WSL2. On a 12 GB GPU it runs FP8, in eager mode, with ~4-minute sessions (see the script's comments for why).

```bash
wsl -d Ubuntu -- bash stt/engines/voxtral_wsl.sh setup
wsl -d Ubuntu -- bash stt/engines/voxtral_wsl.sh serve          # ws://127.0.0.1:8011/v1/realtime
uv run python -m eval.run eval/data/public/fleurs/manifest.jsonl --engine voxtral --concurrency 2
```
</details>

## Repository map

| Path | What's inside |
|---|---|
| [`stt/`](stt/) | Segmenter state machine, streaming Silero VAD (no torch), Whisper and Voxtral engines, hallucination guards, lossless intake, WebSocket server and client |
| [`eval/`](eval/) | WER / CER / flicker / latency harness, [evidence bundles](eval/evidence/) and `reproduce.sh`; tiers `cyrkil-recorded` · `public-benchmark` · `synthetic`, never pooled; [dataset licences](eval/DATASETS.md) |
| [`research/turn_taking/`](research/turn_taking/) | Consent-first protocol for a V-JEPA 2.1 + prosody turn-end predictor: auto-labeller, correction CLI, target definition |
| [`compliance/`](compliance/) | Consent form, disclosure lines (EN / FR / AR), recording notice, DPIA outline (drafts for legal review) |
| [`capture/`](capture/) | Audio sources: files paced in real time, microphones |
| [`docs/`](docs/) | [Principles](docs/PRINCIPLES.md), [acceptance tests](docs/ACCEPTANCE.md), [claims](docs/CLAIMS.md), [ADRs](docs/adr/) |

## Delivery stages

Each stage is usable on its own and ends in a decision. Durations are estimates for one engineer.

| Stage | Scope | Status |
|---|---|---|
| 1 · Foundation (~6 wks) | Security baseline · connector for the main platform · speech and identity · reproducible evaluation on consented recordings | 🟡 security baseline ✅ · speech ✅ · reproducible evaluation ✅ on public data · connector, identity and consented recordings ⬜ |
| 2 · Copilot and dashboard (~6 wks) | Founder's console with transcript, translation and suggested replies · meeting dashboard · task integration | ⬜ |
| 3 · Knowledge and answers (~8 wks) | Scoped knowledge base · company integrations · supervised answers in a standard voice | ⬜ |
| 4 · Voice and avatar | Personal voice and avatar, after consent and Microsoft's approval | ⬜ |
| 5 · Two meetings | Simultaneous meetings from one console | ⬜ |

Acceptance status per capability: [docs/ACCEPTANCE.md](docs/ACCEPTANCE.md).

## Responsible by design

- **Disclosed, always.** Wakeel announces itself as an AI at the start of every meeting (EU AI Act Art. 50).
- **Consent first.** Likeness and voice only with the founder's recorded, revocable consent; recording only with every participant's consent; EU data (GDPR).
- **Accountable.** Every AI utterance is logged with who approved it in an append-only, hash-chained trail (stage 2).
- **Never:** emotion recognition, lie detection, accent inference, or identity tracking across meetings without opt-in consent.

---

<sub>CYRKIL SASU · Paris. Proprietary; all rights reserved.</sub>
