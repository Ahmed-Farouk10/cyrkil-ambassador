# Principles and conventions

Wakeel speaks in someone's name, with their face and voice. That only works if a few things are true every single time, not most of the time. This page lists them. When a feature, a deadline or a shortcut conflicts with one of these, the principle wins, and we stop and talk about it.

## Non-negotiables

1. **Consent for likeness.** The avatar and voice exist only with the principal's recorded, revocable consent ([consent form](../compliance/principal-consent-form.md)). Revoking it disables both immediately.
2. **The principal approves commitments.** Only the principal, or an operator they named, approves anything committal. No agent and no configuration can route around the approval gate.
3. **Disclosure.** The other party is told at the start of every meeting that an AI delegate is present (EU AI Act Art. 50). [Disclosure lines in EN / FR / AR](../compliance/disclosure-lines.md).
4. **Recording consent and EU data.** Meetings are recorded only with every participant's consent. Data and processing stay in EU regions (GDPR).
5. **An audit trail for every word.** Each AI utterance is logged with who approved it, in an append-only trail.
6. **No emotion recognition or lie detection, ever.** That covers voice, face and text. Prosody is used for one thing only: timing turns.
7. **No accent inference, and no identity across meetings.** Speech routing uses the detected language plus the *declared* dialect. Speaker embeddings, if ever used, live inside one meeting and are deleted when it ends ([ADR 0002](adr/0002-stt-scope-and-speakers.md)).
8. **Secrets stay out of git.** `.env` is ignored; `.env.example` holds names, never values. A gitleaks hook checks every commit.

## How the system is shaped

- **One pipeline per meeting.** Capture, recognition state, agent context, memory and approval queue are never shared between meetings. Only stateless or thread-safe resources are shared: the GPU model and the event bus.
- **Speech flows one way through a gate:** capture → VAD + recognition → translation → suggestion → **approval gate** → voice + avatar → meeting.
- **Automation stays out of the live path.** n8n runs before and after meetings through webhooks, never between someone speaking and Wakeel answering ([ADR 0001](adr/0001-architecture.md)).
- **Decisions are made on evidence.** Engine routing, denoising, fusion and turn prediction each have to beat the baseline in [`eval/`](../eval/) before they ship.

## Conventions

- **Python 3.12 with [uv](https://docs.astral.sh/uv/).** Run tools as `uv run python -m <tool>`; on some locked-down Windows machines the venv's `.exe` shims are blocked.
- **Lint and test before every commit.** `ruff check` and `ruff format` (line length 100), plus `pytest`. Tests that need a GPU are marked `gpu` and skipped by default.
- **Small commits**, one concern each.
- **Audio format.** Audio is 16 kHz mono: int16 on the wire, float32 in code. Times are seconds, either audio time or `time.monotonic()` wall time, never mixed.
- **No media or models in git.** Audio, video, models and datasets live in the ignored `eval/data/` and `research/turn_taking/data/` folders.
- **Local services** come from `docker compose up -d` (project `wakeel`). Postgres listens on 5433.
