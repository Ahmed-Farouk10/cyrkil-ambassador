# Principles and conventions

Wakeel speaks in someone's name, with their face and voice. That only works if a few things are true every single time, not most of the time. This page lists them. When a feature, a deadline or a shortcut conflicts with one of these, the principle wins, and we stop and talk about it.

## Four principles

1. **Decisions stay with the founder.** Wakeel may answer from approved knowledge but cannot commit the company. One server-side component, the approval gate, is the only path to a committal answer, and identity comes from the authenticated session, never from the client. This is enforced in code, not in a model's instructions.
2. **Presence is always disclosed.** Wakeel joins under a name that says what it is and states it at the start of every meeting. The founder's voice and likeness are used only with recorded, revocable consent.
3. **Company data stays under company control.** Local by default; a hosted service only where it measurably does better and its data handling meets the conditions in the proposal. Each meeting sees only the knowledge cleared for it.
4. **Every claim must be checkable.** Capabilities come with acceptance tests ([ACCEPTANCE.md](ACCEPTANCE.md)) and every quality figure with its evidence ([CLAIMS.md](CLAIMS.md)).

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
- **Small commits**, one concern each. A security property gets its failing test committed before the fix.
- **Audio format.** Audio is 16 kHz mono: int16 on the wire, float32 in code. Times are seconds, either audio time or `time.monotonic()` wall time, never mixed.
- **No media or models in git.** Audio, video, models and datasets live in the ignored `eval/data/` and `research/turn_taking/data/` folders.
- **Local services** come from `docker compose up -d` (project `wakeel`). Postgres listens on 5433.
