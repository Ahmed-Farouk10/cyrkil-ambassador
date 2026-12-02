# ADR 0001: Per-meeting pipeline, and n8n outside the real-time loop

- **Status:** Accepted (Phase 0)
- **Date:** 2026-12-02

## Context
Wakeel attends up to two meetings at once, each in Arabic, French or English. Every committal statement needs human approval, so latency is spent in two places: the machine pipeline and the supervisor's decision. The machine part must be small, predictable and measurable. We also need meeting automation (calendar, briefing packs, minutes, CRM updates). n8n is good at that, but it is not a real-time system.

## Decision

### 1. One independent pipeline per meeting
```
meeting audio ─► capture ─► VAD segmenter ─► STT (shared GPU model) ─► translation ─► agent suggestion
                                                                                           │
dashboard ◄──────────────── events (Redis) ◄─────────────────────────────────────────────┤
   │ approve / edit / stop / take over                                                     ▼
   └──────────────────────────────────────────────────────────────────────────────► approval gate
                                                                                           │
meeting ◄─ avatar video ◄─ personal voice TTS ◄────────────── approved text only ◄────────┘
                                       every utterance + approver ─► audit log (Postgres, append-only)
```
- **State is per meeting.** Each meeting has its own capture, VAD and segmenter state, language, agent context and gate queue. The two meetings share only stateless or thread-safe resources: the GPU Whisper model (`num_workers=2`) and the event bus. A fault in one meeting must not stall the other.
- **The STT boundary is a WebSocket.** Clients push 16 kHz mono int16 PCM, and the server returns final segments with `language`, `language_prob`, `confidence` and `latency_ms`. The server never opens audio devices, so the Phase 1 meeting bot replaces the Phase 0 CLI client without any change to STT.
- **Endpointing is VAD-based** for Phase 0: Silero VAD with hysteresis and 500 ms of silence. `latency_ms` is measured from the end of speech to the final transcript, so it includes that silence. The turn-taking research (`research/turn_taking/`) aims to shorten the wait by predicting the turn end.
- **The gate is the only path to speech.** TTS and avatar accept only gate-approved text, and every utterance is logged with its approver.
- **Compute is local, the cloud is EU.** STT runs on the local GPU. Azure services (Foundry, personal voice, avatar) are restricted to EU regions.

### 2. n8n stays outside the real-time loop
n8n is called by webhook **before** the meeting (briefing pack, calendar, consent reminders) and **after** it (minutes, follow-ups, CRM). It is never on the path between someone speaking and Wakeel responding, for these reasons:
- **Latency.** A workflow run adds queueing, node-by-node execution and HTTP hops, all of unbounded duration. The real-time path has a budget of hundreds of milliseconds per stage.
- **Failure semantics.** n8n retries and resumes workflows, which is right for business automation. In a live conversation, a late answer is a wrong answer.
- **Safety boundary.** The approval gate and audit log must be code we test and version, not visual workflows that can be edited at runtime. Keeping n8n off the path means a misconfigured workflow can never make Wakeel speak.
- **Data minimization.** n8n sees meeting metadata and post-meeting outputs, not the live audio stream.

## Consequences
- STT, gate and TTS are plain services with tests and latency budgets. The eval harness (`eval/`) measures WER and latency from Phase 0 onward.
- Integrations get a webhook contract (`integrations/`, Phase 5). If n8n is down, meetings still work and only automation is delayed.
- One shared GPU model caps concurrency at two streams on the 12 GB dev GPU. Revisit before going past two meetings.
