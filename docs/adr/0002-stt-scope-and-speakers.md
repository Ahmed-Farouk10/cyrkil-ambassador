# ADR 0002: Multi-engine STT is gated on bake-off data; speaker = track

- **Status:** Accepted (Phase 0)
- **Date:** 2026-12-02

## Context
The full multi-engine STT design covers Whisper + Voxtral, adaptive routing (Thompson sampling), diarization with online clustering, HMM/CUSUM stability, ROVER, an EDF GPU scheduler and offline policy evaluation. Most of it pays off only if the engines actually win in different contexts, and that hasn't been measured yet.

## Decisions
1. **Build in two steps, then decide with numbers.**
   - Step 1: the engine interface, Whisper (VAD + LocalAgreement-2 partials) and Voxtral Realtime.
   - Step 2: the bake-off in `eval/`: WER per language/dialect including mixed-language segments, latency p50/p95 and flicker rate.
   - Routing, speakers, HMM/CUSUM, ROVER, scheduler and TS/OPE each come back as a proposal with the bake-off result that justifies them, or are dropped.
2. **Voxtral runs on vLLM in WSL2, for the bake-off only.**
   - Voxtral Mini 4B Realtime is ~9 GB BF16, and vLLM is Linux only. On the 12 GB dev GPU only one engine is loaded at a time.
   - Running both engines live at once waits for bigger hardware (EU region).
3. **Routing uses language + declared dialect, never inferred accent.**
   - Dialect comes from the meeting briefing or the operator. No accent classifier runs on participants: accent can be a proxy for ethnic origin (GDPR Art. 9).
   - Eval still reports WER per dialect from labelled data.
4. **Speaker = participant track.**
   - Every event carries `speaker_id`, which is the track id today. Evaluation data is recorded per participant.
   - Diarization is a later fallback behind the same `speaker_id` contract, for platforms that only give mixed audio and for several people sharing one room microphone.
   - The platform is chosen in Phase 1.
5. **Speaker embeddings, if ever used, live only within one meeting** and are deleted at its end. Recognizing people across meetings is out of scope until there is opt-in consent and DPO approval.

## Consequences
- The STT service is one WebSocket per track: a signed token (carrying the server-issued `stream_id`), `speaker_id`, int16 PCM in, typed events out (`stt/events.py`, schema v1).
- Latency is anchored on audio *arrival* time, stamped on receipt, so a busy engine can't hide its own lag.
- Redis Streams and event sourcing wait until something consumes the events (Phase 1).
