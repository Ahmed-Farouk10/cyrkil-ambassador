# Performance and quality claims

Every number we state about Wakeel, with where the proof lives. A claim is **verified** only if a committed artifact lets someone re-derive it; otherwise it is **unverified**, however sure we are of it.

- **Evidence bundles** live in [`eval/evidence/runs/`](../eval/evidence/runs/). Each holds `utterances.jsonl` (reference, hypothesis, normalized forms, WER and CER per utterance) and `run.json` (command, config, git commit, package versions, model file hashes, hardware, dataset revision and audio hashes, summary).
- **Check a bundle:** `uv run python -m eval.evidence.bundle verify eval/evidence/runs/<run> --audio-root eval/data/public/fleurs` recomputes every score from the stored text and re-hashes the audio.
- **Regenerate one:** [`eval/evidence/reproduce.sh`](../eval/evidence/reproduce.sh). Whisper on a GPU is not bit-exact between runs (beam search, int8), so expect the same figures to within a few hundredths of a point.
- Last reviewed: 2026-12-05.

## Verified

| # | Claim | Where it's stated | Evidence |
|---|---|---|---|
| V1 | Whisper large-v3-turbo (int8) scores **6.9 %** WER overall on FLEURS test (520 clips, 11,778 reference words): Arabic read-MSA **10.5 %**, French **6.2 %**, English **5.0 %** (CER 2.5 % overall) | README | [`whisper-fleurs-fast-20261205`](../eval/evidence/runs/whisper-fleurs-fast-20261205/) |
| V2 | The subset is 166 Arabic, 171 French and 183 English clips, about 30 minutes each, seed 13, from a pinned FLEURS revision | README | same bundle (`run.json` → `dataset`); `eval/public.py` regenerates an identical manifest |
| V3 | Two concurrent streams share one GPU model with a peak of **1.7 GB** GPU memory, model load included (the run uses `--concurrency 2`) | README | same bundle (`run.json` → `gpu_memory`). Replaces an earlier "1.3 GB" that has no record |
| V4 | Endpointing waits **500 ms** of silence by default | README | `stt/segmenter.py` (`min_silence_ms = 500`); `.env.example` |
| V5 | The test suite passes, no GPU needed (CI runs it on every push) | README badge | `uv run python -m pytest -q`; CI workflow `.github/workflows/ci.yml` |
| V6 | LocalAgreement-2 never retracts a word it has marked stable; hallucination guards drop the listed Arabic/French/English artefacts (tested at code-point level); intake never drops audio | README | `tests/test_agreement.py`, `tests/test_hallucination.py`, `tests/test_arabic_blocklist_codepoints.py`, `tests/test_intake_and_lag.py` |
| V7 | WebSocket access needs a signed token and an allowed origin; stream ids are server-issued and unique; identity comes from the token; connections are capped (26th rejected at 25) with idle timeout and clean-up; `/health` returns only `{status}` | README, [ADR 0003](adr/0003-service-security-baseline.md) | `tests/test_server_security.py`; each finding has a failing-test commit before its fix ([acceptance](ACCEPTANCE.md)) |

## Unverified

These come from runs or observations that left **no committed record** (results files were local and gitignored, without hashes or hardware info). They may well be right; they are not proven. Re-running them through `reproduce.sh` (and, for Voxtral, recording the serving host's model hashes) would verify them.

| # | Claim | Where it's stated | Why unverified / what would verify it |
|---|---|---|---|
| U1 | Live microphone test: right language on every sentence, **750–950 ms** from end of speech to final text | README | One manual session; the console output was never saved. Verify: `MODE=timed` run plus a recorded mic session |
| U2 | Voxtral Realtime FP8: **10.8 %** WER overall | README | Local results file only, no hashes, no hardware record, and the model runs on a WSL server this host can't hash. Verify: `ENGINE=voxtral eval/evidence/reproduce.sh` with the vLLM server up |
| U3 | Voxtral **0 % flicker** (append-only) and **718 ms p50** end-of-speech to text | README | Same as U2, and needs the timed (paced) mode: `MODE=timed` (about 90 min) |
| U4 | The first latency reading of **297 ms** was a measurement bug, and the first Voxtral flicker of **22–46 %** was our sub-word bug | README | Historical; the pre-fix runs were not kept. The fixes are covered by tests, the old numbers are not reproducible |
| U5 | Voxtral sessions are capped at about **4 minutes** on the 12 GB laptop | README | Derived from `--max-model-len 3072` in `stt/engines/voxtral_wsl.sh`; never timed |
| U6 | Voxtral's model card asks for **16 GB** GPU memory | README | Third-party statement; not checked against the card here |

## Not claims

The delivery stages, their durations and the dialect and code-switching expectations are plans, not measurements. Dialectal Arabic and code-switching have **no** public-benchmark number: FLEURS is read speech, and `ar_eg` is read Modern Standard Arabic, not Egyptian dialect. Hosted models (for example OpenAI's gpt-live-transcribe) are mentioned only as candidates to evaluate; no figure of theirs is quoted or relied on here.
