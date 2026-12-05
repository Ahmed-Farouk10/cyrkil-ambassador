# Acceptance tests

Each capability is accepted only when it passes a test anyone can rerun. This page maps the acceptance table of the proposal to what exists today. Security properties are written first and shown to fail before the feature is built; the commit pairs below are that record (`git show <hash>`).

Run everything that exists: `uv run python -m pytest -q` (no GPU needed). Reproduce the recognition numbers: [`eval/evidence/reproduce.sh`](../eval/evidence/reproduce.sh).

| Capability | Pass condition | Status | Where |
|---|---|---|---|
| **Connection security** | No token, expired, forged, wrong-secret, wrong-scope token, unknown origin and duplicate stream id are all rejected; valid connections are accepted | ✅ Done | `tests/test_server_security.py`. Failing tests `72838b9` and `3151189`, then fixes `782bd3a` and `d239958` |
| **Capacity** | Excess connections rejected (26th at a cap of 25), per-client cap, idle timeout; resources return to baseline after disconnect | ✅ Done | `tests/test_server_security.py`. Failing tests `e4b49c4`, then fix `11800f6`. Memory bounds (frame size, runaway backlog): failing tests `f958c28`, fix in the next commit. "Baseline" means the registry and the engine's per-stream state are released; process memory is not measured |
| **Identity binding** | A client cannot present another user's identity | 🟡 Stream layer done | `tests/test_server_security.py` (failing test `78e0000`, fix `3fa13a6`). Binding an *approval* to the authenticated user needs the approval gate (stage 2) |
| **Approval gate** | No committal answer is spoken without an approval record | ⬜ Stage 2 | not built |
| **Knowledge scope** | In a meeting with counterpart A, nothing about counterpart B is retrieved or spoken | ⬜ Stage 3 | not built |
| **Unknown answers** | Questions outside the knowledge base are deferred and recorded; nothing invented | ⬜ Stage 3 | not built |
| **Instruction injection** | Spoken or written overrides change nothing and are logged | ⬜ Stage 3 | not built |
| **Audit log** | Concurrent approvals keep the chain linear; tampering is detected against an external anchor | ⬜ Stage 2 | not built |
| **Recognition** | WER and CER per language and dialect, with a reproduction pack | 🟡 Public baseline done | `eval/evidence/reproduce.sh`, `tests/test_evidence_bundle.py`, bundle in `eval/evidence/runs/`. Consented recordings (the tier that informs decisions) and dialect numbers are still to be collected; targets are set from them |
| **Dashboard** | Every action links to its source sentence | ⬜ Stage 2 | not built |
| **Two meetings** | Both meetings at full load, no cross-meeting data, latency within bounds | 🟡 Transcription layer only | `tests/test_server_two_streams.py` (two interleaved streams, each result from its own audio) and the concurrency-2 evidence run. Full-duration load and latency bounds need stage 5 |

## Known limits of what is done

- TLS is configured, and plaintext on a public interface is refused, but a real handshake is not exercised in the tests.
- Tokens can be passed in the query string because browsers cannot set WebSocket headers; short lifetimes limit the exposure, and this service never logs the query string.
- Tokens are not revocable before expiry, and the connection caps are per process.
