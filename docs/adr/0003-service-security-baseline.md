# ADR 0003: Security baseline for the STT service

- **Status:** Accepted
- **Date:** 2026-12-05

## Context
An independent assessment of the Phase 0 service found that anyone who could reach the port could open a stream, choose its id, exhaust the server, and read stream diagnostics from `/health`. The proposal commits to authenticated, origin-restricted, encrypted, capped connections, and to identity coming from the session and never from the client.

## Decisions
1. **Signed short-lived tokens.** HMAC-SHA256, stdlib only (`stt/auth.py`). A token binds the client id, a scope (`stream` or `diag`), a server-issued stream id and an expiry (5 minutes by default). The BFF mints tokens; the service only verifies, and fails closed (no secret, short secret, bad signature, wrong scope, expired).
2. **Identity and stream id come from the token.** A client may send `speaker_id` or `stream_id` only to be checked against it; a mismatch is rejected. A stream id already active is rejected, and admission registers the stream in the same synchronous step as the check, so two connections can never both pass it.
3. **Origin allow-list.** A request carrying an `Origin` header must match `STT_ALLOWED_ORIGINS`; the default is empty, so no browser origin is allowed until configured. Non-browser clients send no `Origin` and rely on the token.
4. **TLS-ready.** `STT_TLS_CERT` and `STT_TLS_KEY` go straight to uvicorn. Plaintext on a non-loopback address is refused unless `STT_ALLOW_INSECURE=1` (behind a TLS-terminating proxy).
5. **Capacity.** `STT_MAX_CONNECTIONS` (25), `STT_MAX_PER_CLIENT` (4) and `STT_IDLE_TIMEOUT_S` (30). Rejections happen before the WebSocket is accepted, so a rejected client never reaches the engine; disconnects release the registry entry and close the engine's stream.
6. **Bounded memory.** `STT_MAX_FRAME_BYTES` (1 MiB) is enforced by the listener and again per frame; `STT_MAX_BACKLOG_S` (60 s of audio queued ahead of the engine) closes a stream whose engine has stalled. Both close with 1009 and free the stream.
7. **Public health reveals nothing.** `/health` returns `{"status": "ok"}`. Engine and per-stream diagnostics are at `/internal/diagnostics` and need a `diag` token.
8. **Tests first.** Each finding has a commit with failing tests before the commit that fixes it ([acceptance](../ACCEPTANCE.md)).

## Consequences
- Operators set `STT_AUTH_SECRET` (at least 32 characters) before the service will start.
- The in-memory registry means caps are per process; running several workers needs a shared limiter.
- Rejected handshakes are logged with the reason and client address, never with the token.
