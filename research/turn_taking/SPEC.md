# Turn-taking predictor: data collection spec (Phase 0)

**Goal:** predict that the current speaker is about to finish, so Wakeel can prepare a reply (still gated) before the VAD's 500 ms of endpointing silence is over. It is only adopted if it beats the VAD baseline in `eval/` (CLAUDE.md, phase 6).

**Scope now:** protocol, automatic labels, a label-correction CLI and the planned features. **No training and no feature-extraction code** until consented data exists.

**Rule 6 applies:** prosody and video are used *only* to time turn ends. Nothing infers emotion, deception or identity, and no output may be repurposed for that.

## 1. Consent-first recording protocol
1. **Before recording:** every participant reads `compliance/participant-recording-notice.md` (research variant) and signs consent. The consent covers audio and video separately, the research purpose, retention and withdrawal.
2. **Consent record:** written to `consent.json` in the session folder before any file is created. `auto_label` refuses to run if any track lacks consent.
   ```json
   {"session": "session_001", "date": "2026-12-15",
    "participants": {"alice": {"recording": true, "video": true, "withdrawn": false}}}
   ```
3. **Capture:** one **separate audio track and one separate video track per participant**. That means one microphone (headset preferred) and one camera per person, or the platform's per-participant streams. Each track is 16 kHz mono WAV, with video at ≥25 fps. All tracks share one clock: start/stop markers plus a clap at the start for alignment.
4. **Sessions:** 2–4 people, 20–40 min, natural meetings in AR/FR/EN, with code-switching welcome. Record the language and *declared* dialect per participant (never inferred, see ADR 0002).
5. **Storage:** `research/turn_taking/data/<session>/` (gitignored), encrypted disk, EU only.
6. **Withdrawal:** setting `withdrawn: true` means deleting that participant's tracks and every label and feature derived from them.

```
data/session_001/
  consent.json
  tracks/alice.wav   tracks/bob.wav          # audio, one per participant
  video/alice.mp4    video/bob.mp4           # video, one per participant
  labels.csv                                 # auto_label output, corrected by label_cli
```

## 2. Automatic end-of-turn labels (`auto_label.py`)
- **Speech detection:** Silero VAD with the same segmenter as STT, but with 200 ms of silence, so every pause becomes a candidate.
- **Turn end:** speaker A's speech end is a turn end when the floor passes to someone else, meaning either:
  - another speaker's next onset comes before A resumes (`gap_s` = time between them), or
  - another speaker is already talking at that moment (overlap takeover, `gap_s = 0`), or
  - nobody speaks again.
- **Hold:** if A resumes first, the pause is a *hold*, not a turn end.
- **Backchannels:** another speaker's bursts shorter than 0.8 s ("mm-hm", "oui", "آه") don't take the floor.
- **Output:** `labels.csv` with columns `speaker, t_end_s, next_speaker, gap_s, source=auto, status=unreviewed`.

## 3. Label correction (`label_cli.py`)
A terminal loop over unreviewed labels:
- **accept**;
- **shift** by ± ms;
- **delete** (a false turn end);
- **add** a missed one (`+ <speaker> <seconds>`);
- **play** the mixed tracks from 3 s before to 1 s after the label.

It saves after every change. Corrected labels carry `status=corrected|accepted` and `source=auto|manual`, so auto-label precision and recall can be measured against them.

## 4. Planned features (not implemented)
| Stream | Feature | Window |
|---|---|---|
| Video, per speaker | **frozen V-JEPA 2.1** encoder embeddings (mean-pooled patch tokens) | sliding **2 s** window, 100 ms stride |
| Audio, per speaker | **pitch (F0)** contour and voicing, **energy** (RMS, dB) | same 2 s window, 10 ms frames, summarised + last-500 ms slope |
| Both | VAD probability, time since own speech onset, time since other's last speech | same |

The encoder stays frozen; only a small head is trained later. Windows end at time `t` and use only past context (causal), as live inference requires.

## 5. Target
For a window ending at time `t`: **`y = 1` if a turn end (corrected label) falls in `(t, t + 500 ms]`**, else 0. This is implemented and tested in `auto_label.targets()`.

**Planned evaluation:** PR-AUC, plus latency gained versus the VAD-silence baseline at a fixed false-trigger rate. Splits are by session, never by window, so no speaker or session leaks between train and test.
