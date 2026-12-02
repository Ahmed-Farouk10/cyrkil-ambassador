"""Automatic end-of-turn labels from per-participant tracks (VAD + speaker changes).

uv run python -m research.turn_taking.auto_label research/turn_taking/data/session_001

Session layout (see SPEC.md):
  consent.json             {"participants": {"alice": {"recording": true, ...}, ...}}
  tracks/<participant>.wav one audio track per participant
Writes labels.csv next to them. Refuses to run unless every track's participant consented.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

from capture.audio import load_file
from stt.segmenter import FRAME, Segmenter, SegmenterConfig

# Shorter silence than live STT: we want every pause, the labeler decides hold vs. turn end.
LABEL_SEGMENTER = SegmenterConfig(min_silence_ms=200, speech_pad_ms=0, min_speech_ms=150)
BACKCHANNEL_MAX_S = (
    0.8  # another speaker's burst shorter than this ("mm-hm") doesn't take the floor
)
HORIZON_S = 0.5  # target: "turn ends within 500 ms"

Interval = tuple[float, float]  # (speech start, speech end) in seconds


def speech_intervals(audio: np.ndarray, cfg: SegmenterConfig = LABEL_SEGMENTER) -> list[Interval]:
    from stt.vad import StreamingVAD

    vad, seg, out = StreamingVAD(), Segmenter(cfg), []
    n = len(audio) // FRAME * FRAME
    for f in audio[:n].reshape(-1, FRAME):
        if s := seg.push(f, vad(f)):
            out.append((s.start_s, s.speech_end_s))
    if s := seg.flush():
        out.append((s.start_s, s.speech_end_s))
    return out


def turn_ends(tracks: dict[str, list[Interval]]) -> list[dict]:
    """A speaker's speech end is a turn end when the floor passes to someone else (their next
    onset comes first, or they are already talking past that point) or nobody speaks again.
    If the same speaker resumes first, it was a pause inside the turn (a hold)."""
    floor = {
        spk: [iv for iv in ivs if iv[1] - iv[0] >= BACKCHANNEL_MAX_S] for spk, ivs in tracks.items()
    }
    labels = []
    for spk, ivs in tracks.items():
        for _, end in ivs:
            others = [(s, e, o) for o, oi in floor.items() if o != spk for s, e in oi]
            talking = [o for s, e, o in others if s < end < e]
            onsets = [(s, o) for s, _, o in others if s >= end]
            own_next = min((s for s, _ in ivs if s >= end), default=None)
            nxt = min(onsets, default=None)
            if talking:
                labels.append(dict(speaker=spk, t_end_s=end, next_speaker=talking[0], gap_s=0.0))
            elif nxt and (own_next is None or nxt[0] < own_next):
                labels.append(
                    dict(speaker=spk, t_end_s=end, next_speaker=nxt[1], gap_s=nxt[0] - end)
                )
            elif nxt is None and own_next is None:
                labels.append(dict(speaker=spk, t_end_s=end, next_speaker="", gap_s=None))
    return sorted(labels, key=lambda r: r["t_end_s"])


def targets(window_ends_s: np.ndarray, turn_end_times: list[float], horizon_s: float = HORIZON_S):
    """y[i] = 1 if a turn ends in (t_i, t_i + horizon] for the window ending at t_i."""
    ends = np.sort(np.asarray(turn_end_times, dtype=float))
    lo = np.searchsorted(ends, window_ends_s, side="right")  # first end > t
    hi = np.searchsorted(ends, window_ends_s + horizon_s, side="right")  # ends <= t + h
    return (hi > lo).astype(np.int8)


def check_consent(session: Path, participants: list[str]) -> None:
    consent = json.loads((session / "consent.json").read_text("utf-8"))["participants"]
    missing = [p for p in participants if not consent.get(p, {}).get("recording")]
    if missing:
        sys.exit(f"refusing: no recording consent on file for {missing} (consent.json)")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("session", type=Path)
    a = p.parse_args()
    wavs = sorted((a.session / "tracks").glob("*.wav"))
    check_consent(a.session, [w.stem for w in wavs])
    tracks = {w.stem: speech_intervals(load_file(str(w))) for w in wavs}
    rows = turn_ends(tracks)
    out = a.session / "labels.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, ["speaker", "t_end_s", "next_speaker", "gap_s", "source", "status"])
        w.writeheader()
        for r in rows:
            w.writerow({**r, "source": "auto", "status": "unreviewed"})
    print(f"{len(rows)} turn ends from {len(wavs)} tracks -> {out}")


if __name__ == "__main__":
    main()
