"""Review and correct turn-end labels in the terminal.

uv run python -m research.turn_taking.label_cli research/turn_taking/data/session_001

Per label: [a]ccept  [s <ms>] shift (e.g. s -120)  [d]elete  [p]lay around it
           [+ <speaker> <seconds>] add a missed turn end   [q]uit (saves after every change)
"""

import argparse
import csv
from pathlib import Path

FIELDS = ["speaker", "t_end_s", "next_speaker", "gap_s", "source", "status"]


def load(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def save(path: Path, rows: list[dict]) -> None:
    rows.sort(key=lambda r: float(r["t_end_s"]))
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(rows)


def apply(rows: list[dict], i: int, cmd: str) -> int:
    """Apply one command to rows[i]; return the next index to show."""
    parts = cmd.split()
    if not parts or parts[0] == "a":
        rows[i]["status"] = "accepted"
        return i + 1
    if parts[0] == "s":
        rows[i]["t_end_s"] = f"{float(rows[i]['t_end_s']) + float(parts[1]) / 1000:.3f}"
        rows[i]["status"] = "corrected"
        return i
    if parts[0] == "d":
        rows.pop(i)
        return i
    if parts[0] == "+":
        row = dict(speaker=parts[1], t_end_s=f"{float(parts[2]):.3f}", next_speaker="", gap_s="")
        rows.append({**row, "source": "manual", "status": "accepted"})
        return i
    raise ValueError(f"unknown command {cmd!r}")


def play(session: Path, t: float, before: float = 3.0, after: float = 1.0) -> None:
    import numpy as np
    import sounddevice as sd

    from capture.audio import SAMPLE_RATE, load_file

    tracks = [load_file(str(w)) for w in sorted((session / "tracks").glob("*.wav"))]
    a, b = int(max(0, t - before) * SAMPLE_RATE), int((t + after) * SAMPLE_RATE)
    mix = sum(np.pad(x[a:b], (0, max(0, b - a - len(x[a:b])))) for x in tracks)
    sd.play(np.clip(mix, -1, 1), SAMPLE_RATE, blocking=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("session", type=Path)
    a = p.parse_args()
    path = a.session / "labels.csv"
    rows = load(path)
    i = next((k for k, r in enumerate(rows) if r["status"] == "unreviewed"), len(rows))
    print(__doc__)
    while i < len(rows):
        r = rows[i]
        cmd = input(
            f"[{i + 1}/{len(rows)}] {r['speaker']} ends at {float(r['t_end_s']):.2f}s "
            f"-> {r['next_speaker'] or '(none)'} ({r['status']}) > "
        ).strip()
        if cmd == "q":
            break
        if cmd == "p":
            play(a.session, float(r["t_end_s"]))
            continue
        try:
            i = apply(rows, i, cmd)
        except (ValueError, IndexError) as e:
            print(f"  ? {e}")
            continue
        save(path, rows)
    save(path, rows)
    print(f"saved {path}")


if __name__ == "__main__":
    main()
