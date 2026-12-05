"""Write and verify an evidence bundle.

A bundle is a directory:
  utterances.jsonl   one line per utterance: raw and normalized reference/hypothesis, WER, CER
  run.json           config, versions, model + dataset hashes, hardware, summary
Anyone can re-derive every number from utterances.jsonl alone:

  uv run python -m eval.evidence.bundle verify eval/evidence/runs/<run>
"""

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from dataclasses import asdict, is_dataclass
from datetime import datetime
from pathlib import Path

from eval.evidence import collect
from eval.metrics import cer_counts, wer_counts
from stt.text import normalize

SCHEMA = 1
ROOT = Path(__file__).resolve().parents[2]


def utterance_record(item: dict, result, audio_sha256: str) -> dict:
    w_edits, w_n = wer_counts(item["reference"], result.hypothesis)
    c_edits, c_n = cer_counts(item["reference"], result.hypothesis)
    return {
        "id": item["audio"],
        "source": item.get("source"),
        "language": result.language,
        "dialect": result.dialect,
        "tier": result.tier,
        "audio_sha256": audio_sha256,
        "reference_raw": item["reference"],
        "hypothesis_raw": result.hypothesis,
        "reference_norm": normalize(item["reference"]),
        "hypothesis_norm": normalize(result.hypothesis),
        "ref_words": w_n,
        "word_edits": w_edits,
        "wer": w_edits / w_n if w_n else None,
        "ref_chars": c_n,
        "char_edits": c_edits,
        "cer": c_edits / c_n if c_n else None,
        "detected_languages": result.detected,
        "dropped": result.dropped,
        "lag_events": result.lag_events,
        "endpointing_ms": result.endpointing_ms,
        "compute_ms": result.compute_ms,
        "latency_ms": result.latency_ms,
    }


def summarize_records(records: list[dict]) -> list[dict]:
    """Corpus WER/CER per (tier, group) and per tier overall. Tiers are never pooled."""
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in records:
        group = r["language"] + (f"/{r['dialect']}" if r["dialect"] else "")
        groups[(r["tier"], group)].append(r)
        groups[(r["tier"], "ALL")].append(r)
    rows = []
    for (tier, group), rs in sorted(
        groups.items(), key=lambda kv: (kv[0][0], kv[0][1] == "ALL", kv[0][1])
    ):
        words, chars = sum(r["ref_words"] for r in rs), sum(r["ref_chars"] for r in rs)
        rows.append(
            {
                "tier": tier,
                "group": group,
                "utterances": len(rs),
                "ref_words": words,
                "wer": sum(r["word_edits"] for r in rs) / words if words else None,
                "ref_chars": chars,
                "cer": sum(r["char_edits"] for r in rs) / chars if chars else None,
            }
        )
    return rows


def _config(engine) -> dict:
    def plain(v):
        return asdict(v) if is_dataclass(v) else v

    return {
        k: plain(v)
        for k, v in vars(engine).items()
        if not k.startswith("_") and k not in {"errors", "lag_events"}
    }


def write_bundle(
    out: Path,
    *,
    engine,
    manifest: Path,
    items: list[dict],
    results: list,
    run_summary: list[dict],
    args: dict,
    started: datetime,
    finished: datetime,
    gpu: dict,
) -> Path:
    data = collect.dataset_files(manifest, items)
    audio_sha = data.pop("audio_sha256")
    records = [
        utterance_record(it, r, audio_sha[it["audio"]])
        for it, r in zip(items, results, strict=True)
    ]
    out.mkdir(parents=True, exist_ok=True)
    body = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
    (out / "utterances.jsonl").write_text(body, "utf-8", newline="\n")
    run = {
        "schema": SCHEMA,
        "run_id": out.name,
        "started_utc": started.isoformat(),
        "finished_utc": finished.isoformat(),
        "wall_s": round((finished - started).total_seconds(), 1),
        "command": sys.argv,
        "run": args,
        "engine": {"name": engine.name, "config": _config(engine)},
        "model": collect.model_files(engine),
        "dataset": data,
        "environment": collect.env_settings(),
        "git": collect.git_state(ROOT),
        "packages": collect.packages(),
        "hardware": collect.hardware(),
        "gpu_memory": gpu,
        "utterances_sha256": hashlib.sha256(body.encode()).hexdigest(),
        "summary": summarize_records(records),
        "run_summary": run_summary,  # the harness's own table, incl. latency and flicker
    }
    (out / "run.json").write_text(
        json.dumps(run, ensure_ascii=False, indent=1) + "\n", "utf-8", newline="\n"
    )
    return out


def verify_bundle(path: Path, audio_root: Path | None = None) -> list[str]:
    """Recompute everything from utterances.jsonl; return the problems found (none = consistent)."""
    problems: list[str] = []
    run = json.loads((path / "run.json").read_text("utf-8"))
    raw = (path / "utterances.jsonl").read_bytes()
    if hashlib.sha256(raw).hexdigest() != run["utterances_sha256"]:
        problems.append("utterances.jsonl does not match the hash recorded in run.json")
    records = [json.loads(line) for line in raw.decode("utf-8").splitlines()]
    for r in records:
        if (
            normalize(r["reference_raw"]) != r["reference_norm"]
            or normalize(r["hypothesis_raw"]) != r["hypothesis_norm"]
        ):
            problems.append(f"{r['id']}: normalized text does not match the raw text")
        if wer_counts(r["reference_raw"], r["hypothesis_raw"]) != (r["word_edits"], r["ref_words"]):
            problems.append(f"{r['id']}: WER counts do not recompute")
        if cer_counts(r["reference_raw"], r["hypothesis_raw"]) != (r["char_edits"], r["ref_chars"]):
            problems.append(f"{r['id']}: CER counts do not recompute")
    if summarize_records(records) != run["summary"]:
        problems.append("summary in run.json does not recompute from utterances.jsonl")
    harness = {(r["tier"], r["group"]): r["wer"] for r in run["run_summary"]}
    for row in run["summary"]:
        h = harness.get((row["tier"], row["group"]))
        if h is not None and abs(h - row["wer"]) > 1e-9:
            problems.append(
                f"{row['tier']}/{row['group']}: harness WER {h} != recomputed {row['wer']}"
            )
    if audio_root is not None:
        for r in records:
            f = audio_root / r["id"]
            if not f.exists():
                problems.append(f"{r['id']}: audio not present, cannot check its sha256")
            elif collect.sha256_file(f) != r["audio_sha256"]:
                problems.append(f"{r['id']}: audio sha256 differs from the one recorded")
    return problems


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("verify", help="recompute a bundle's numbers from its utterances")
    v.add_argument("bundle", type=Path)
    v.add_argument("--audio-root", type=Path, help="also re-hash the audio files found here")
    a = p.parse_args()
    problems = verify_bundle(a.bundle, a.audio_root)
    for line in problems:
        print("FAIL:", line)
    if problems:
        raise SystemExit(1)
    run = json.loads((a.bundle / "run.json").read_text("utf-8"))
    for row in run["summary"]:
        print(
            f"{row['tier']:<18}{row['group']:<14}{row['utterances']:>5} utt"
            f"  WER {row['wer']:.2%}  CER {row['cer']:.2%}"
        )
    print("OK: every number recomputes from utterances.jsonl")


if __name__ == "__main__":
    main()
