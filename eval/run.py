"""Bake-off: run an engine over a manifest, report WER / flicker / latency per language.

uv run python -m eval.run eval/data/manifest.jsonl --engine whisper
uv run python -m eval.run eval/data/manifest.jsonl --engine voxtral --concurrency 2

Manifest: one JSON object per line
  {"audio": "clips/ar_001.wav", "reference": "...", "language": "ar|fr|en|mixed",
   "dialect": "egyptian" (optional), "tier": "cyrkil-recorded|public-benchmark|synthetic"}
Tiers are reported separately and never pooled; "synthetic" rows are marked NOT VALID.
Older manifests with "synthetic": true are read as tier "synthetic".
Paths are relative to the manifest. Audio is paced in real time unless --fast (WER only:
latency numbers from --fast runs are meaningless and are not reported).
"""

import argparse
import asyncio
import json
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from capture.audio import load_file, paced
from eval.evidence.bundle import write_bundle
from eval.evidence.collect import GpuSampler
from eval.metrics import flicker_counts, p50_p95, wer_counts

SYNTHETIC = "SYNTHETIC — NOT VALID"
TIERS = ("cyrkil-recorded", "public-benchmark", "synthetic")


def tier_of(item: dict) -> str:
    tier = item.get("tier") or ("synthetic" if item.get("synthetic") else None)
    if tier not in TIERS:
        raise ValueError(f"{item.get('audio')}: tier must be one of {TIERS}, got {tier!r}")
    return tier


@dataclass
class FileResult:
    audio: str
    language: str
    dialect: str | None
    tier: str
    reference: str
    hypothesis: str
    edits: int
    ref_words: int
    retracted: int
    final_words: int
    endpointing_ms: list[float] = field(default_factory=list)
    compute_ms: list[float] = field(default_factory=list)
    latency_ms: list[float] = field(default_factory=list)
    detected: list[str] = field(default_factory=list)  # per-segment detected language
    dropped: int = 0
    lag_events: int = 0


def score(item: dict, events: list) -> FileResult:
    committed = [e for e in events if e.type == "segment_committed"]
    hyp = " ".join(c.text for c in committed if c.text)
    edits, n = wer_counts(item["reference"], hyp)
    history: dict[int, list[str]] = defaultdict(list)
    for e in events:
        if e.type == "segment_partial":
            history[e.seq].append(e.stable_text)
    retracted = final_words = 0
    for c in committed:
        r, f = flicker_counts(history[c.seq], c.text)
        retracted, final_words = retracted + r, final_words + f
    timed = [c for c in committed if c.latency_ms is not None]
    return FileResult(
        audio=item["audio"],
        language=item["language"],
        dialect=item.get("dialect"),
        tier=tier_of(item),
        reference=item["reference"],
        hypothesis=hyp,
        edits=edits,
        ref_words=n,
        retracted=retracted,
        final_words=final_words,
        endpointing_ms=[c.endpointing_ms for c in timed],
        compute_ms=[c.compute_ms for c in timed],
        latency_ms=[c.latency_ms for c in timed],
        detected=[c.language for c in committed if c.language],
        dropped=sum(len(c.dropped) for c in committed),
        lag_events=sum(1 for e in events if e.type == "stream_lagging" and e.lagging),
    )


def summarize(results: list[FileResult], timed: bool = True) -> list[dict]:
    """One row per (tier, language, dialect), plus an ALL row per tier. Tiers never pool."""
    groups: dict[tuple[str, str], list[FileResult]] = defaultdict(list)
    for r in results:
        groups[(r.tier, r.language + (f"/{r.dialect}" if r.dialect else ""))].append(r)
        groups[(r.tier, "ALL")].append(r)
    rows = []
    for tier, key in sorted(groups, key=lambda k: (TIERS.index(k[0]), k[1] == "ALL", k[1])):
        rs = groups[(tier, key)]
        words = sum(r.ref_words for r in rs)
        final = sum(r.final_words for r in rs)
        row = {
            "tier": tier,
            "group": key,
            "files": len(rs),
            "ref_words": words,
            "wer": sum(r.edits for r in rs) / words if words else None,
            # without real-time pacing, partials rarely fire: flicker would read a false 0%
            "flicker": sum(r.retracted for r in rs) / final if final and timed else None,
            "dropped": sum(r.dropped for r in rs),
            "lag_events": sum(r.lag_events for r in rs),
        }
        if timed:
            for name in ("endpointing_ms", "compute_ms", "latency_ms"):
                vals = [v for r in rs for v in getattr(r, name)]
                row[name] = dict(zip(("p50", "p95"), p50_p95(vals), strict=True))
        if key.startswith("mixed") or key == "ALL":
            row["detected_languages"] = dict(Counter(d for r in rs for d in r.detected))
        rows.append(row)
    return rows


def render(rows: list[dict], engine: str, timed: bool) -> str:
    def f(v, pct=False):
        return "-" if v is None else (f"{v:.1%}" if pct else f"{v:.0f}")

    lines = [f"engine: {engine}"]
    head = f"{'group':<18}{'files':>6}{'words':>7}{'WER':>8}{'flicker':>9}{'drop':>6}"
    if timed:
        head += f"{'endpt p50/p95':>16}{'compute p50/p95':>18}{'total p50/p95':>16}"
    tier = None
    for r in rows:
        if r["tier"] != tier:
            tier = r["tier"]
            label = f"{tier}  [{SYNTHETIC}]" if tier == "synthetic" else tier
            lines += ["", f"== {label}", head]
        line = (
            f"{r['group']:<18}{r['files']:>6}{r['ref_words']:>7}{f(r['wer'], True):>8}"
            f"{f(r['flicker'], True):>9}{r['dropped']:>6}"
        )
        if timed:
            for name, w in (("endpointing_ms", 16), ("compute_ms", 18), ("latency_ms", 16)):
                q = r[name]
                line += f"{f(q['p50']) + '/' + f(q['p95']):>{w}}"
        lines.append(line)
        if r.get("detected_languages") and r["group"].startswith("mixed"):
            lines.append(f"{'':<18}detected: {r['detected_languages']}")
    return "\n".join(lines)


def make_engine(name: str):
    if name == "whisper":
        from stt.server import engine_from_env

        return engine_from_env()
    if name == "voxtral":
        import os

        from stt.engines.voxtral import VoxtralEngine

        return VoxtralEngine(url=os.environ.get("VOXTRAL_URL", "ws://127.0.0.1:8011/v1/realtime"))
    raise SystemExit(f"unknown engine {name}")


def read_manifest(manifest: Path) -> list[dict]:
    return [json.loads(line) for line in manifest.read_text("utf-8").splitlines() if line.strip()]


async def run(manifest: Path, engine, fast: bool, concurrency: int) -> list[FileResult]:
    items = read_manifest(manifest)
    if hasattr(engine, "warmup"):
        await asyncio.to_thread(engine.warmup)
    gate = asyncio.Semaphore(concurrency)

    async def one(i: int, item: dict) -> FileResult:
        async with gate:  # decode inside the gate: only `concurrency` clips in memory at once
            audio = load_file(str(manifest.parent / item["audio"]))

            async def stamped():
                async for chunk in paced(audio, realtime=not fast):
                    yield chunk, time.monotonic(), 0.0

            events = [e async for e in engine.stream_transcribe(stamped(), f"f{i}", f"f{i}")]
        return score(item, events)

    return await asyncio.gather(*(one(i, it) for i, it in enumerate(items)))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("manifest", type=Path)
    p.add_argument("--engine", choices=["whisper", "voxtral"], default="whisper")
    p.add_argument("--fast", action="store_true", help="no real-time pacing; WER only")
    p.add_argument("--concurrency", type=int, default=1, help="streams at once (2 = live load)")
    p.add_argument("--out", type=Path, help="write JSON results here")
    p.add_argument(
        "--evidence",
        type=Path,
        metavar="DIR",
        help="write an evidence bundle here (see eval/evidence/bundle.py)",
    )
    a = p.parse_args()

    engine = make_engine(a.engine)
    started = datetime.now(UTC)
    with GpuSampler() as gpu:
        results = asyncio.run(run(a.manifest, engine, a.fast, a.concurrency))
    finished = datetime.now(UTC)
    rows = summarize(results, timed=not a.fast)
    print(render(rows, a.engine, timed=not a.fast))
    if a.evidence:
        write_bundle(
            a.evidence,
            engine=engine,
            manifest=a.manifest,
            items=read_manifest(a.manifest),
            results=results,
            run_summary=rows,
            args={"fast": a.fast, "concurrency": a.concurrency, "paced_realtime": not a.fast},
            started=started,
            finished=finished,
            gpu=gpu.result(),
        )
        print(f"evidence: {a.evidence}")
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(
            json.dumps(
                {
                    "engine": a.engine,
                    "fast": a.fast,
                    "concurrency": a.concurrency,
                    "rows": rows,
                    "files": [asdict(r) for r in results],
                },
                ensure_ascii=False,
                indent=1,
            ),
            "utf-8",
        )


if __name__ == "__main__":
    main()
