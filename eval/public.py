"""Public-benchmark tier: reproducible ~30 min test subsets of permissive public corpora.

uv run python -m eval.public fleurs --minutes 30 --seed 13
-> eval/data/public/fleurs/manifest.jsonl  (tier "public-benchmark"; see eval/DATASETS.md)

Only datasets listed as INCLUDED in eval/DATASETS.md belong here.
"""

import argparse
import csv
import json
import random
import tarfile
from pathlib import Path

from huggingface_hub import hf_hub_download

ROOT = Path(__file__).parent / "data" / "public"
SR = 16_000
# Pinned dataset commit: the same revision, seed and minutes always give the same manifest.
FLEURS_REVISION = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"

# FLEURS config -> (manifest language, dialect label). FLEURS ar_eg is *read MSA* by Egyptian
# speakers (Wikipedia sentences), not Egyptian dialect: label it honestly.
FLEURS = {"ar_eg": ("ar", "msa-read"), "fr_fr": ("fr", None), "en_us": ("en", None)}


def sample_fleurs_rows(rows: list[list[str]], minutes: float, seed: int) -> list[list[str]]:
    """Seeded shuffle, one recording per sentence (FLEURS repeats sentences across speakers),
    until the total reaches `minutes`. Same rows + seed -> same subset."""
    rng = random.Random(seed)  # noqa: S311 - reproducible sampling, not security
    rows = sorted(rows, key=lambda r: r[1])  # file order must not depend on the tsv order
    rng.shuffle(rows)
    picked, seen, total = [], set(), 0.0
    for r in rows:
        if r[0] in seen:
            continue
        seen.add(r[0])
        picked.append(r)
        total += int(r[5]) / SR / 60
        if total >= minutes:
            break
    return picked


def fleurs(minutes: float, seed: int, configs: list[str]) -> Path:
    out = ROOT / "fleurs"
    lines = []
    for cfg in configs:
        tsv = hf_hub_download(
            "google/fleurs", f"data/{cfg}/test.tsv", repo_type="dataset", revision=FLEURS_REVISION
        )
        with open(tsv, encoding="utf-8", newline="") as f:
            rows = list(csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE))
        picked = sample_fleurs_rows(rows, minutes, seed)
        wanted = {r[1] for r in picked}
        dest = out / cfg
        dest.mkdir(parents=True, exist_ok=True)
        if not all((dest / w).exists() for w in wanted):
            tar = hf_hub_download(
                "google/fleurs",
                f"data/{cfg}/audio/test.tar.gz",
                repo_type="dataset",
                revision=FLEURS_REVISION,
            )
            with tarfile.open(tar) as t:
                for m in t:
                    name = Path(m.name).name
                    if m.isfile() and name in wanted:
                        (dest / name).write_bytes(t.extractfile(m).read())
        lang, dialect = FLEURS[cfg]
        for r in picked:
            item = {
                "audio": f"{cfg}/{r[1]}",
                "reference": r[2],  # raw transcription; scoring applies stt.text.normalize
                "language": lang,
                "tier": "public-benchmark",
                "source": f"fleurs/{cfg}/test#{r[0]}",
            }
            if dialect:
                item["dialect"] = dialect
            lines.append(json.dumps(item, ensure_ascii=False))
        secs = sum(int(r[5]) for r in picked) / SR
        print(f"fleurs {cfg}: {len(picked)} clips, {secs / 60:.1f} min (seed {seed})")
    manifest = out / "manifest.jsonl"
    manifest.write_text("\n".join(lines) + "\n", "utf-8")
    meta = {  # read by eval.evidence so every run records exactly what it was scored on
        "dataset": "google/fleurs",
        "revision": FLEURS_REVISION,
        "split": "test",
        "configs": configs,
        "minutes_per_config": minutes,
        "seed": seed,
        "license": "CC-BY-4.0",
    }
    (out / "manifest.meta.json").write_text(json.dumps(meta, indent=1) + "\n", "utf-8")
    return manifest


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("dataset", choices=["fleurs"])
    p.add_argument("--minutes", type=float, default=30)
    p.add_argument("--seed", type=int, default=13)
    p.add_argument("--configs", nargs="+", default=list(FLEURS))
    a = p.parse_args()
    print(f"manifest: {fleurs(a.minutes, a.seed, a.configs)}")


if __name__ == "__main__":
    main()
