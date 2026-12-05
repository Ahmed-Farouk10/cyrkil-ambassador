"""The docs must not point at things that don't exist, and every stated claim carries a status."""

import re
from pathlib import Path

import pytest

from eval.evidence.bundle import verify_bundle

ROOT = Path(__file__).resolve().parents[1]
DOCS = [ROOT / "README.md", *sorted((ROOT / "docs").rglob("*.md")), ROOT / "eval" / "DATASETS.md"]
LINK = re.compile(r"\[[^\]]*\]\(([^)\s]+)\)")
PATH = re.compile(r"`((?:tests|eval|stt|docs|capture|compliance|research)/[\w./-]+\.\w+)`")


def rel(p: Path) -> str:
    return str(p.relative_to(ROOT)).replace("\\", "/")


@pytest.mark.parametrize("doc", DOCS, ids=rel)
def test_relative_links_resolve(doc):
    missing = []
    for target in LINK.findall(doc.read_text("utf-8")):
        if target.startswith(("http://", "https://", "mailto:", "#")):
            continue
        if not (doc.parent / target.split("#")[0]).exists():
            missing.append(target)
    assert not missing, f"{rel(doc)} links to missing paths: {missing}"


@pytest.mark.parametrize("name", ["ACCEPTANCE.md", "CLAIMS.md"])
def test_paths_named_in_acceptance_and_claims_exist(name):
    text = (ROOT / "docs" / name).read_text("utf-8")
    missing = [p for p in PATH.findall(text) if not (ROOT / p).exists()]
    assert not missing, f"{name} names files that don't exist: {missing}"


def test_readme_claims_table_marks_every_row_verified_or_unverified():
    rows = []
    in_table = False
    for line in (ROOT / "README.md").read_text("utf-8").splitlines():
        if line.startswith("| | Result | Evidence |"):
            in_table = True
        elif in_table and line.startswith("|---"):
            continue
        elif in_table and line.startswith("|"):
            rows.append(line)
        elif in_table:
            break
    assert rows, "claims table not found in README"
    unmarked = [r for r in rows if not (r.rstrip().endswith("|") and ("✅" in r or "⚠️" in r))]
    assert not unmarked, f"rows without an evidence status: {unmarked}"


def test_committed_evidence_bundles_verify():
    bundles = sorted((ROOT / "eval" / "evidence" / "runs").glob("*/run.json"))
    assert bundles, "CLAIMS.md cites an evidence bundle, but none is committed"
    for run in bundles:
        assert verify_bundle(run.parent) == [], rel(run.parent)
