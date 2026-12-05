"""An evidence bundle must verify, and any edit to its numbers or text must be caught."""

import json
from datetime import UTC, datetime

from eval.evidence.bundle import verify_bundle, write_bundle
from eval.run import FileResult


class FakeEngine:
    name, model = "fake", "fake/model"

    def __init__(self):
        self.segmenter_cfg = None


def make_bundle(tmp_path):
    (tmp_path / "a.wav").write_bytes(b"audio-a")
    (tmp_path / "b.wav").write_bytes(b"audio-b")
    manifest = tmp_path / "manifest.jsonl"
    items = [
        {
            "audio": "a.wav",
            "reference": "hello world",
            "language": "en",
            "tier": "public-benchmark",
        },
        {
            "audio": "b.wav",
            "reference": "مرحبا بالعالم",
            "language": "ar",
            "tier": "public-benchmark",
        },
    ]
    manifest.write_text("".join(json.dumps(i, ensure_ascii=False) + "\n" for i in items), "utf-8")
    hyps = ["hello word", "مرحبا بالعالم"]
    results = [
        FileResult(i["audio"], i["language"], None, i["tier"], i["reference"], h, 0, 0, 0, 0)
        for i, h in zip(items, hyps, strict=True)
    ]
    now = datetime.now(UTC)
    return write_bundle(
        tmp_path / "run", engine=FakeEngine(), manifest=manifest, items=items, results=results,
        run_summary=[], args={"fast": True}, started=now, finished=now, gpu={},
    )  # fmt: skip


def test_fresh_bundle_verifies_and_scores_correctly(tmp_path):
    bundle = make_bundle(tmp_path)
    assert verify_bundle(bundle, audio_root=tmp_path) == []
    rows = {r["group"]: r for r in json.loads((bundle / "run.json").read_text("utf-8"))["summary"]}
    assert rows["en"]["wer"] == 0.5  # "word" for "world": 1 of 2 words
    assert rows["ar"]["wer"] == 0.0
    assert rows["ALL"]["ref_words"] == 4


def test_edited_hypothesis_is_caught(tmp_path):
    bundle = make_bundle(tmp_path)
    f = bundle / "utterances.jsonl"
    f.write_text(f.read_text("utf-8").replace("hello word", "hello world"), "utf-8")
    assert any("hash" in p for p in verify_bundle(bundle))


def test_edited_summary_is_caught(tmp_path):
    bundle = make_bundle(tmp_path)
    run = json.loads((bundle / "run.json").read_text("utf-8"))
    run["summary"][0]["wer"] = 0.01
    (bundle / "run.json").write_text(json.dumps(run), "utf-8")
    assert any("summary" in p for p in verify_bundle(bundle))


def test_changed_audio_is_caught(tmp_path):
    bundle = make_bundle(tmp_path)
    (tmp_path / "a.wav").write_bytes(b"different")
    assert any("a.wav" in p for p in verify_bundle(bundle, audio_root=tmp_path))
