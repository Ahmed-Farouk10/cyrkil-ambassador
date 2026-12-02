import json

import numpy as np
import pytest

from research.turn_taking.auto_label import check_consent, targets, turn_ends
from research.turn_taking.label_cli import apply


def ends(tracks):
    return [(r["speaker"], r["t_end_s"], r["next_speaker"]) for r in turn_ends(tracks)]


def test_pause_inside_a_turn_is_a_hold_not_a_turn_end():
    tracks = {"a": [(0.0, 2.0), (2.6, 4.0)], "b": [(4.5, 6.0)]}
    assert ends(tracks) == [("a", 4.0, "b"), ("b", 6.0, "")]


def test_backchannel_does_not_take_the_floor():
    # b's 0.3 s "mm-hm" during a's pause is ignored; a keeps the turn
    tracks = {"a": [(0.0, 2.0), (2.8, 4.0)], "b": [(2.2, 2.5), (4.4, 6.0)]}
    labels = ends(tracks)
    assert ("a", 2.0, "b") not in labels and ("a", 4.0, "b") in labels


def test_overlap_takeover_is_a_turn_end_with_zero_gap():
    (first, *_) = turn_ends({"a": [(0.0, 3.0)], "b": [(2.5, 5.0)]})
    assert (first["speaker"], first["next_speaker"], first["gap_s"]) == ("a", "b", 0.0)


def test_target_is_turn_end_within_500ms():
    t = np.array([0.0, 0.5, 1.0, 1.49, 1.5, 2.0])
    assert targets(t, [1.5]).tolist() == [0, 0, 1, 1, 0, 0]  # (t, t+0.5] excludes t itself


def test_labeler_refuses_without_everyones_consent(tmp_path):
    (tmp_path / "consent.json").write_text(
        json.dumps({"participants": {"alice": {"recording": True}, "bob": {"recording": False}}})
    )
    check_consent(tmp_path, ["alice"])
    with pytest.raises(SystemExit, match="bob"):
        check_consent(tmp_path, ["alice", "bob"])


def test_cli_commands():
    rows = [dict(speaker="a", t_end_s="1.000", status="unreviewed")]
    assert apply(rows, 0, "s -120") == 0 and rows[0]["t_end_s"] == "0.880"
    assert apply(rows, 0, "a") == 1 and rows[0]["status"] == "accepted"
    apply(rows, 1, "+ b 2.5")
    assert rows[1]["source"] == "manual"
    apply(rows, 0, "d")
    assert len(rows) == 1
