"""``mutate_rerun``: re-measure a catalogue cell's mutation entry after an edit that
should change only its digest (2026-11-28, comment edits to measured sources; a one-off
script then, a module since 2026-11-29). Written only when counts and survivors are the
same; the hand-written fields are kept."""

from __future__ import annotations

import json

from agentsparse.harness.lib import catalogue, mutate_lib, mutate_rerun

OLD = {"module": "m", "point": {"W": 4}, "sampled": 10, "killed": 9, "survived": 1,
       "invalid": 0, "survivors": ["line 3: + -> -"], "engine": "e", "seed": 1,
       "design": "old-digest", "argued": {"line 3": "equivalent"}, "note": "hand",
       "rerun": "first"}


def _new(**kw):
    new = {k: v for k, v in OLD.items() if k in mutate_rerun.SAME}
    return {**new, "design": "new-digest", **kw}


def test_the_same_result_keeps_the_hand_written_fields():
    merged, moved = mutate_rerun.merge(OLD, _new(), "comment edit")
    assert moved == [] and merged["design"] == "new-digest"
    assert merged["argued"] == OLD["argued"] and merged["note"] == "hand"
    assert merged["rerun"] == "first; comment edit" and list(merged) == list(OLD)


def test_a_field_the_old_entry_lacks_is_moved():
    old = {k: v for k, v in OLD.items() if k != "invalid"}
    merged, moved = mutate_rerun.merge(old, _new(), "x")
    assert merged is None and moved == ["invalid"]


def test_a_moved_result_is_not_merged():
    merged, moved = mutate_rerun.merge(OLD, _new(survivors=["line 4: + -> -"]), "x")
    assert merged is None and moved == ["survivors"]


def test_the_option_writes_only_the_same_result(tmp_path, monkeypatch):
    sheet = tmp_path / "m.json"
    sheet.write_text(json.dumps({"name": "m", "mutation": OLD}))
    monkeypatch.setattr(catalogue, "CATALOGUE", tmp_path)
    seen = {}

    def fake(module, params, *, n, seed, jobs):
        seen.update(params=params, n=n, seed=seed)
        return _new()
    monkeypatch.setattr(mutate_lib, "run", fake)
    assert mutate_rerun.main(["m", "comment edit"]) == 0
    assert seen == {"params": {"W": 4}, "n": 10, "seed": 1}
    assert json.loads(sheet.read_text())["mutation"]["design"] == "new-digest"
    monkeypatch.setattr(mutate_lib, "run", lambda *a, **k: _new(killed=8, survived=2))
    before = sheet.read_text()
    assert mutate_rerun.main(["m", "again"]) == 3
    assert sheet.read_text() == before
