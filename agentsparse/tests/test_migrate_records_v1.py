"""Contracts 1.0: migration records in ``agentsparse.results`` and the one-time migration
script (``scripts/migrate_records_v1.py``), on a synthetic study with one record of every
legacy reading."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest

from agentsparse import cli, results
from agentsparse.results import RecordError, conventions, retracts

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "migrate_records_v1.py"


@pytest.fixture(scope="module")
def mig():
    spec = importlib.util.spec_from_file_location("migrate_records_v1", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["migrate_records_v1"] = mod
    spec.loader.exec_module(mod)
    return mod


STUDY = """[study]
name = "demo"
top = "demo_top"

[harness]
name = "none"

[baseline]
params = {DENSE = 1, K = "@N"}
variant = "dense"
"""


def _rec(n: int, **kw) -> dict:
    rec = {"schema": 1, "id": f"20261101T0000{n:02d}-{n:06x}",
           "ts": f"2026-11-01T00:00:{n:02d}-0500", "study": "demo", "visibility": "open",
           "unit": "demo_top", "role": "candidate", "params": {"K": 8, "N": 64, "DENSE": 0},
           "harness": "none", "link": "cost", "tier": "synth_fpga", "estimated": False,
           "ok": True, "metrics": {"lut": {"value": 100 + n, "unit": "count"}},
           "tools": {"vivado": "2023.2"}, "source": {"commit": "abc1234", "dirty": False,
                                                    "package": "0.1"}}
    for k, v in kw.items():
        if v is None:
            rec.pop(k, None)
        else:
            rec[k] = v
    return results.validate(rec)


def _w(value, unit="W"):
    return {"value": value, "unit": unit}


def legacy_rows() -> list[dict]:
    lut = {"value": 120, "unit": "count"}
    return [
        # M3: a yosys estimate under synth_fpga
        _rec(1, estimated=True, tools={"yosys": "0.40"}),
        # M4b: the clock only in the note; M5: power bundled with area
        _rec(2, tier="route_fpga", metrics={"lut": lut, "power_dyn_w": _w(0.03)},
             note="out-of-context place and route at 250.0 MHz on xcu280"),
        # M4c: a legacy clock search (fmax only, note) ; no clock is read from it
        _rec(3, metrics={"fmax_mhz": {"value": 410.0, "unit": "MHz"}},
             note="clock search: bracket [400, 425] MHz at 300 MHz start"),
        # M7: a candidate at the baseline point
        _rec(4, params={"K": 64, "N": 64, "DENSE": 1}, note="at 300 MHz"),
        # M8: a completed mutation run written with ok false
        _rec(5, link="function", tier="sim_rtl", ok=False, tools={"mutator": "asp"},
             metrics={"mutants_total": {"value": 10, "unit": "count"},
                      "mutants_killed": {"value": 9, "unit": "count"}}),
        # M9: a projection without a label
        _rec(6, link="projection", tier="projection", estimated=True,
             tools={"projection": "roofline"},
             metrics={"speedup": {"value": 1.4, "unit": "x"},
                      "assumed_share": {"value": 0.25, "unit": "fraction"}}),
        # M1: a memory-path behaviour record whose variant named the preset
        _rec(7, harness="memory-path", link="behaviour", tier="sim_rtl",
             variant="tagged+hbm_u280_banks",
             metrics={"cycles": {"value": 900, "unit": "cycles"}}),
        # M1 default (no preset in the variant)
        _rec(8, harness="memory-path", link="behaviour", tier="sim_rtl",
             metrics={"cycles": {"value": 950, "unit": "cycles"}}),
        # M2 and M4a: a replay core record written with the study's top and CLK_MHZ
        _rec(9, harness="replay", variant="mul_exact",
             params={"SCOPE": "core", "LANES": 4, "CLK_MHZ": 300}),
        # M6: an unlabelled record a later labelled one re-recorded
        _rec(10, params={"K": 16, "N": 64, "DENSE": 0}, note="at 300 MHz",
             metrics={"lut": {"value": 77, "unit": "count"}}),
        _rec(11, params={"K": 16, "N": 64, "DENSE": 0}, note="at 300 MHz", variant="v1",
             metrics={"lut": {"value": 77, "unit": "count"}}),
        # a projection citing the superseded record
        _rec(12, link="projection", tier="projection", estimated=True,
             tools={"projection": "roofline", "projection_label": "share=0.3"},
             artifacts=["record:20261101T000010-00000a"],
             metrics={"speedup": {"value": 1.1, "unit": "x"}}),
        # power only, no activity source: stamped in place
        _rec(13, tier="route_asic", metrics={"power_dyn_w": _w(1e-3)},
             params={"K": 8, "N": 64, "DENSE": 0, "clk_mhz": 300.0}),
        # nothing to rewrite
        _rec(14, link="function", tier="sim_rtl",
             metrics={"bit_exact": {"value": True, "unit": "bool"}}),
    ]


def make_study(root: Path, rows: list[dict]) -> Path:
    (root / "results").mkdir(parents=True)
    (root / "study.toml").write_text(STUDY)
    (root / "results" / "records.jsonl").write_text(
        "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in rows))
    return root


# -- results: the migration kind --------------------------------------------------------------


def _migration(n: int = 0, digest: str = "0" * 64) -> dict:
    return _rec(n, link="function", tier="model", estimated=True, metrics={},
                tools={"migration": "1.0"}, artifacts=[f"migrates:records.pre-v1.jsonl:{digest}"])


def test_migration_record_is_its_own_kind_and_never_active():
    head = _migration(20)
    rows = [head, _rec(1), _rec(2)]
    assert results.kind_of(head) == "migration" and "migration" in results.KINDS
    assert results.is_migration(head) and not results.is_retraction(head)
    assert results.migrated_from(head) == [("records.pre-v1.jsonl", "0" * 64)]
    assert [r["id"] for r in results.active(rows)] == [rows[1]["id"], rows[2]["id"]]
    assert head not in results.select(rows, link="function")
    assert results.active(rows, include_retracted=True) == rows


def test_migration_record_is_not_retracted(tmp_path):
    root = make_study(tmp_path / "s", [_migration(20), _rec(1)])
    with pytest.raises(RecordError, match="migration record"):
        results.retract(root, ["000014"], "no")


def test_validate_checks_the_preserved_original(tmp_path, capsys):
    root = make_study(tmp_path / "s", [_rec(1)])
    pre = root / "results" / "records.pre-v1.jsonl"
    pre.write_text("original\n")
    digest = hashlib.sha256(pre.read_bytes()).hexdigest()
    path = root / "results" / "records.jsonl"
    path.write_text(json.dumps(_migration(20, digest)) + "\n" + path.read_text())
    assert cli.main(["-C", str(root), "results", "validate"]) == 0
    pre.write_text("changed\n")
    assert cli.main(["-C", str(root), "results", "validate"]) == 1
    assert "sha256 differs" in capsys.readouterr().out
    pre.unlink()  # not shipped, or a copy elsewhere: a note that explains, not a warning
    assert cli.main(["-C", str(root), "results", "validate"]) == 0
    out = capsys.readouterr().out
    assert "note: migrates 'records.pre-v1.jsonl': the file as it was before" in out
    assert "not shipped" in out and "warning" not in out


# -- the script ---------------------------------------------------------------------------------


def test_plan_applies_each_legacy_reading(mig, tmp_path):
    root = make_study(tmp_path / "s", legacy_rows())
    ctx, _ = mig.context(root / "results" / "records.jsonl")
    p = mig.plan(results.load(root, check=True), ctx)
    by = {f"{int(r['id'][-6:], 16):02d}": r for r in p.rows if r["id"].startswith("20261101")}
    assert by["01"]["tier"] == "est_fpga"                                  # M3
    assert by["02"]["params"]["clk_mhz"] == 250.0                          # M4b
    assert "power_dyn_w" not in by["02"]["metrics"]                        # M5 split
    comp = [r for r in p.rows if "power of record 20261101T000002" in r.get("note", "")]
    assert len(comp) == 1 and comp[0]["workload"] == "default-activity"
    assert comp[0]["metrics"] == {"power_dyn_w": _w(0.03)}
    assert comp[0]["params"] == by["02"]["params"] and "workload" not in by["02"]
    assert p.rows.index(comp[0]) == p.rows.index(by["02"]) + 1           # right after it
    assert by["03"]["tools"]["clock_search"] == "binary"                    # M4c
    assert "clk_mhz" not in by["03"]["params"]
    assert by["04"]["role"] == "baseline"                                   # M7
    assert by["05"]["ok"] is True                                           # M8
    assert by["06"]["tools"]["projection_label"] == "share=0.25"           # M9
    assert by["07"]["params"]["memory"] == "hbm_u280_banks"                 # M1
    assert by["07"]["variant"] == "tagged"
    assert by["08"]["params"]["memory"] == "hbm_u280"
    assert by["09"]["unit"] == "replay_core"                                # M2
    assert by["09"]["params"]["clk_mhz"] == 300 and "CLK_MHZ" not in by["09"]["params"]
    assert by["12"]["artifacts"] == ["record:20261101T000011-00000b"]      # M6 citation
    assert by["13"]["workload"] == "default-activity"                       # power only
    gone = retracts.retractions(p.rows)
    assert list(gone) == ["20261101T000010-00000a"]                         # M6
    assert all(not conventions.problems(r) for r in p.rows)
    assert p.counts["M6_superseded_retracted"] == 1 and p.counts["M5_power_split"] == 1


def test_migrate_writes_the_file_once(mig, tmp_path, capsys):
    root = make_study(tmp_path / "s", legacy_rows())
    path = root / "results" / "records.jsonl"
    original = path.read_bytes()
    dry = mig.migrate(root, dry_run=True)
    assert dry["status"] == "dry run" and not dry["written"] and path.read_bytes() == original
    out = mig.migrate(root)
    assert out["status"] == "migrated" and out["written"], out
    assert out["before"]["warnings"] == 4 and out["after"] == \
        {"errors": 0, "warnings": 0, "memory_unstated": 0}
    pre = root / "results" / "records.pre-v1.jsonl"
    assert pre.read_bytes() == original
    rows = results.load(root)
    head = rows[0]
    assert results.kind_of(head) == "migration"
    assert head["artifacts"] == [f"migrates:records.pre-v1.jsonl:"
                                 f"{hashlib.sha256(original).hexdigest()}"]
    assert head["tools"]["migration"] == "1.0" and head["study"] == "demo"
    # ids, ts and source of every original record are kept
    old = {r["id"]: r for r in json.loads("[" + ",".join(original.decode().split()) + "]")}
    for r in rows:
        if r["id"] in old:
            assert (r["ts"], r["source"]) == (old[r["id"]]["ts"], old[r["id"]]["source"])
    # unchanged records keep their exact line
    lines = path.read_text().splitlines()
    assert original.decode().splitlines()[13] in lines  # record 14 needs no rewrite
    assert cli.main(["-C", str(root), "results", "validate"]) == 0
    assert "convention warnings" not in capsys.readouterr().out
    # a second run changes nothing; appends keep working
    again = mig.migrate(root)
    assert again["status"] == "already migrated" and path.read_text() == "\n".join(lines) + "\n"
    results.append(root, results.record(root, link="cost", tier="synth_fpga",
                                        metrics={"lut": 1}, params={"clk_mhz": 300.0}))
    assert len(results.load(root)) == len(lines) + 1


def test_migrate_refuses_when_a_copy_exists_and_on_a_failed_gate(mig, tmp_path, monkeypatch):
    root = make_study(tmp_path / "s", legacy_rows())
    (root / "results" / "records.pre-v1.jsonl").write_text("")
    assert mig.migrate(root)["status"].startswith("refused")
    root2 = make_study(tmp_path / "s2", legacy_rows())
    before = (root2 / "results" / "records.jsonl").read_bytes()
    monkeypatch.setattr(mig, "gate", lambda *a: ["forced"])
    out = mig.migrate(root2)
    assert out["status"] == "gate failed" and not out["written"]
    assert (root2 / "results" / "records.jsonl").read_bytes() == before
    assert not (root2 / "results" / "records.pre-v1.jsonl").exists()
    assert mig.main([str(root2)]) == 1


def test_gate_checks_migrated_findings_and_the_frozen_readers(mig, tmp_path, monkeypatch):
    """The readers the gate compared against were deleted (2026-11-21), so the gate
    checked post-migration findings only while the contract said it compared views. The
    readers are frozen beside the script now; a plan that drops one reading fails it."""
    root = make_study(tmp_path / "s", legacy_rows())
    path = root / "results" / "records.jsonl"
    rows = results.load(root)
    ctx, _ = mig.context(path)
    p = mig.plan(rows, ctx)
    old = mig.legacy_view(rows, ctx)
    assert old is not None and len(old) == len(results.active(rows)) - 1  # M6's superseded
    assert mig.gate(rows, [_migration(30), *p.rows], p, ctx) == []
    # a plan that forgets the baseline-point reading (M7) or the yosys tier (M3) is caught
    # by the view comparison (its findings alone are clean)
    for name in ("at_baseline_point", "is_legacy_estimate"):
        with monkeypatch.context() as m:
            m.setattr(mig, name, lambda *a: False)
            bad = mig.plan(rows, ctx)
            assert not mig.findings(bad.rows)["errors"]
            why = mig.gate(rows, [_migration(30), *bad.rows], bad, ctx)
            assert any("legacy reading" in g for g in why), (name, why)
    # one that forgets the clock a note states (M4b) moves records to another point while
    # the counts and the ids stay: only the record-by-record comparison sees it
    with monkeypatch.context() as m:
        m.setattr(mig, "NOTE_CLOCK", re.compile(r"(?!)"))
        bad = mig.plan(rows, ctx)
        why = mig.gate(rows, [_migration(30), *bad.rows], bad, ctx)
        assert len(why) == 1 and "read at another point" in why[0], why
    # a post-migration record breaking a 1.0 convention is caught by the gate
    broken = [{**r, "params": {}} if r["id"].endswith("000007") else r for r in p.rows]
    assert any("after migration:" in g for g in mig.gate(rows, broken, p, ctx))


def test_catalogue_file_without_a_study(mig, tmp_path):
    rows = [_rec(1, study="cell-library", harness="replay", unit="mul_exact",
                 variant="mul_exact", params={"SCOPE": "cell", "OP": "mul", "W": 8,
                                              "CLK_MHZ": 300})]
    path = tmp_path / "catalogue.jsonl"
    path.write_text(json.dumps(rows[0]) + "\n")
    out = mig.migrate(path)
    assert out["status"] == "migrated", out
    assert (tmp_path / "catalogue.pre-v1.jsonl").is_file()
    head, rec = results.load(path)
    assert head["study"] == "cell-library" and rec["params"]["clk_mhz"] == 300
