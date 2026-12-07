"""What the dossier shows, declared in study.toml ``[dossier]`` (dossier/declared.py): the
trade-off table's axes, replicates, units, held parameters and links; declared tables
with matched baselines; no host paths in the documents; a verdict number checked against
the record it cites and the active record at that point."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from agentsparse import dossier
from agentsparse.dossier import declared
from agentsparse.dossier.doc import Doc, markdown
from agentsparse.dossier.report import DossierError

FIXTURE = Path(__file__).parent / "fixtures" / "dossier" / "study"


def _copy(tmp_path: Path, extra: str) -> Path:
    dst = tmp_path / "study"
    shutil.copytree(FIXTURE, dst, ignore=shutil.ignore_patterns("__pycache__"))
    (dst / "study.toml").write_text((dst / "study.toml").read_text() + "\n" + extra)
    return dst


def _rec(rid: str, metrics: dict, params: dict | None = None, **kw) -> dict:
    return {"id": f"20261101T1000{rid[:2]}-{rid}", "ts": f"2026-11-01T10:00:{rid[:2]}-0500",
            "unit": "u", "role": "candidate", "link": "accuracy", "tier": "eval", "ok": True,
            "params": params or {}, "metrics": {k: {"value": v, "unit": "1"}
                                                for k, v in metrics.items()}, **kw}


# -- study.toml [dossier] ---------------------------------------------------------------------


def test_config_absent_and_present():
    assert declared.config({}).axes is None
    c = declared.config({"dossier": {"axes": ["K"], "replicates": ["call"], "units": ["a"],
                                     "fixed": {"N": 4}, "links": ["cost"],
                                     "tables": [{"metrics": ["ppl"], "rows": ["mode"]}]}})
    assert (c.axes, c.replicates, c.units, c.fixed, c.links) == (["K"], ["call"], ["a"],
                                                                {"N": 4}, ["cost"])
    assert c.tables[0].title == "ppl" and c.tables[0].max_rows == declared.MAX_ROWS


@pytest.mark.parametrize("bad", [{"axes": ["a", "b", "c"]}, {"axes": "K"},
                                 {"tables": [{"metrics": ["ppl"]}]},
                                 {"tables": [{"metrics": ["x"], "rows": [],
                                              "baselines": [{"variant": "d"}]}]},
                                 {"fixed": ["N"]}])
def test_config_errors(bad):
    with pytest.raises(declared.DeclarationError):
        declared.config({"dossier": bad})


def test_bad_declaration_is_a_dossier_error(tmp_path):
    root = _copy(tmp_path, '[dossier]\naxes = ["A", "B", "C"]\n')
    with pytest.raises(DossierError, match="at most two"):
        dossier.build(root, lint=False)


def test_declared_axes_choose_the_rows(tmp_path):
    b0 = dossier.report.Builder(FIXTURE, lint=False)
    b0.header()
    b0.verdict()
    assert b0.tradeoff_table().row_params == ["BLOCK"]  # the evidence plan's points
    root = _copy(tmp_path, '[dossier]\naxes = []\n')
    b = dossier.report.Builder(root, lint=False)
    b.header()
    b.verdict()
    t = b.tradeoff_table()
    assert t.row_params == [] and t.source == "single point"
    assert [r.label for r in t.rows][1:] == ["gather_unit"]


def test_declared_replicate_is_never_a_row(tmp_path):
    root = _copy(tmp_path, '[dossier]\nreplicates = ["BLOCK"]\n')
    (root / "contract.md").write_text("# Contract\n")  # no evidence plan: the swept parameter
    b = dossier.report.Builder(root, lint=False)
    b.header()
    b.verdict()
    assert "BLOCK" not in b.tradeoff_table().row_params


def test_declared_links_choose_the_columns(tmp_path):
    root = _copy(tmp_path, '[dossier]\nlinks = ["cost"]\n')
    b = dossier.report.Builder(root, lint=False)
    b.header()
    b.verdict()
    t = b.tradeoff_table()
    assert t.columns and all(c.metric in ("lut", "ff", "dsp", "bram_tiles", "wns_ns",
                                          "area_um2", "power_dyn_w", "fmax_mhz")
                             for c in t.columns)


# -- declared tables -------------------------------------------------------------------------


def test_declared_table_rows_baselines_replicates_and_match():
    spec = declared.config({"dossier": {"tables": [{
        "title": "ppl against bytes", "metrics": ["bytes", "ppl"], "rows": ["tiers"],
        "where": {"gqa": "shared"}, "without": ["softmax"], "replicates": ["seed"],
        "match": "bytes", "baselines": [{"label": "8-bit", "params": {"tiers": "8:16"}},
                                        {"label": "dense", "variant": "dense"}]}]}}).tables[0]
    rows = [
        _rec("01aaaa", {"bytes": 80.0, "ppl": 10.3}, {"tiers": "8:16", "gqa": "shared"}),
        _rec("02bbbb", {"ppl": 10.2}, role="baseline", variant="dense"),  # no bytes, no gqa
        _rec("03cccc", {"bytes": 78.0, "ppl": 10.2}, {"tiers": "4:32", "gqa": "shared",
                                                       "seed": 0}),
        _rec("04dddd", {"bytes": 78.0, "ppl": 10.4}, {"tiers": "4:32", "gqa": "shared",
                                                       "seed": 1}),
        _rec("05eeee", {"bytes": 50.0, "ppl": 11.0}, {"tiers": "4:16", "gqa": "per_head"}),
        _rec("06ffff", {"bytes": 50.0, "ppl": 11.0}, {"tiers": "4:16", "gqa": "shared",
                                                       "softmax": "online"}),
        _rec("07gggg", {"ppl": 12.0}, {"tiers": "2:8", "gqa": "shared"}),  # no bytes
    ]
    t = declared.build_table(spec, rows)
    assert [(r.label, r.role, r.n) for r in t.rows] == [
        ("8-bit", "baseline", 1), ("dense", "baseline", 1), ("tiers = 4:32", "candidate", 2)]
    cand = t.rows[2]
    assert cand.values == {"bytes": 78.0, "ppl": pytest.approx(10.3)}
    assert cand.against == "8-bit" and cand.delta == {"ppl": pytest.approx(0.0)}
    doc = Doc(title="t")
    declared.render(doc, t, "declared-1")
    text = markdown(doc)
    assert "**Baseline:** 8-bit" in text and "mean of 2" in text and "`0" not in text


def test_declared_table_caps_rows_but_keeps_baselines():
    spec = declared.TableSpec("t", ["x"], ["k"], max_rows=2,
                              baselines=[declared.Baseline("b", params={"k": 0})])
    rows = [_rec(f"{i:02d}abcd", {"x": float(i)}, {"k": i}) for i in range(5)]
    t = declared.build_table(spec, rows)
    assert [r.label for r in t.rows] == ["b", "k = 1"] and t.left_out == 3


def test_engine_like_declaration_in_the_brief(tmp_path):
    root = _copy(tmp_path, '[[dossier.tables]]\ntitle = "Cost by block"\nlink = "cost"\n'
                           'metrics = ["lut"]\nrows = ["BLOCK"]\n')
    d = dossier.build(root, lint=False)
    brief = dossier.markdown(d.brief)
    assert "### Cost by block" in brief and "| BLOCK = " in brief
    assert '<a id="declared-1"></a>' in dossier.markdown(d.audit)


# -- guards ----------------------------------------------------------------------------------


def test_scrub_paths(tmp_path):
    root = tmp_path / "study"
    text = (f"capture = /data/someone/AgentSparse/engine1/cap_large/u8/L31_c001 and "
            f"{root}/build/x.log, `{root}` itself, see /home/u/a/b/c.json. "
            "https://example.org/data/x stays, so does a/data/b and ~/data/x.")
    out = declared.scrub_paths(text, root)
    assert "/data/someone" not in out and "…/u8/L31_c001" in out
    assert "build/x.log" in out and "`.`" in out and "…/b/c.json." in out
    assert "https://example.org/data/x" in out and "a/data/b" in out and "~/data/x" in out


def test_written_dossier_has_no_host_path(tmp_path):
    root = _copy(tmp_path, "")
    recs = root / "results" / "records.jsonl"
    lines = recs.read_text().splitlines()
    lines[-1] = lines[-1].replace('"params":{', '"params":{"capture":"/data/u/caps/a/L0",', 1)
    recs.write_text("\n".join(lines) + "\n")
    files = dossier.write(root, root / "dossier.md", lint=False)
    for f in files:
        if f.suffix == ".md":
            assert "/data/u" not in f.read_text()


def test_verdict_number_against_cited_and_active_record():
    old = _rec("01aaaa", {"lut": 102222.0, "wns_ns": 0.165}, {"N": 1}, link="cost",
               tier="synth_fpga")
    new = _rec("02bbbb", {"lut": 106557.0, "wns_ns": 0.175}, {"N": 1}, link="cost",
               tier="synth_fpga")
    failed = _rec("03cccc", {"lut": 98096.0, "wns_ns": -3.421}, {"N": 1}, link="cost",
                  tier="synth_fpga", ok=False)
    rows = [old, new]
    by_id = {r["id"]: r for r in (old, new, failed)}
    short = {r["id"]: r["id"][-6:] for r in by_id.values()}

    def check(text: str) -> list[str]:
        cites = [(rid, text.index(s)) for rid, s in short.items() if s in text]
        return declared.verdict_numbers(text, cites, by_id, rows, short)

    stale = check("Out of context (`01aaaa`): 102,222 LUT, **WNS +0.165 ns**.")
    assert len(stale) == 2 and "active record at that point, `02bbbb`, records 106,557" in \
        stale[0]
    assert check("Out of context (`02bbbb`): 106,557 LUT, WNS +0.175 ns.") == []
    wrong = check("Out of context (`02bbbb`): 105,000 LUT.")
    assert wrong == ["it states 105,000 LUT beside `02bbbb`, which records 106,557"]
    # a failed run cited as a negative result is history: only its own number is checked
    assert check("The first run missed timing (`03cccc`, WNS -3.421 ns).") == []
    # two citations in one sentence: each number goes to the nearer one
    two = check("Now 106,557 LUT (`02bbbb`) against 102,222 LUT before (`01aaaa`).")
    assert len(two) == 1 and "102,222 LUT from `01aaaa`" in two[0]
    # each clause its own citation (2026-11-29: the second clause's numbers were read as
    # the first citation's, a false warning)
    other = _rec("04dddd", {"lut": 989.0}, {"N": 1}, link="cost", tier="synth_fpga",
                 role="baseline")
    by_id[other["id"]] = other
    short[other["id"]] = "04dddd"
    rows.append(other)
    assert check("candidate 106,557 LUT, WNS +0.175 ns (`02bbbb`); baseline 989 LUT, "
                 "a different design (`04dddd`).") == []


def test_verdict_number_problem_reaches_the_dossier(tmp_path):
    root = _copy(tmp_path, "")
    b = dossier.report.Builder(root, lint=False)
    cost = next(r for r in b.ok if r.get("link") == "cost" and "lut" in r["metrics"])
    lut = cost["metrics"]["lut"]["value"]
    text = f"Synthesis (`{cost['id']}`): {int(lut) + 1000:,} LUT."
    assert b._number_problems(text) == [
        f"it states {int(lut) + 1000:,} LUT beside `{b.doc.short[cost['id']]}`, which "
        f"records {declared._num_text(float(lut))}"]


def test_a_fit_records_unit_share_is_a_correct_citation():
    """(found by a KV-writer study) a fit record measures the whole kernel (`lut`) and the unit's
    own share (`unit_lut`): a verdict citing the unit's share was flagged as wrong."""
    fit = _rec("04dddd", {"lut": 28212.0, "unit_lut": 17676.0, "ff": 30000.0,
                          "unit_ff": 12000.0}, {"N": 1}, link="cost", tier="route_fpga")
    by_id = {fit["id"]: fit}
    short = {fit["id"]: "04dddd"}

    def check(text: str) -> list[str]:
        return declared.verdict_numbers(text, [(fit["id"], text.index("04dddd"))], by_id,
                                        [fit], short)

    assert check("The writer's own share (`04dddd`): 17,676 LUT, 12,000 FF.") == []
    assert check("The whole kernel (`04dddd`): 28,212 LUT.") == []
    wrong = check("The writer (`04dddd`): 17,000 LUT.")
    assert wrong == ["it states 17,000 LUT beside `04dddd`, which records 28,212 (the "
                     "unit's own share, unit_lut: 17,676)"]


def test_a_column_falls_back_to_the_highest_tier_where_the_baseline_has_a_record(tmp_path):
    """(found by a KV-writer study) the trade-off table took each column from the highest tier
    the candidates hold, where the baseline had no record, and so hid the pair at a lower
    tier. Now it takes the highest tier where both are recorded, and says so."""
    import json

    root = _copy(tmp_path, "")
    recs = root / "results" / "records.jsonl"
    rows = [json.loads(ln) for ln in recs.read_text().splitlines()]
    extra = []
    for r in rows:
        if r["tier"] == "synth_fpga" and r["role"] == "candidate" and "lut" in r["metrics"]:
            b = json.loads(json.dumps(r))
            b["id"] = r["id"][:-6] + "bbbbb" + str(r["params"]["BLOCK"])
            b.update(role="baseline", unit="passthrough")
            b["metrics"]["lut"]["value"] = 500
            extra.append(b)
    assert len(extra) == 2
    recs.write_text(recs.read_text() + "".join(json.dumps(b) + "\n" for b in extra))
    b = dossier.report.Builder(root, lint=False)
    b.header()
    b.verdict()
    t = b.tradeoff_table()
    j = next(j for j, c in enumerate(t.columns) if c.metric == "lut")
    col = t.columns[j]
    assert col.tier == "synth_fpga" and "route_fpga" in col.tier_note
    assert t.cells[(0, j)].value == 500  # the baseline row
    assert any(c.ratio for (i, jj), c in t.cells.items() if jj == j and i > 0)
