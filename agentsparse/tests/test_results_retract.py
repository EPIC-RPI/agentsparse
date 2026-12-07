"""Retracting records (results contract, "Retractions"): an appended retraction record,
one filter (``results.active``) used by every query, ``--include-retracted`` to see
them."""

import json
import threading

import pytest

from agentsparse import cli, results
from agentsparse.results import RecordError, retracts


@pytest.fixture(autouse=True)
def _restore_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


def make_study(root):
    root.mkdir(parents=True, exist_ok=True)
    (root / "study.toml").write_text('[study]\nname = "demo"\ntop = "demo_top"\n')
    return root


def add(root, **kw):
    kw.setdefault("link", "cost")
    kw.setdefault("tier", "synth_fpga")
    rec = results.record(root, **kw)
    results.append(root, rec)
    return rec


def populate(root):
    cand = add(root, metrics={"lut": 120}, params={"K": 8}, variant="a")
    hi = add(root, metrics={"lut": 100}, params={"K": 8}, variant="a", tier="route_fpga")
    base = add(root, metrics={"lut": 50}, params={"K": 8}, role="baseline", unit="pass_through")
    return cand, hi, base


def test_retraction_record_form(tmp_path):
    root = make_study(tmp_path / "s")
    cand, _, _ = populate(root)
    (done,) = results.retract(root, [cand["id"]], "wrong clock constraint")
    rec = done["record"]
    assert done["status"] == "retracted"
    assert rec["artifacts"] == [f"retracts:{cand['id']}"]
    assert rec["ok"] is False and rec["metrics"] == {} and rec["note"] == "wrong clock constraint"
    for k in ("study", "visibility", "unit", "variant", "role", "params", "harness", "link",
              "tier", "estimated"):
        assert rec[k] == cand[k], k
    assert set(rec) <= set(results.schema()["properties"])  # no new top-level field
    assert results.load(root)[-1] == rec  # appended, file still validates
    assert results.is_retraction(rec) and results.retracted_by(rec) == [cand["id"]]


def test_active_and_queries_skip_retracted(tmp_path):
    root = make_study(tmp_path / "s")
    cand, hi, base = populate(root)
    results.retract(root, [base["id"].rsplit("-", 1)[-1]], "baseline ran at the wrong K")
    rows = results.load(root)  # load stays raw: appenders and id checks see every line
    assert len(rows) == 4
    assert [r["id"] for r in results.active(rows)] == [cand["id"], hi["id"]]
    assert len(results.active(rows, include_retracted=True)) == 4
    assert results.select(rows, role="baseline") == []
    assert len(results.select(rows, include_retracted=True, role="baseline")) == 2  # + retraction
    assert len(results.select(rows, include_retracted=True, role="baseline", ok=True)) == 1
    (pair,) = results.vs_baseline(rows, "lut", tier="synth_fpga")
    assert pair["baseline"] is None
    (pair,) = results.vs_baseline(rows, "lut", tier="synth_fpga", include_retracted=True)
    assert pair["ratio"] == 2.4
    results.retract(root, [hi["id"]], "route run used the wrong part")
    rows = results.load(root)
    assert results.fidelity(rows, "lut", "synth_fpga", "route_fpga") == []
    assert len(results.fidelity(rows, "lut", "synth_fpga", "route_fpga",
                                include_retracted=True)) == 1


def test_retract_errors_and_idempotence(tmp_path):
    root = make_study(tmp_path / "s")
    cand, hi, _ = populate(root)
    with pytest.raises(RecordError, match="no record"):
        results.retract(root, [cand["id"], "20990101T000000-abcdef"], "x")
    assert len(results.load(root)) == 3  # nothing appended when any id is bad
    with pytest.raises(RecordError, match="reason"):
        results.retract(root, [cand["id"]], "  ")
    (first,) = results.retract(root, [cand["id"]], "first")
    again = results.retract(root, [cand["id"], cand["id"]], "second")
    assert [d["status"] for d in again] == ["already", "already"]
    assert again[0]["by"] == [first["record"]["id"]]
    assert len(results.load(root)) == 4
    with pytest.raises(RecordError, match="retraction record"):
        results.retract(root, [first["record"]["id"]], "undo")


def test_retract_ambiguous_suffix(tmp_path):
    rows = [{"id": "20261120T000000-abc123"}, {"id": "20261120T000001-abc123"}]
    with pytest.raises(KeyError, match="2 records"):
        results.resolve(rows, "abc123")
    assert results.resolve(rows, "20261120T000001-abc123") == "20261120T000001-abc123"


def test_concurrent_retract_and_append(tmp_path):
    """The study's failure: a hand edit lost a concurrent append. Retraction appends."""
    root = make_study(tmp_path / "s")
    cand, _, _ = populate(root)
    errors = []

    def appender():
        try:
            for k in range(40):
                add(root, metrics={"lut": k}, params={"K": 100 + k})
        except Exception as exc:  # pragma: no cover - reported below
            errors.append(exc)

    t = threading.Thread(target=appender)
    t.start()
    results.retract(root, [cand["id"]], "superseded")
    t.join()
    assert not errors
    rows = results.load(root)
    assert len(rows) == 3 + 40 + 1
    assert cand["id"] not in {r["id"] for r in results.active(rows)}


def test_cli_retract_table_export_validate(tmp_path, capsys):
    root = make_study(tmp_path / "s")
    cand, _, base = populate(root)
    assert cli.main(["-C", str(root), "results", "retract", cand["id"],
                     "--reason", "bad run"]) == 0
    assert "retracted " + cand["id"] in capsys.readouterr().out
    assert cli.main(["-C", str(root), "results", "retract", cand["id"], "--reason", "x"]) == 0
    assert "already retracted" in capsys.readouterr().out
    assert cli.main(["-C", str(root), "results", "retract", "ffffff", "--reason", "x"]) == 1
    assert "no record" in capsys.readouterr().err

    assert cli.main(["-C", str(root), "results", "table", "--json"]) == 0
    assert {r["id"] for r in json.loads(capsys.readouterr().out)} == {
        r["id"] for r in results.load(root)[1:3]}
    assert cli.main(["-C", str(root), "results", "table", "--json",
                     "--include-retracted"]) == 0
    assert len(json.loads(capsys.readouterr().out)) == 4
    assert cli.main(["-C", str(root), "results", "vs-baseline", "--metric", "lut",
                     "--json"]) == 0
    assert [r["candidate_id"] for r in json.loads(capsys.readouterr().out)] == [
        results.load(root)[1]["id"]]
    out = tmp_path / "e.jsonl"
    assert cli.main(["-C", str(root), "results", "export", "--out", str(out)]) == 0
    assert "(2 retracted or retraction record(s) left out)" in capsys.readouterr().out
    assert len(out.read_text().splitlines()) == 2
    assert cli.main(["-C", str(root), "results", "export", "--out", str(out),
                     "--include-retracted", "--overwrite"]) == 0  # an existing file: the flag
    assert len(out.read_text().splitlines()) == 4
    capsys.readouterr()
    assert cli.main(["-C", str(root), "results", "validate"]) == 0
    # a retraction naming a record that is not in the file is reported
    dangling = retracts.retraction(base, "x", root)
    dangling["artifacts"] = ["retracts:20990101T000000-abcdef"]
    results.append(root, dangling)
    assert cli.main(["-C", str(root), "results", "validate"]) == 1
    assert "not a record of this file" in capsys.readouterr().out


# ── superseded by a later design revision ──────────────────────────────────────────────


def _git(root, *args):
    import subprocess

    return subprocess.run(["git", "-C", str(root), "-c", "user.email=t@t", "-c", "user.name=t",
                           *args], check=True, capture_output=True, text=True).stdout.strip()


def git_study(root):
    """A study in its own repository, its records made at the first commit."""
    make_study(root)
    _git(root, "init", "-q")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "start")
    return root


def later(root, tag=None):
    """A later design revision (a commit, tagged ``tag``); its short hash."""
    (root / "design.sv").write_text(f"// {len(list(root.iterdir()))}\n")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "later")
    if tag:
        _git(root, "tag", tag)
    return _git(root, "rev-parse", "--short", "HEAD")


def test_supersede_wraps_the_retraction_machinery(tmp_path):
    root = git_study(tmp_path / "s")
    cand, hi, base = populate(root)
    rev = later(root)
    (done,) = results.supersede(root, [cand["id"]], rev, "plane buffers moved to BRAM")
    rec = done["record"]
    assert rec["artifacts"] == [f"retracts:{cand['id']}"]  # a retraction record ...
    assert rec["tools"]["superseded_by"] == rev  # ... that names the revision
    assert results.is_supersession(rec) and results.is_retraction(rec)
    assert not results.is_supersession(retracts.retraction(cand, "x", root))
    rows = results.load(root)
    assert set(results.superseded(rows)) == {cand["id"]} and results.withdrawn(rows) == {}
    # left out by default, kept on request; the supersession record never shows
    assert [r["id"] for r in results.active(rows)] == [hi["id"], base["id"]]
    assert [r["id"] for r in results.active(rows, include_superseded=True)] == [
        cand["id"], hi["id"], base["id"]]
    assert results.select(rows, tier="synth_fpga", include_superseded=True)[0] == cand
    assert [p["candidate_id"] for p in results.vs_baseline(rows, "lut", "synth_fpga")] == []
    assert [p["candidate_id"] for p in results.vs_baseline(rows, "lut", "synth_fpga",
                                                           include_superseded=True)] == [
        cand["id"]]
    # superseding again does nothing; retracting a superseded record still retracts it
    assert results.supersede(root, [cand["id"]], rev, "x")[0]["status"] == "already"
    assert results.retract(root, [cand["id"]], "it was wrong")[0]["status"] == "retracted"
    rows = results.load(root)
    assert results.superseded(rows) == {} and set(results.withdrawn(rows)) == {cand["id"]}
    assert cand["id"] not in {r["id"] for r in results.active(rows, include_superseded=True)}
    # a retracted record is not superseded afterwards (this line used to
    # supersede a record that had never been retracted)
    assert results.retract(root, [base["id"]], "wrong unit")[0]["status"] == "retracted"
    assert results.supersede(root, [base["id"]], rev, "y")[0]["status"] == "already"
    rows = results.load(root)
    assert base["id"] in results.withdrawn(rows) and base["id"] not in results.superseded(rows)
    with pytest.raises(RecordError):
        results.supersede(root, [hi["id"]], " ", "no revision", force=True)


def test_supersede_checks_the_revision_and_keeps_negative_results(tmp_path):
    """--by is a later commit of the record (refused otherwise), and a
    failed record (a negative result) is not superseded without --force."""
    root = git_study(tmp_path / "s")
    cand, hi, _ = populate(root)
    bad = add(root, metrics={"lut": 9}, params={"K": 4}, ok=False)
    with pytest.raises(RecordError, match="not a commit or tag"):
        results.supersede(root, [cand["id"]], "rev2", "a description, not a revision")
    with pytest.raises(RecordError, match="does not descend"):
        results.supersede(root, [cand["id"]], "HEAD", "the same commit")  # not later
    rev = later(root, tag="v2")
    with pytest.raises(RecordError, match="negative result"):
        results.supersede(root, [cand["id"], bad["id"]], "v2", "x")
    assert results.superseded(results.load(root)) == {}  # nothing appended
    assert results.supersede(root, [bad["id"]], "v2", "x", force=True)[0]["status"] == \
        "retracted"
    assert results.supersede(root, [cand["id"]], "free text", "x", force=True)[0][
        "record"]["tools"]["superseded_by"] == "free text"
    assert rev


def test_supersede_where_selects_by_field(tmp_path, capsys):
    """What goes out of date is a bitstream, not one id."""
    root = git_study(tmp_path / "s")
    a = add(root, metrics={"lut": 1}, params={"K": 8}, tools={"bitstream_build": "opspa2"})
    b = add(root, metrics={"lut": 2}, params={"K": 16}, tools={"bitstream_build": "opspa2"})
    c = add(root, metrics={"lut": 3}, params={"K": 8}, tools={"bitstream_build": "opspa4"})
    rev = later(root)
    args = ["-C", str(root), "results", "supersede", "--where", "tools.bitstream_build=opspa2",
            "--by", rev, "--reason", "opspa2 is the pre-fix design"]
    assert cli.main([*args, "--dry-run"]) == 0
    assert "2 record(s); nothing appended" in capsys.readouterr().out
    assert results.superseded(results.load(root)) == {}
    assert cli.main(args) == 0
    capsys.readouterr()
    assert set(results.superseded(results.load(root))) == {a["id"], b["id"]}
    assert [r["id"] for r in results.where(results.load(root), ["params.K=8"])
            if not results.is_retraction(r)] == [a["id"], c["id"]]
    assert cli.main(["-C", str(root), "results", "supersede", "--where", "tier=nowhere",
                     "--by", rev, "--reason", "x"]) == 2


def test_cli_supersede_table_export_and_dossier_count(tmp_path, capsys):
    root = git_study(tmp_path / "s")
    cand, hi, _ = populate(root)
    later(root, tag="rev2")
    assert cli.main(["-C", str(root), "results", "supersede", cand["id"], "--by", "rev2",
                     "--reason", "the adder tree was replaced"]) == 0
    assert f"superseded {cand['id']} by rev2" in capsys.readouterr().out
    # vs-baseline and fidelity say what they left out
    assert cli.main(["-C", str(root), "results", "vs-baseline", "--metric", "lut"]) == 0
    assert "1 record(s) superseded" in capsys.readouterr().out
    # no pair left: exit 1 (an empty answer is not a pass), the note still said
    assert cli.main(["-C", str(root), "results", "fidelity", "--metric", "lut", "--low",
                     "synth_fpga", "--high", "route_fpga"]) == 1
    assert "1 record(s) superseded" in capsys.readouterr().out
    assert cli.main(["-C", str(root), "results", "vs-baseline", "--metric", "lut",
                     "--json"]) == 0
    got = capsys.readouterr()
    assert isinstance(json.loads(got.out), list) and "1 record(s) superseded" in got.err
    assert cli.main(["-C", str(root), "results", "table"]) == 0
    out = capsys.readouterr().out
    assert "(1 record(s) superseded by a later design revision left out; " \
           "--include-superseded shows them)" in out and "| 120 |" not in out
    assert cli.main(["-C", str(root), "results", "table", "--json"]) == 0
    assert len(json.loads(capsys.readouterr().out)) == 2  # the JSON stays pure
    assert cli.main(["-C", str(root), "results", "table", "--include-superseded"]) == 0
    out = capsys.readouterr().out
    assert "| 120 |" in out and "superseded" not in out
    assert cli.main(["-C", str(root), "results", "table", "--tier", "route_fpga"]) == 0
    assert "superseded" not in capsys.readouterr().out  # none matches the filter
    exp = tmp_path / "e.jsonl"
    assert cli.main(["-C", str(root), "results", "export", "--out", str(exp)]) == 0
    assert "1 of them superseded" in capsys.readouterr().out
    assert len(exp.read_text().splitlines()) == 2
    assert cli.main(["-C", str(root), "results", "validate"]) == 0
    capsys.readouterr()
    # the dossier leaves it out of the tables, says how many and lists it
    from agentsparse import dossier

    (root / "study.toml").write_text('[study]\nname = "demo"\ntop = "demo_top"\n'
                                     'flavor = "rtl"\n')
    d = dossier.build(root, lint=False)
    audit = dossier.markdown(d.audit)
    assert "1 superseded by a later design revision and left out" in audit
    assert "### Superseded records" in audit and "rev2" in audit
    assert "1 superseded by a later revision, left out" in dossier.markdown(d.brief)
    shown = dossier.markdown(dossier.build(root, lint=False, include_superseded=True).audit)
    assert "### Superseded records" not in shown and "shown (--include-superseded)" in shown


def test_supersede_and_retract_where_source_commit(tmp_path, capsys):
    """``--where source.commit=REV`` selects the records of one design revision
    (a short or a long hash), for supersede, retract and table alike; retract takes
    ``--where`` and ``--dry-run`` as supersede does."""
    root = git_study(tmp_path / "s")
    first = _git(root, "rev-parse", "--short", "HEAD")
    full = _git(root, "rev-parse", "HEAD")
    a = add(root, metrics={"lut": 1}, params={"K": 8})
    b = add(root, metrics={"lut": 2}, params={"K": 16})
    second = later(root)
    c = add(root, metrics={"lut": 3}, params={"K": 8})
    assert a["source"]["commit"] == first and c["source"]["commit"] == second
    assert [r["id"] for r in results.where([a, b, c], [f"source.commit={full}"])] == \
        [a["id"], b["id"]]
    assert [r["id"] for r in results.where([a, b, c], [f"source.commit={first[:4]}"])] == []
    assert [r["id"] for r in results.where([a, b, c], ["source.dirty=false"])] == \
        [a["id"], b["id"], c["id"]]
    capsys.readouterr()
    assert cli.main(["-C", str(root), "results", "table", "--where",
                     f"source.commit={first}", "--json"]) == 0
    assert {r["id"] for r in json.loads(capsys.readouterr().out)} == {a["id"], b["id"]}
    assert cli.main(["-C", str(root), "results", "table", "--where", "K=8", "--where",
                     f"source.commit={second}", "--json"]) == 0
    assert [r["id"] for r in json.loads(capsys.readouterr().out)] == [c["id"]]
    sup = ["-C", str(root), "results", "supersede", "--where", f"source.commit={full}",
           "--by", second, "--reason", "first revision"]
    assert cli.main([*sup, "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "2 record(s); nothing appended" in out and f"(commit {first})" in out
    assert cli.main(sup) == 0
    assert set(results.superseded(results.load(root))) == {a["id"], b["id"]}
    capsys.readouterr()
    ret = ["-C", str(root), "results", "retract", "--where", f"source.commit={second}",
           "--reason", "a broken run"]
    assert cli.main([*ret, "--dry-run"]) == 0
    assert "would retract " + c["id"] in capsys.readouterr().out
    assert results.withdrawn(results.load(root)) == {}  # nothing appended
    assert cli.main(ret) == 0
    assert set(results.withdrawn(results.load(root))) == {c["id"]}
    assert cli.main(["-C", str(root), "results", "retract", "--where", "tier=nowhere",
                     "--reason", "x"]) == 2
    assert cli.main(["-C", str(root), "results", "retract", "--reason", "x"]) == 2


def test_bulk_retraction_of_failed_records_needs_a_flag(tmp_path, capsys):
    """A retraction is for a BROKEN run, not a negative result (study rules).
    Before, ``retract --where`` withdrew failed (``ok: false``) records in bulk without a
    word while ``supersede`` refused them. Now ``--where`` refuses to take a failed record
    unless ``--include-failed``, and a bulk retraction lists what it withdraws first."""
    root = make_study(tmp_path / "s")
    good = add(root, metrics={"lut": 1}, params={"K": 8})
    bad = add(root, metrics={"lut": 2}, params={"K": 16}, ok=False, note="timing missed")
    ret = ["-C", str(root), "results", "retract", "--where", "tier=synth_fpga",
           "--reason", "the run's tool crashed"]
    assert cli.main(ret) == 2
    err = capsys.readouterr().err
    assert bad["id"] in err and good["id"] not in err
    assert "1 failed record(s) (ok: false)" in err and "--include-failed" in err
    assert results.withdrawn(results.load(root)) == {}  # nothing appended
    # a dry run is refused alike (it makes every check the real run makes); with
    # the flag it lists them, marked
    assert cli.main([*ret, "--dry-run"]) == 2
    assert "--include-failed" in capsys.readouterr().err
    assert cli.main([*ret, "--dry-run", "--include-failed"]) == 0
    out = capsys.readouterr().out
    assert f"would retract {bad['id']} cost/synth_fpga" in out and "FAILED" in out
    # named one by one, a failed record is still retracted as before
    assert cli.main(["-C", str(root), "results", "retract", bad["id"][-6:], "--reason",
                     "broken"]) == 0
    capsys.readouterr()
    bad2 = add(root, metrics={"lut": 3}, params={"K": 32}, ok=False)
    assert cli.main([*ret, "--include-failed"]) == 0
    out = capsys.readouterr().out
    head, _, tail = out.partition("appended")
    assert f"retracted {good['id']}" in head and f"retracted {bad2['id']}" in head
    assert "FAILED" in head and "2 retraction record(s)" in tail
    assert set(results.withdrawn(results.load(root))) == {good["id"], bad["id"], bad2["id"]}


def test_a_superseded_run_that_missed_timing_counts_as_failed_in_the_dossier(tmp_path):
    """A cost record stamped ok that missed timing is read as failed (results.md); the
    dossier's health counts of superseded failed runs read only ok is False."""
    from agentsparse import dossier

    root = git_study(tmp_path / "s")
    miss = add(root, metrics={"lut": 120, "wns_ns": (-0.3, "ns")}, params={"K": 8}, ok=True)
    add(root, metrics={"lut": 50}, params={"K": 8}, role="baseline", unit="pass_through")
    rev = later(root)
    results.supersede(root, [miss["id"]], rev, "the next design", force=True)
    (root / "study.toml").write_text('[study]\nname = "demo"\ntop = "demo_top"\n'
                                     'flavor = "rtl"\n')
    d = dossier.build(root, lint=False)
    assert "(1 of them failed runs)" in dossier.markdown(d.brief)
    assert "1 failed run(s) were superseded by a later design revision" in \
        dossier.markdown(d.audit)
