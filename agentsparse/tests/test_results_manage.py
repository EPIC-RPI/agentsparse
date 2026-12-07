"""The commands that manage records after they are written (2026-11-25): nothing they do
may make evidence disappear or change its standing silently.

One test (or a few) per finding: supersede and the retract guard read "failed" as every
reader does (1); an export or a pack never replaces a records file (2); a torn last line is
never glued onto (3); a dry run makes the real run's checks (4); a record is appended once
and a retraction is final (5); vs-baseline names its baseline (6); one ``--where`` parser
(8); a bulk retraction is one write (9); validate's per-kind rules (10); ``--by`` stored as
the commit (11); exit codes (12); the migration's gate and swap (13); a csynth retraction
and ``import --dry-run`` (14); export scrubs host paths and other studies' names (7)."""

from __future__ import annotations

import getpass
import json
import os
import shutil
import subprocess
import threading
import time
from pathlib import Path

import pytest

from agentsparse import cli, results
from agentsparse.results import RecordError, conventions, records, retracts


@pytest.fixture(autouse=True)
def _cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


def make_study(root: Path, name: str = "demo", visibility: str = "open") -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "study.toml").write_text(f'[study]\nname = "{name}"\ntop = "demo_top"\n'
                                     f'visibility = "{visibility}"\n')
    return root


def add(root: Path, **kw) -> dict:
    kw.setdefault("link", "cost")
    kw.setdefault("tier", "synth_fpga")
    kw.setdefault("metrics", {"lut": 1})
    rec = results.record(root, **kw)
    results.append(root, rec)
    return rec


def _git(root: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(root), "-c", "user.email=t@t", "-c",
                           "user.name=t", *args], check=True, capture_output=True,
                          text=True).stdout.strip()


def git_study(root: Path) -> Path:
    make_study(root)
    _git(root, "init", "-q")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "start")
    return root


def later(root: Path) -> str:
    (root / "design.sv").write_text(f"// {time.time()}\n")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "later")
    return _git(root, "rev-parse", "--short", "HEAD")


def asp(*argv: str) -> int:
    return cli.main([str(a) for a in argv])


def records_file(root: Path) -> Path:
    return results.records_path(root)


# a timing miss and a failed proof, both stamped ok: true (as producers wrote before
# 2026-11-24): every reader reads them as failed (results.query.passed)
def negatives(root: Path) -> tuple[dict, dict]:
    wns = add(root, tier="route_fpga", metrics={"lut": 5, "wns_ns": -0.019},
              params={"K": 16, "clk_mhz": 300.0})
    cex = add(root, link="function", tier="formal", params={"K": 16},
              metrics={"counterexample": (1, "count"), "depth": (20, "cycles")},
              tools={"engine": "abc pdr"})
    return wns, cex


# ── 1. supersede and the retract guard: one pass rule ─────────────────────────────────────


def test_supersede_refuses_a_negative_result_stamped_ok_true(tmp_path, capsys):
    root = git_study(tmp_path / "s")
    good = add(root, params={"K": 8})
    wns, cex = negatives(root)
    rev = later(root)
    for rec in (wns, cex):  # by id
        with pytest.raises(RecordError, match="negative result"):
            results.supersede(root, [rec["id"]], rev, "newer design")
    for where in ("tier=formal", "params.K=16"):  # by expression
        assert asp("-C", root, "results", "supersede", "--where", where, "--by", rev,
                   "--reason", "x") == 1
        assert "negative result" in capsys.readouterr().err
    assert results.superseded(results.load(root)) == {}  # nothing appended
    assert results.supersede(root, [good["id"]], rev, "x")[0]["status"] == "retracted"
    # --force is the explicit way, and still works
    assert results.supersede(root, [wns["id"]], rev, "kept", force=True)[0]["status"] == \
        "retracted"


def test_bulk_retraction_guard_reads_failed_as_the_readers_do(tmp_path, capsys):
    """The guard was tested with ok: false only."""
    root = make_study(tmp_path / "s")
    add(root, params={"K": 8})
    wns, cex = negatives(root)
    assert asp("-C", root, "results", "retract", "--where", "params.K=16",
               "--reason", "broken") == 2
    err = capsys.readouterr().err
    assert wns["id"] in err and cex["id"] in err and "--include-failed" in err
    assert results.withdrawn(results.load(root)) == {}
    assert asp("-C", root, "results", "retract", "--where", "params.K=16", "--reason",
               "broken", "--include-failed") == 0
    assert set(results.withdrawn(results.load(root))) == {wns["id"], cex["id"]}


# ── 2. export and audit-pack never replace a records file ─────────────────────────────────


def test_export_and_audit_pack_never_overwrite_the_records_file(tmp_path, capsys):
    root = make_study(tmp_path / "s")
    good = add(root, params={"K": 8})
    add(root, params={"K": 9})
    results.retract(root, [good["id"]], "broken run")
    path = records_file(root)
    before = path.read_bytes()
    for out in (path, Path("results/records.jsonl"), root / "results" / "records.pre-v1.jsonl"):
        for flag in ([], ["--overwrite"]):  # the flag never applies to a records file
            assert asp("-C", root, "results", "export", "--out", out, *flag) == 2
            assert "records file" in capsys.readouterr().err
            assert asp("-C", root, "results", "audit-pack", "--out", out, *flag) == 2
            assert "records file" in capsys.readouterr().err
    assert path.read_bytes() == before
    assert not (root / "results" / "records.pre-v1.jsonl").exists()
    # another study's records file too
    other = make_study(tmp_path / "o", name="other")
    add(other)
    theirs = records_file(other).read_bytes()
    assert asp("-C", root, "results", "export", "--out", records_file(other),
               "--overwrite") == 2
    assert records_file(other).read_bytes() == theirs
    # an existing file needs --overwrite; with it, it is replaced
    dest = tmp_path / "e.jsonl"
    dest.write_text("keep me\n")
    assert asp("-C", root, "results", "export", "--out", dest) == 2
    assert dest.read_text() == "keep me\n"
    assert asp("-C", root, "results", "export", "--out", dest, "--overwrite") == 0
    assert "Not a copy of the records file" in capsys.readouterr().out
    assert len(dest.read_text().splitlines()) == 1


def test_export_writes_stored_lines_and_keeps_supersessions_with_superseded(tmp_path):
    root = git_study(tmp_path / "s")
    # a csynth estimate as written before est_hls: read as est_hls, stored at synth_fpga
    cs = add(root, tier="synth_fpga", estimated=True, metrics={"lut": 7},
             tools={"vitis_hls": "2023.2"}, params={"K": 4})
    assert results.load(root)[0]["tier"] == "est_hls"
    old = add(root, params={"K": 8})
    rev = later(root)
    results.supersede(root, [old["id"]], rev, "replaced")
    out = tmp_path / "e.jsonl"
    assert asp("-C", root, "results", "export", "--out", out) == 0
    lines = out.read_text().splitlines()
    stored = records_file(root).read_text().splitlines()
    assert lines == [stored[0]]  # byte for byte, at the stored tier
    assert json.loads(lines[0])["tier"] == "synth_fpga" and cs["id"] in lines[0]
    # with the superseded records, their supersession records: read alike in the copy
    assert asp("-C", root, "results", "export", "--out", out, "--overwrite",
               "--include-superseded") == 0
    copy = results.load(out)
    assert set(results.superseded(copy)) == {old["id"]}
    assert [r["id"] for r in results.active(copy)] == [cs["id"]]


# ── 3. a torn last line ───────────────────────────────────────────────────────────────────


def test_append_after_a_torn_line_writes_its_own_line(tmp_path, capsys):
    root = make_study(tmp_path / "s")
    a = add(root, params={"K": 1})
    b = add(root, params={"K": 2})
    path = records_file(root)
    full = path.read_bytes()
    path.write_bytes(full[: len(full) - 60])  # the last write cut short, no newline
    c = add(root, params={"K": 3})
    lines = path.read_text().splitlines()
    assert len(lines) == 3 and json.loads(lines[2]) == c  # not glued onto the fragment
    with pytest.raises(RecordError, match=r"records\.jsonl:2: not JSON.*asp results repair"):
        results.load(root)
    assert asp("-C", root, "results", "validate") == 1
    out = capsys.readouterr().out
    assert ":2: not JSON" in out and "2/3 records valid" in out
    # the way out: repair moves the fragment aside and names it in a record
    assert asp("-C", root, "results", "repair", "--dry-run") == 0
    assert path.read_text().splitlines() == lines
    capsys.readouterr()
    assert asp("-C", root, "results", "repair", "--reason", "killed sweep") == 0
    rows = results.load(root)
    assert [r["id"] for r in results.active(rows)] == [a["id"], c["id"]]
    side = list((root / "results").glob("records.torn-*.txt"))
    assert len(side) == 1 and lines[1] in side[0].read_text()
    assert results.kind_of(rows[-1]) == "migration" and side[0].name in rows[-1]["note"]
    capsys.readouterr()
    assert asp("-C", root, "results", "validate") == 0  # the side file's sha256 checked
    side[0].write_text("changed\n")
    assert asp("-C", root, "results", "validate") == 1
    assert b["id"] not in path.read_text()


# ── 4. a dry run makes every check the real run makes ────────────────────────────────────


def _outcome(root: Path, argv: list[str], capsys) -> tuple[int, list[str]]:
    code = asp("-C", root, "results", *argv)
    got = capsys.readouterr()
    ids = sorted(line.split()[2 if line.startswith("would ") else 1]
                 for line in got.out.splitlines()
                 if line.startswith(("would ", "retracted ", "superseded ")))
    return code, ids


def test_dry_run_and_real_run_agree(tmp_path, capsys):
    base = git_study(tmp_path / "base")
    good = add(base, params={"K": 8})
    other = add(base, params={"K": 9})
    gone = add(base, params={"K": 10})
    bad = add(base, params={"K": 11}, ok=False)
    wns, _ = negatives(base)
    (rx,) = results.retract(base, [gone["id"]], "broken")
    rev = later(base)
    cases = [
        ["retract", "ffffff", "--reason", "x"],                      # unknown suffix
        ["retract", "nothex!", "--reason", "x"],                     # malformed
        ["retract", "20990101T000000-abcdef", "--reason", "x"],      # unknown full id
        ["retract", rx["record"]["id"], "--reason", "x"],            # a retraction record
        ["retract", gone["id"], "--reason", "x"],                    # already retracted
        ["retract", good["id"], other["id"], "--reason", "x"],       # fine
        ["retract", "--where", "params.K=16", "--reason", "x"],     # failed as read
        ["supersede", "--where", "tier=synth_fpga", "--by", rev, "--reason", "x"],  # ok false
        ["supersede", good["id"], "--by", "nowhere", "--reason", "x"],  # unchecked --by
        ["supersede", good["id"], "--by", "HEAD~1", "--reason", "x"],   # not later
        ["supersede", good["id"], other["id"], "--by", rev, "--reason", "x"],  # fine
        ["supersede", bad["id"], "--by", rev, "--reason", "x", "--force"],
    ]
    for i, argv in enumerate(cases):
        dry, real = tmp_path / f"d{i}", tmp_path / f"r{i}"
        shutil.copytree(base, dry, symlinks=True)
        shutil.copytree(base, real, symlinks=True)
        d_code, d_ids = _outcome(dry, [*argv, "--dry-run"], capsys)
        assert records_file(dry).read_bytes() == records_file(base).read_bytes(), argv
        r_code, r_ids = _outcome(real, argv, capsys)
        assert (d_code, d_ids) == (r_code, r_ids), argv
    assert wns


def test_dry_run_makes_the_append_checks(tmp_path, capsys):
    """A retraction the real run's ``append`` refuses (here by a convention: a memory-model
    result's retraction copies its point, which names no memory preset, as a file written
    before the rule holds) is refused by the dry run too."""
    root = make_study(tmp_path / "s")
    path = records_file(root)
    path.parent.mkdir(parents=True)
    rec = results.record(root, link="behaviour", tier="sim_rtl", metrics={"cycles": 5},
                         harness="operator", params={"K": 8})
    path.write_text(json.dumps(rec) + "\n")  # as written before params.memory was required
    for flag in ([], ["--dry-run"]):
        assert asp("-C", root, "results", "retract", rec["id"], "--reason", "x", *flag) == 1
        assert "params.memory" in capsys.readouterr().err
    assert len(path.read_text().splitlines()) == 1


# ── 5. a record is appended once; a retraction is final ──────────────────────────────────


def test_a_record_is_appended_once(tmp_path, capsys):
    root = make_study(tmp_path / "s")
    rec = add(root, params={"K": 8})
    results.retract(root, [rec["id"]], "a mistake")
    with pytest.raises(RecordError, match="already a record of this file"):
        results.append(root, dict(rec))  # the contract's old "append the record again"
    assert len(results.load(root)) == 2
    with pytest.raises(RecordError, match="already a record"):
        records.append_all(root, [results.record(root, link="cost", tier="synth_fpga",
                                                 metrics={"lut": 2})] * 2)
    # a file that holds one twice anyway (a hand edit) is reported
    path = records_file(root)
    path.write_text(path.read_text() + path.read_text().splitlines()[0] + "\n")
    assert asp("-C", root, "results", "validate") == 1
    assert "is also the record of line 1" in capsys.readouterr().out


# ── 6. vs-baseline names its baseline ─────────────────────────────────────────────────────


def test_vs_baseline_says_which_of_two_baselines(tmp_path, capsys):
    root = make_study(tmp_path / "s")
    add(root, metrics={"lut": 120}, params={"K": 8}, tools={"vivado": "2023.2"})
    b1 = add(root, metrics={"lut": 50}, params={"K": 8}, role="baseline",
             tools={"vivado": "2023.2"})
    b2 = add(root, metrics={"lut": 500}, params={"K": 8}, role="baseline", variant="other",
             tools={"vivado": "2024.1"})
    assert asp("-C", root, "results", "vs-baseline", "--metric", "lut") == 0
    out = capsys.readouterr().out
    assert "baseline_n" in out and "| 2 |" in out
    assert "AMBIGUOUS" in out and b1["id"] in out and b2["id"] in out
    assert "variant -/other" in out and "vivado 2023.2/2024.1" in out
    (row,) = results.vs_baseline(results.load(root), "lut")
    assert row["baseline_id"] == b2["id"] and row["tools_differ"] == "vivado"
    assert row["baseline_ids"] == [b1["id"], b2["id"]]


# ── 8. one --where parser ─────────────────────────────────────────────────────────────────


def test_table_and_retract_read_where_alike(tmp_path, capsys):
    root = make_study(tmp_path / "s")
    a = add(root, params={"K": 8}, workload="w1")
    b = add(root, params={"K": 16}, workload="w2")
    c = add(root, params={"K": 16}, workload="w1", ok=False)

    def table(*where: str) -> tuple[int, list[str]]:
        argv = ["-C", root, "results", "table", "--json"]
        for w in where:
            argv += ["--where", w]
        code = asp(*argv)
        out = capsys.readouterr().out
        return code, sorted(r["id"] for r in json.loads(out)) if code == 0 else []

    def dry(*where: str) -> tuple[int, list[str]]:
        argv = ["-C", root, "results", "retract", "--reason", "x", "--dry-run",
                "--include-failed"]
        for w in where:
            argv += ["--where", w]
        return _outcome(root, argv[3:], capsys)

    for where in (["workload=w1"], ["K=16"], ["params.K=16", "workload=w1"], ["ok=false"],
                  ["unit=demo_top", "tier=synth_fpga"]):
        assert table(*where) == dry(*where), where
    assert table("workload=w1") == (0, sorted([a["id"], c["id"]]))
    assert table("ok=false") == (0, [c["id"]]) and table("ok=0")[0] == 1  # stored ok, text
    assert table("K=0x10")[0] == 1  # no integer parsing of the value
    clocked = add(root, params={"K": 32, "clk_mhz": 300.0})
    assert table("clk_mhz=300") == (0, [clocked["id"]]) == dry("clk_mhz=300")
    for where in (["K=8", "K=16"], ["include_retracted=1"], ["foo.bar=1"]):
        assert table(*where)[0] == 2, where  # refused: repeated, unknown field, section
        assert dry(*where)[0] == 2, where
    assert b


# ── 9. a bulk retraction is one write, and single ─────────────────────────────────────────


def test_bulk_retraction_is_one_write_and_fast(tmp_path, monkeypatch):
    root = make_study(tmp_path / "s")
    one = results.record(root, link="cost", tier="synth_fpga", metrics={"lut": 1})
    rows = [{**one, "id": f"20261101T000000-{i:06x}", "params": {"K": i}} for i in range(2000)]
    records_file(root).parent.mkdir(parents=True)
    records_file(root).write_text("".join(json.dumps(r) + "\n" for r in rows))
    writes = []
    real = os.write

    def counting(fd, data):
        writes.append(len(data))
        return real(fd, data)

    monkeypatch.setattr(records.os, "write", counting)
    t0 = time.monotonic()
    done = results.retract(root, [r["id"] for r in rows], "a broken sweep")
    assert time.monotonic() - t0 < 30
    assert len(writes) == 1 and sum(d["status"] == "retracted" for d in done) == 2000
    assert len(results.active(results.load(root))) == 0


def test_racing_retractions_of_one_record_append_one(tmp_path):
    root = make_study(tmp_path / "s")
    rec = add(root, params={"K": 8})
    start = threading.Barrier(4)
    plans: list = []
    real = retracts.load

    def load_then_wait(*a, **k):  # every call reads the file before any of them writes
        out = real(*a, **k)
        start.wait(timeout=10)
        return out

    retracts.load = load_then_wait
    try:
        ts = [threading.Thread(target=lambda: plans.append(
            results.retract(root, [rec["id"]], "broken"))) for _ in range(4)]
        for t in ts:
            t.start()
        for t in ts:
            t.join(timeout=30)
    finally:
        retracts.load = real
    assert len(results.retractions(results.load(root))[rec["id"]]) == 1
    assert sorted(p[0]["status"] for p in plans) == ["already", "already", "already",
                                                     "retracted"]


def test_one_id_twice_in_one_call_retracts_once(tmp_path):
    """An id given twice in one call is retracted once."""
    root = make_study(tmp_path / "s")
    rec = add(root, params={"K": 8})
    done = results.retract(root, [rec["id"], rec["id"][-6:]], "broken")
    assert [d["status"] for d in done] == ["retracted", "already"]
    assert len(results.load(root)) == 2


def test_append_holds_the_lock_and_follows_a_replaced_file(tmp_path):
    """An append waits for the lock, and a file replaced
    while it waited (the migration, repair) gets the record, not the replaced file."""
    root = make_study(tmp_path / "s")
    add(root, params={"K": 1})
    path = records_file(root)
    rec = results.record(root, link="cost", tier="synth_fpga", metrics={"lut": 2})
    import fcntl

    fd = os.open(path, os.O_RDWR)
    fcntl.flock(fd, fcntl.LOCK_EX)  # as the migration and repair hold it
    try:
        t = threading.Thread(target=results.append, args=(root, rec))
        t.start()
        time.sleep(0.5)
        assert t.is_alive() and rec["id"] not in path.read_text()  # it waits
        new = path.with_name("new.jsonl")
        new.write_bytes(path.read_bytes())
        os.replace(new, path)  # a new file, same lines, renamed over the old one
    finally:
        os.close(fd)
    t.join(timeout=10)
    assert [r["id"] for r in results.load(root)][-1] == rec["id"]


# ── 10. validate's per-kind rules ─────────────────────────────────────────────────────────


def _kind_rows(root: Path) -> dict[str, dict]:
    mk = lambda **kw: results.record(root, **{"link": "function", "tier": "sim_rtl",  # noqa: E731
                                              "metrics": {}, **kw})
    return {
        "formal both": mk(tier="formal", metrics={"counterexample": (1, "count"),
                                                  "proven": (1, "count")}),
        "formal none": mk(tier="formal", metrics={"depth": (20, "cycles")}),
        "formal ok false proven": mk(tier="formal", ok=False,
                                     metrics={"proven": (1, "count")}),
        "scenario": mk(tools={"scenario_run": "1"}, metrics={"bit_exact": False}),
        "program": mk(tier="fpga", tools={"program_run": "1", "halt": "TIMEOUT",
                                          "program_sha256": "ab"},
                      metrics={"calls": (1, "count"), "calls_planned": (9, "count")}),
        "engine": mk(tier="fpga", tools={"engine_run": "1"}, metrics={"cycles": 5}),
        "foreign": mk(tier="fpga", harness="foreign", link="behaviour",
                      metrics={"time_us": 3.0}),
        "fit": mk(link="cost", tier="route_fpga", tools={"fit": "region"},
                  metrics={"lut": 3, "routed": False}),
        "wns": mk(link="cost", tier="route_fpga", metrics={"lut": 3, "wns_ns": -0.5}),
    }


def test_validate_checks_ok_against_each_kind(tmp_path, capsys):
    root = make_study(tmp_path / "s")
    rows = _kind_rows(root)
    path = records_file(root)
    path.parent.mkdir(parents=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows.values()))
    assert asp("-C", root, "results", "validate") == 1
    out = capsys.readouterr().out
    assert f"5/{len(rows)} records valid" in out and "every reader takes it as passed" in out
    for n, name in enumerate(rows, 1):  # each one is reported
        assert f"records.jsonl:{n}: " in out, name
    for name, rec in rows.items():  # one finding at least each
        assert conventions.kind_problems(rec), name
    misread = {n for n, r in rows.items() if any(m for m, _ in conventions.kind_problems(r))}
    assert misread == {"formal none", "scenario", "program", "fit"}
    # a consistent record of each kind has none
    ok = results.record(root, link="function", tier="formal", metrics={"proven": (1, "count")})
    assert conventions.kind_problems(ok) == []
    assert conventions.kind_problems(retracts.retraction(rows["formal none"], "x", root)) == []


# ── 11. --by stored as the commit ─────────────────────────────────────────────────────────


def test_supersede_by_head_stores_the_commit(tmp_path, capsys):
    root = git_study(tmp_path / "s")
    rec = add(root, params={"K": 8})
    rev = later(root)
    assert asp("-C", root, "results", "supersede", rec["id"], "--by", "HEAD",
               "--reason", "newer") == 0
    assert f"by HEAD (commit {rev})" in capsys.readouterr().out
    (sup,) = results.superseded(results.load(root))[rec["id"]]
    assert sup["tools"]["superseded_by"] == rev and "(--by HEAD)" in sup["note"]


# ── 12. exit codes ────────────────────────────────────────────────────────────────────────


def test_typos_empty_answers_and_missing_files_do_not_exit_0(tmp_path, capsys):
    root = make_study(tmp_path / "s")
    add(root, params={"K": 8})
    nowhere = tmp_path / "nowhere.jsonl"
    for argv, code in ((["table", "--tier", "sim_rlt"], 2),
                       (["table", "--where", "params.KK=8"], 2),
                       (["table", "--where", "params.K=9"], 1),
                       (["vs-baseline", "--metric", "lutt"], 2),
                       (["vs-baseline", "--metric", "lut", "--tier", "nowhere"], 2),
                       (["vs-baseline", "--metric", "lut"], 0),
                       (["fidelity", "--metric", "lut", "--low", "synth_fpga", "--high",
                         "route_fpga"], 1),
                       (["table", "--records", nowhere], 2),
                       (["validate", "--records", nowhere], 2),
                       (["export", "--records", nowhere, "--out", tmp_path / "e.jsonl"], 2)):
        assert asp("-C", root, "results", *argv) == code, argv
        capsys.readouterr()
    assert not (tmp_path / "e.jsonl").exists()


# ── 13. the migration ─────────────────────────────────────────────────────────────────────


def test_migration_rewrites_in_place_and_keeps_unchanged_lines(tmp_path):
    import importlib.util
    import sys

    script = Path(__file__).resolve().parent.parent / "scripts" / "migrate_records_v1.py"
    spec = importlib.util.spec_from_file_location("migrate_records_v1", script)
    mig = importlib.util.module_from_spec(spec)
    sys.modules["migrate_records_v1"] = mig
    spec.loader.exec_module(mig)
    root = make_study(tmp_path / "s")
    rec = results.record(root, link="function", tier="sim_rtl", metrics={"vectors": 4})
    est = results.record(root, link="cost", tier="synth_fpga", estimated=True,
                         metrics={"lut": 3}, tools={"yosys": "0.40"})
    path = records_file(root)
    path.parent.mkdir(parents=True)
    # written as a hand or an older producer would: not the canonical separators
    text = json.dumps(rec, indent=None) + "\n" + json.dumps(est) + "\n"
    path.write_text(text)
    ino = path.stat().st_ino
    out = mig.migrate(root)
    assert out["status"] == "migrated", out
    assert path.stat().st_ino == ino  # rewritten in place (never renamed over)
    assert (root / "results" / "records.pre-v1.jsonl").read_text() == text
    lines = path.read_text().splitlines()
    assert lines[1] == text.splitlines()[0]  # unchanged: its exact line, not re-dumped
    assert json.loads(lines[2])["tier"] == "est_fpga"  # M3
    # a file holding one id twice is refused
    dup = make_study(tmp_path / "d")
    records_file(dup).parent.mkdir(parents=True)
    records_file(dup).write_text(text.splitlines()[0] + "\n" + text)
    assert mig.migrate(dup)["status"].startswith("refused: 1 id(s) appear twice")


# ── 14. a csynth record's retraction; import --dry-run ────────────────────────────────────


def test_retraction_of_a_csynth_record_copies_its_stored_tier(tmp_path):
    root = make_study(tmp_path / "s")
    cs = add(root, tier="synth_fpga", estimated=True, metrics={"lut": 7},
             tools={"vitis_hls": "2023.2"})
    (done,) = results.retract(root, [cs["id"]], "wrong part")
    assert done["record"]["tier"] == "synth_fpga"  # as stored, not the est_hls read view
    stored = json.loads(records_file(root).read_text().splitlines()[-1])
    assert stored["tier"] == "synth_fpga"
    assert results.load(root)[-1]["tier"] == "est_hls"  # read alike with its record


def test_import_dry_run_refuses_what_the_import_refuses(tmp_path):
    from test_import_provenance import _doc

    from agentsparse.bridge.evidence import import_documents

    root = make_study(tmp_path / "s")
    (root / "study.toml").write_text('[study]\nname = "demo"\ntop = "demo_top"\n'
                                     'framework = "0000000"\n')  # pinned elsewhere
    doc = _doc(tmp_path / "out" / "a.json", params={"k": 8})
    with pytest.raises(RecordError, match="pins this study"):
        import_documents(root, [doc])
    with pytest.raises(RecordError, match="pins this study"):
        import_documents(root, [doc], dry_run=True)
    assert not records_file(root).exists() and not (root / "results" / "imported").exists()


# ── 7. export scrubs host paths and other studies' names ──────────────────────────────────


def test_export_scrubs_host_paths_and_other_studies_names(tmp_path, capsys):
    cases = tmp_path / "cases"
    root = make_study(cases / "open-study", name="open-study")
    make_study(cases / "private-secretstudy", name="private-secretstudy",
               visibility="private")
    home = str(Path.home())
    user = getpass.getuser()
    planted = [f"{home}/work/cases/private-secretstudy/hw/unit.sv",
               f"/data/{user}/AgentSparse/build/opspa6/op_krnl.xclbin"]
    add(root, params={"K": 8, "capture": f"/data/{user}/AgentSparse/cap/frames.bin"},
        tools={"unit_study": planted[0].rsplit("/hw", 1)[0], "bitstream": planted[1],
               "study_commit:private-secretstudy": "abc1234"},
        note=f"ran the unit of private-secretstudy from {planted[0]}")
    add(root, params={"K": 9}, artifacts=[str(root / "build" / "x.json")])
    out = tmp_path / "e.jsonl"
    assert asp("-C", root, "results", "export", "--out", out) == 0
    text = out.read_text()
    # host paths of tools, note and artifacts are neutral since record(); the
    # first record's params and the names of other studies are what export scrubs
    assert "1 with host paths or other studies' names scrubbed" in capsys.readouterr().out
    assert "private-secretstudy" not in text and "secretstudy" not in text
    assert home not in text and f"/data/{user}" not in text and user not in text
    assert str(tmp_path) not in text and "build/x.json" in text  # study-relative
    rows = results.load(out)
    assert rows[0]["tools"]["study_commit:other-study-1"] == "abc1234"
    assert rows[0]["params"]["capture"] == "/data/<user>/AgentSparse/cap/frames.bin"
    # --allow-private is the only way to keep them
    assert asp("-C", root, "results", "export", "--out", out, "--overwrite",
               "--allow-private") == 0
    assert "private-secretstudy" in out.read_text()
    # the audit pack takes the names out too
    capsys.readouterr()
    assert asp("-C", root, "results", "audit-pack", "--json") == 0
    assert "private-secretstudy" not in capsys.readouterr().out


def test_export_and_pack_refuse_a_private_study_whatever_its_records_say(tmp_path, capsys):
    """A private study is refused whatever its records say (``append`` keeps a record's
    visibility the study's, so only a hand-written or copied file can differ)."""
    root = make_study(tmp_path / "p", name="p", visibility="private")
    path = records_file(root)
    path.parent.mkdir(parents=True)
    rec = results.record(None, link="cost", tier="synth_fpga", metrics={"lut": 1},
                         study="p", visibility="open", unit="u")
    path.write_text(json.dumps(rec) + "\n")
    assert asp("-C", root, "results", "export", "--out", tmp_path / "e.jsonl") == 1
    assert asp("-C", root, "results", "audit-pack") == 1
    assert "refusing" in capsys.readouterr().err and not (tmp_path / "e.jsonl").exists()


# ── repair and an older writer ────────────────────────────────────────────────────────────

# The append of an earlier framework (results/records.py before the repair marker, its file
# handling copied as it was): an
# older framework, as a pinned study runs it. It opens the path ONCE, then waits for the
# lock: whatever file the path names afterwards, it writes into the one it opened.
OLD_WRITER = r"""
import fcntl, json, os, sys
path, rid = sys.argv[1], sys.argv[2]
rec = json.loads(sys.argv[3])
line = (json.dumps(rec, separators=(",", ":"), sort_keys=False, allow_nan=False) + "\n").encode()
fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
print("opened", flush=True)
try:
    fcntl.flock(fd, fcntl.LOCK_EX)
    view = memoryview(line)
    while view:
        view = view[os.write(fd, view) :]
finally:
    os.close(fd)
print("appended", rid, flush=True)
"""


def _old_writer_during(monkeypatch, root: Path) -> dict:
    """Patch ``records.rewrite`` so an old-framework writer opens the file and waits for the
    lock just before the rewrite; returns what it did."""
    import sys

    rec = results.record(root, link="cost", tier="synth_fpga", metrics={"lut": 77},
                         params={"K": 77})
    real = records.rewrite
    seen: dict = {"rec": rec}

    def rewrite(fd, data, copy, *a, **k):
        p = subprocess.Popen([sys.executable, "-c", OLD_WRITER, str(records_file(root)),
                              rec["id"], json.dumps(rec)], stdout=subprocess.PIPE, text=True)
        assert p.stdout.readline().strip() == "opened"
        time.sleep(0.3)  # now blocked on the lock this process holds
        seen["proc"] = p
        return real(fd, data, copy, *a, **k)

    monkeypatch.setattr(records, "rewrite", rewrite)
    return seen


def test_a_repair_loses_no_record_of_an_older_writer(tmp_path, monkeypatch, capsys):
    """The rewrite is in place, so a writer of an
    older framework that opened the file before it lands after it."""
    root = make_study(tmp_path / "s")
    add(root, params={"K": 1})
    add(root, params={"K": 2})
    path = records_file(root)
    full = path.read_bytes()
    path.write_bytes(full[: len(full) - 60])  # a measurement's line torn
    seen = _old_writer_during(monkeypatch, root)
    assert asp("-C", root, "results", "repair") == 0
    out, _ = seen["proc"].communicate(timeout=30)
    assert f"appended {seen['rec']['id']}" in out
    assert seen["rec"]["id"] in path.read_text()  # not lost into a replaced file
    assert seen["rec"]["id"] in {r["id"] for r in results.load(root)}
    assert list((root / "results").glob("records.pre-repair-*.jsonl"))[0].read_bytes() == \
        full[: len(full) - 60]  # the whole file before, kept


def test_a_migration_loses_no_record_of_an_older_writer(tmp_path, monkeypatch):
    import importlib.util
    import sys

    script = Path(__file__).resolve().parent.parent / "scripts" / "migrate_records_v1.py"
    spec = importlib.util.spec_from_file_location("migrate_records_v1", script)
    mig = importlib.util.module_from_spec(spec)
    sys.modules["migrate_records_v1"] = mig
    spec.loader.exec_module(mig)
    root = make_study(tmp_path / "s")
    rec = results.record(root, link="cost", tier="synth_fpga", estimated=True,
                         metrics={"lut": 3}, tools={"yosys": "0.40"})
    records_file(root).parent.mkdir(parents=True)
    records_file(root).write_text(json.dumps(rec) + "\n")
    seen = _old_writer_during(monkeypatch, root)
    assert mig.migrate(root)["status"] == "migrated"
    out, _ = seen["proc"].communicate(timeout=30)
    assert f"appended {seen['rec']['id']}" in out
    rows = results.load(root)
    assert results.kind_of(rows[0]) == "migration" and rows[-1]["id"] == seen["rec"]["id"]


def test_a_short_write_leaves_nothing(tmp_path, monkeypatch):
    """A write cut short (ENOSPC) left 10 of 20 retractions and a torn line."""
    import errno

    root = make_study(tmp_path / "s")
    recs = [add(root, params={"K": i}) for i in range(20)]
    path = records_file(root)
    before = path.read_bytes()
    real = os.write

    def half_then_full(fd, data):
        n = real(fd, bytes(data[: len(data) // 2]))
        monkeypatch.setattr(records.os, "write", real)
        raise OSError(errno.ENOSPC, f"No space left on device (after {n} bytes)")

    monkeypatch.setattr(records.os, "write", half_then_full)
    with pytest.raises(OSError, match="No space"):
        results.retract(root, [r["id"] for r in recs], "a broken sweep")
    assert path.read_bytes() == before  # all or nothing, no torn line of our own
    monkeypatch.setattr(records.os, "write", half_then_full)
    with pytest.raises(OSError):
        results.append(root, results.record(root, link="cost", tier="synth_fpga",
                                            metrics={"lut": 1}))
    assert path.read_bytes() == before


def test_the_id_check_reads_a_lines_own_id_only(tmp_path):
    """A search that stops at the first quoted hit, and one that refuses any line quoting
    the id, both fail here, whatever does the search."""
    root = make_study(tmp_path / "s")
    one = results.record(root, link="cost", tier="synth_fpga", metrics={"lut": 1})
    a = {**one, "id": "20261101T000000-00000a"}
    quoting = {**one, "id": "20261101T000000-0000ab", "tools": {"of": a["id"]},
               "note": f"see {a['id']}", "artifacts": [f"record:{a['id']}"],
               "params": {"id": a["id"]}}
    free = "20261101T000000-0000ff"  # quoted by a record, never a record itself
    quoting_free = {**one, "id": "20261101T000000-0000fc", "tools": {"of": free},
                    "params": {"id": free}, "note": f'"{free}"'}
    records_file(root).parent.mkdir(parents=True)
    canon = lambda r: json.dumps(r, separators=(",", ":"))  # noqa: E731  (as append writes)
    records_file(root).write_text(json.dumps(quoting) + "\n" + canon(quoting_free) + "\n"
                                  + canon(a) + "\n")
    with pytest.raises(RecordError, match="already a record"):
        results.append(root, dict(a))  # its own line comes after a line quoting it
    results.append(root, {**one, "id": free})  # quoted only: not a record of the file
    assert results.load(root)[-1]["id"] == free
    with pytest.raises(RecordError, match="already a record"):
        results.append(root, {**one, "id": free})  # now it is
    # an append in place of the index: the file holds more lines than this process read
    b = {**one, "id": "20261101T000000-00000b"}
    with records_file(root).open("a") as fh:
        fh.write(json.dumps(b) + "\n")
    with pytest.raises(RecordError, match="already a record"):
        results.append(root, dict(b))
    # rewritten in place under the index (same inode, a line added at the head): read again
    c = {**one, "id": "20261101T000000-00000c"}
    text = records_file(root).read_text()
    with records_file(root).open("r+") as fh:
        fh.truncate(0)
        fh.write(canon(c) + "\n" + text)
    with pytest.raises(RecordError, match="already a record"):
        results.append(root, dict(c))


def test_repair_refuses_to_reinstate_silently(tmp_path, capsys):
    """A torn retraction line, repaired, brought the record it withdrew back
    as active with exit 0. Now repair names it, and refuses without --accept-reinstated."""
    root = make_study(tmp_path / "s")
    good = add(root, params={"K": 1})
    (done,) = results.retract(root, [good["id"]], "broken run, said at length in this note")
    later_rec = add(root, params={"K": 2})
    path = records_file(root)
    lines = path.read_text().splitlines()
    cut = lines[1][: lines[1].index("said at length")]  # the retraction, cut in its note
    path.write_text("\n".join([lines[0], cut, lines[2]]) + "\n")
    before = path.read_bytes()
    for flag in (["--dry-run"], []):
        assert asp("-C", root, "results", "repair", *flag) == 1
        out = capsys.readouterr().out
        assert "REINSTATED: 1 record(s)" in out and good["id"] in out and "refused" in out
    assert path.read_bytes() == before  # nothing written
    assert asp("-C", root, "results", "repair", "--accept-reinstated") == 0
    out = capsys.readouterr().out
    assert good["id"] in out
    rows = results.load(root)
    assert good["id"] in rows[-1]["note"] and "REINSTATED" in rows[-1]["note"]
    assert {r["id"] for r in results.active(rows)} == {good["id"], later_rec["id"]}
    assert done


def test_repair_of_a_line_of_unknown_kind_needs_the_flag(tmp_path, capsys):
    root = make_study(tmp_path / "s")
    a = add(root, params={"K": 1})
    results.retract(root, [a["id"]], "broken")
    path = records_file(root)
    lines = path.read_text().splitlines()
    path.write_text(lines[0] + "\n" + lines[1][:80])  # torn before it says what it is
    assert asp("-C", root, "results", "repair") == 1
    assert "cannot be shown to be measurements" in capsys.readouterr().out
    assert asp("-C", root, "results", "repair", "--accept-reinstated") == 0
    assert "of unknown kind" in results.load(root)[-1]["note"]


def test_repair_moves_json_that_is_not_a_record(tmp_path, capsys):
    """``{"hello": 1}`` was left in place and the file stayed unloadable."""
    root = make_study(tmp_path / "s")
    a = add(root, params={"K": 1})
    path = records_file(root)
    path.write_text(path.read_text() + '{"hello": 1}\n[1, 2]\n')
    with pytest.raises(RecordError):
        results.load(root)
    assert asp("-C", root, "results", "repair", "--accept-reinstated") == 0
    assert [r["id"] for r in results.active(results.load(root))] == [a["id"]]
    side = list((root / "results").glob("records.torn-*.txt"))[0].read_text()
    assert '{"hello": 1}' in side and "[1, 2]" in side


def test_repair_takes_the_lock(tmp_path, capsys):
    """Another process holding the lock makes repair wait."""
    import sys

    root = make_study(tmp_path / "s")
    add(root, params={"K": 1})
    path = records_file(root)
    path.write_bytes(path.read_bytes() + b'{"schema":1,"id":"x')
    holder = subprocess.Popen([sys.executable, "-c", (
        "import fcntl, os, sys, time\n"
        "fd = os.open(sys.argv[1], os.O_RDWR)\n"
        "fcntl.flock(fd, fcntl.LOCK_EX)\n"
        "print('locked', flush=True)\n"
        "time.sleep(1.5)\n"), str(path)], stdout=subprocess.PIPE, text=True)
    assert holder.stdout.readline().strip() == "locked"
    t0 = time.monotonic()
    assert asp("-C", root, "results", "repair", "--accept-reinstated") == 0
    assert time.monotonic() - t0 > 1.0  # it waited for the lock
    holder.wait(timeout=10)


def test_export_never_onto_a_records_file_named_otherwise(tmp_path, capsys):
    """Export never writes onto a records file under another name (a mutant of this check
    that compiles is killed here)."""
    root = make_study(tmp_path / "s")
    add(root, params={"K": 1})
    elsewhere = tmp_path / "data.jsonl"  # a records file outside any study
    shutil.copy(records_file(root), elsewhere)
    before = elsewhere.read_bytes()
    for flag in ([], ["--overwrite"]):
        assert asp("results", "export", "--records", elsewhere, "--out", elsewhere,
                   *flag) == 2
        assert "records file" in capsys.readouterr().err
    assert elsewhere.read_bytes() == before


def test_out_paths_resolved_dirs_streams(tmp_path, capsys):
    root = make_study(tmp_path / "s")
    add(root, params={"K": 1})
    second = root / "results" / "second.jsonl"
    second.write_text("keep\n")
    (tmp_path / "lnk").symlink_to(root / "results")
    assert asp("-C", root, "results", "export", "--out", tmp_path / "lnk" / "second.jsonl",
               "--overwrite") == 2  # through a link into a study's results/
    assert second.read_text() == "keep\n"
    capsys.readouterr()
    (tmp_path / "d").mkdir()
    assert asp("-C", root, "results", "export", "--out", tmp_path / "d", "--overwrite") == 2
    assert "is a directory" in capsys.readouterr().err
    assert not [p for p in tmp_path.rglob("*.tmp")]
    assert asp("-C", root, "results", "export", "--out", "-") == 0
    got = capsys.readouterr()
    assert json.loads(got.out.splitlines()[0])["params"] == {"K": 1}
    assert "exported 1 record" in got.err


def test_a_read_only_file_is_refused_alike_by_the_dry_run(tmp_path, capsys):
    if os.geteuid() == 0:
        pytest.skip("root writes a read-only file")
    root = make_study(tmp_path / "s")
    a = add(root, params={"K": 1})
    path = records_file(root)
    path.chmod(0o444)
    try:
        for flag in (["--dry-run"], []):
            assert asp("-C", root, "results", "retract", a["id"], "--reason", "x",
                       *flag) == 1
            err = capsys.readouterr().err
            assert "permission denied" in err and "Traceback" not in err
    finally:
        path.chmod(0o644)


def test_asp_project_where_is_the_one_parser(tmp_path, capsys):
    from test_project import FIXTURE

    study = tmp_path / "study"
    shutil.copytree(FIXTURE, study)
    path = records_file(study)
    path.write_text("".join(line + "\n" for line in path.read_text().splitlines()
                            if json.loads(line)["link"] != "projection"))
    argv = ["-C", study, "project", "memory_bound_stream", "--set", "channel_gbps=19.2",
            "--set", "channels=8", "--no-record"]
    assert asp(*argv, "--where", "params.BLOCK=4") == 0
    assert "1 point(s)" in capsys.readouterr().out
    assert asp(*argv, "--where", "BLOCK=4", "--where", "BLOCK=1") == 2
    assert "given twice" in capsys.readouterr().err


# ── scrub: each source of a name alone, glued names, hosts, the login ─────────────────────


def _export_text(root: Path, capsys) -> str:
    out = root.parent / f"{root.name}.export.jsonl"
    assert asp("-C", root, "results", "export", "--out", out, "--overwrite") == 0
    capsys.readouterr()
    return out.read_text()


def test_scrub_glued_and_case_variant_names_and_the_login(tmp_path, capsys):
    import socket

    cases = tmp_path / "cases"
    root = make_study(cases / "open-study", name="open-study")
    make_study(cases / "private-secretstudy", name="private-secretstudy", visibility="private")
    make_study(cases / "build", name="build")  # a sibling named like a common directory
    user = getpass.getuser()
    host = socket.gethostname().split(".")[0]
    fqdn = socket.getfqdn()
    domain = fqdn.split(".", 1)[1] if "." in fqdn else ""
    note = (f"runs private-secretstudy_v2 and cases-private-secretstudy/x and "
            f"Private-SecretStudy; file:///data/{user}/x; asked {user} on {host}"
            + (f" and otherhost.{domain}" if domain else ""))
    add(root, params={"K": 1}, note=note, artifacts=["build/x.json", "build/y/z.json"])
    text = _export_text(root, capsys)
    assert "secretstudy" not in text.lower()
    assert user not in text and "file:///data/<user>/x" in text
    if len(host) >= 3 and not host.startswith("localhost"):
        assert host not in text
    if domain:
        assert f"otherhost.{domain}" not in text
    rec = results.load(root.parent / "open-study.export.jsonl")[0]
    assert rec["artifacts"] == ["build/x.json", "build/y/z.json"]  # not the study `build`
    assert rec["study"] == "open-study"


def test_scrub_a_name_from_a_cases_path_alone(tmp_path, capsys):
    """No sibling, no unit_study, no study_commit key: the name is known from a
    ``cases/<name>`` path only, and is taken out of the note too."""
    root = make_study(tmp_path / "solo" / "s", name="s")
    add(root, params={"K": 1}, artifacts=["/elsewhere/cases/hidden-name/hw/a.sv"],
        note="compared with hidden-name_v2")
    text = _export_text(root, capsys)
    assert "hidden-name" not in text and "other-study-1" in text


def test_scrub_a_sibling_study_alone(tmp_path, capsys):
    """The name is known from a study directory beside this one only."""
    root = make_study(tmp_path / "cases" / "s", name="s")
    make_study(tmp_path / "cases" / "zz-sibling", name="zz-sibling")
    add(root, params={"K": 1}, note="the zz-sibling unit ran first")
    text = _export_text(root, capsys)
    assert "zz-sibling" not in text and "other-study-1" in text


# ── vs-baseline: the baseline at the candidate's own revision ─────────────────────────────


def _hand(root: Path, rows: list[dict]) -> None:
    records_file(root).parent.mkdir(parents=True, exist_ok=True)
    records_file(root).write_text("".join(json.dumps(r) + "\n" for r in rows))


def _at(rec: dict, i: int, package: str, **kw) -> dict:
    return {**rec, "id": f"20261101T00000{i}-00000{i}", "ts": f"2026-11-01T00:00:0{i}-0500",
            "source": {**rec["source"], "package": package}, **kw}


def test_vs_baseline_prefers_the_baseline_of_the_candidates_revision(tmp_path, capsys):
    root = make_study(tmp_path / "s")
    one = results.record(root, link="behaviour", tier="sim_rtl", metrics={"cycles": 100},
                         params={"K": 8}, harness="none")
    cand = _at(one, 1, "0.2.0.dev0+aaaaaaa")
    cyc = lambda v: {"cycles": {"value": v, "unit": "cycles"}}  # noqa: E731
    same = _at(one, 2, "0.2.0.dev0+aaaaaaa", role="baseline", metrics=cyc(200))
    newer = _at(one, 3, "0.2.0.dev0+bbbbbbb", role="baseline", metrics=cyc(400))
    _hand(root, [cand, same, newer])
    (row,) = results.vs_baseline(results.load(root), "cycles")
    assert (row["baseline_id"], row["baseline_rule"], row["ratio"]) == (same["id"],
                                                                         "same framework", 0.5)
    assert not row["cross_revision"] and row["baselines_differ"] == ""
    # without one at its revision: the latest, marked as of another revision
    _hand(root, [_at(cand, 4, "0.2.0.dev0+ccccccc"), same, newer])
    (row,) = results.vs_baseline(results.load(root), "cycles")
    assert (row["baseline_id"], row["baseline_rule"]) == (newer["id"], "latest")
    assert row["cross_revision"] and "cycles 200/400" in row["baselines_differ"]
    assert asp("-C", root, "results", "vs-baseline", "--metric", "cycles") == 0
    out = capsys.readouterr().out
    assert "AMBIGUOUS" in out and "rule: latest" in out and "cross_revision" in out


def test_the_dossier_marks_a_cross_revision_pair(tmp_path):
    from agentsparse import dossier

    root = make_study(tmp_path / "s")
    (root / "study.toml").write_text('[study]\nname = "demo"\ntop = "demo_top"\n'
                                     'flavor = "rtl"\n')
    one = results.record(root, link="cost", tier="synth_fpga", metrics={"lut": 120},
                         params={"K": 8, "clk_mhz": 300.0}, tools={"vivado": "2023.2"})
    base = _at(one, 2, "0.2.0.dev0+bbbbbbb", role="baseline", unit="pass_through",
               metrics={"lut": {"value": 60, "unit": "count"}})
    _hand(root, [_at(one, 1, "0.2.0.dev0+aaaaaaa"), base])
    audit = dossier.markdown(dossier.build(root, lint=False).audit)
    assert "120 / 60 (baseline of another revision)" in audit
    assert "120 / 60 (×2)" not in audit  # never the plain ratio
    _hand(root, [_at(one, 1, "0.2.0.dev0+bbbbbbb"), base])  # one revision: the ratio
    audit = dossier.markdown(dossier.build(root, lint=False).audit)
    assert "120 / 60 (×2)" in audit


def test_the_migration_says_m5_is_unchecked(tmp_path):
    """No pre-1.0 reader stamped default-activity, so the gate cannot check
    M5 against one; it says so instead of comparing the migration with itself."""
    import importlib.util
    import sys

    from test_migrate_records_v1 import legacy_rows
    from test_migrate_records_v1 import make_study as legacy_study

    script = Path(__file__).resolve().parent.parent / "scripts" / "migrate_records_v1.py"
    spec = importlib.util.spec_from_file_location("migrate_records_v1", script)
    mig = importlib.util.module_from_spec(spec)
    sys.modules["migrate_records_v1"] = mig
    spec.loader.exec_module(mig)
    root = legacy_study(tmp_path / "s", legacy_rows())
    out = mig.migrate(root, dry_run=True)
    assert out["gate"] == [] and any(u.startswith("M5:") for u in out["unchecked"])
    assert "NOT CHECKED: M5" in mig._row(out)
    assert not hasattr(mig._readers(), "power_read")  # every frozen reader is a copy


def test_scrub_keeps_the_studys_own_name_that_holds_another(tmp_path, capsys):
    """The study's own name is never rewritten, also when another study's name is part of
    it (``kv-writer`` in ``kv-writer-v2``)."""
    root = make_study(tmp_path / "cases" / "kv-writer-v2", name="kv-writer-v2")
    make_study(tmp_path / "cases" / "kv-writer", name="kv-writer")
    add(root, params={"K": 1}, note="kv-writer-v2 against kv-writer")
    _export_text(root, capsys)
    rec = results.load(tmp_path / "cases" / "kv-writer-v2.export.jsonl")[0]
    assert rec["study"] == "kv-writer-v2" and rec["note"] == "kv-writer-v2 against other-study-1"


# ── revisions, rewrites and the index ─────────────────────────────────────────────────────


def test_an_engine_runs_baseline_of_its_own_bitstream_is_not_cross_revision(tmp_path):
    """An engine run's point holds its bitstream, and
    ``staleness.revisions`` gives every engine run of another unit revision a key of its
    own, so the design revision is not compared for it."""
    root = make_study(tmp_path / "s")
    one = results.record(root, link="behaviour", tier="fpga", metrics={"cycles": 100},
                         params={"K": 8}, tools={"engine_run": "1", "xclbin_sha256": "ab"})
    cyc = {"cycles": {"value": 300, "unit": "cycles"}}
    rows = [_at(one, 1, "0.2.0.dev0+aaaaaaa"),
            _at(one, 2, "0.2.0.dev0+aaaaaaa", role="baseline", metrics=cyc)]
    per_record = lambda r: f"unit of {r['id']}"  # noqa: E731  (as staleness keys engine runs)
    (row,) = results.vs_baseline(rows, "cycles", revision=per_record)
    assert row["baseline_id"] == rows[1]["id"] and not row["cross_revision"]
    plain = [{**r, "tools": {}} for r in rows]  # not an engine run: the design is compared
    (row,) = results.vs_baseline(plain, "cycles", revision=per_record)
    assert row["cross_revision"]


def test_the_same_revision_beats_the_same_framework(tmp_path):
    """Mutant B1: with a baseline at the candidate's framework only and one at its framework
    and design, the second is taken (``same revision``), though the first is newer."""
    root = make_study(tmp_path / "s")
    one = results.record(root, link="behaviour", tier="sim_rtl", metrics={"cycles": 100},
                         params={"K": 8})
    cyc = lambda v: {"cycles": {"value": v, "unit": "cycles"}}  # noqa: E731
    fw = "0.2.0.dev0+aaaaaaa"
    cand = _at(one, 1, fw, note="d1")
    both = _at(one, 2, fw, role="baseline", metrics=cyc(200), note="d1")
    fw_only = _at(one, 3, fw, role="baseline", metrics=cyc(400), note="d2")
    design = lambda r: r["note"]  # noqa: E731
    (row,) = results.vs_baseline([cand, both, fw_only], "cycles", revision=design)
    assert (row["baseline_id"], row["baseline_rule"], row["ratio"]) == (both["id"],
                                                                         "same revision", 0.5)


CHILD = r"""
import os, signal, sys
mode, how, root = sys.argv[1], sys.argv[2], sys.argv[3]
real_trunc, real_write = os.ftruncate, os.write
on = []
def trunc(fd, n):
    real_trunc(fd, n)
    if n == 0:
        if how == "truncate":
            os.kill(os.getpid(), signal.SIGKILL)
        on.append(1)
def write(fd, data):
    if not on:
        return real_write(fd, data)
    data = bytes(data)
    cut = data.index(b"\n") + 1 + (0 if how == "line" else 12)
    real_write(fd, data[:cut])
    os.fsync(fd)
    os.kill(os.getpid(), signal.SIGKILL)
os.ftruncate, os.write = trunc, write
if mode == "repair":
    from agentsparse import cli
    cli.main(["-C", root, "results", "repair", "--accept-reinstated"])
else:
    import importlib.util
    spec = importlib.util.spec_from_file_location("migrate_records_v1", sys.argv[4])
    mig = importlib.util.module_from_spec(spec)
    sys.modules["migrate_records_v1"] = mig
    spec.loader.exec_module(mig)
    mig.migrate(root)
"""


@pytest.mark.parametrize("how", ["truncate", "line", "mid"])
@pytest.mark.parametrize("mode", ["repair", "migrate"])
def test_a_killed_rewrite_is_refused_until_restored(tmp_path, capsys, mode, how):
    """A kill inside the in-place rewrite (after the truncate, at
    a line boundary, mid-line) left an empty, short or torn file that validated. Now the
    marker makes every reader refuse; ``repair --restore`` puts the original back byte for
    byte, and a re-run completes."""
    import importlib.util
    import sys

    repo = Path(__file__).resolve().parent.parent
    script = repo / "scripts" / "migrate_records_v1.py"
    root = make_study(tmp_path / "s")
    path = records_file(root)
    if mode == "repair":
        for k in range(4):
            add(root, params={"K": k})
        path.write_bytes(path.read_bytes()[:-60])  # a measurement torn
    else:
        rows = [results.record(root, link="cost", tier="synth_fpga", estimated=True,
                               metrics={"lut": k}, tools={"yosys": "0.40"}, params={"K": k})
                for k in range(4)]
        path.parent.mkdir(parents=True)
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    original = path.read_bytes()
    child = subprocess.run([sys.executable, "-c", CHILD, mode, how, str(root), str(script)],
                           env={**os.environ, "PYTHONPATH": str(repo),
                                "PYTHONDONTWRITEBYTECODE": "1"}, capture_output=True,
                           text=True, timeout=120)
    assert child.returncode == -9, child.stderr
    assert path.read_bytes() != original  # empty, short or torn
    with pytest.raises(RecordError, match="interrupted rewrite"):
        results.load(root)
    assert records.marker_path(path).exists()
    with pytest.raises(RecordError, match="interrupted rewrite"):
        results.append(root, results.record(root, link="cost", tier="synth_fpga",
                                            metrics={"lut": 1}))
    capsys.readouterr()
    for argv in (["validate"], ["table"], ["repair", "--accept-reinstated"],
                 ["retract", "ffffff", "--reason", "x", "--dry-run"]):
        assert asp("-C", root, "results", *argv) != 0, argv
        got = capsys.readouterr()
        assert "interrupted rewrite" in got.out + got.err, argv
    spec = importlib.util.spec_from_file_location("migrate_records_v1", script)
    mig = importlib.util.module_from_spec(spec)
    sys.modules["migrate_records_v1"] = mig
    spec.loader.exec_module(mig)
    assert "interrupted rewrite" in mig.migrate(root)["status"]
    assert asp("-C", root, "results", "repair", "--restore") == 0
    again = ("asp results repair --accept-reinstated" if mode == "repair" else
             f"python scripts/migrate_records_v1.py {root}")
    assert f"Now run the interrupted command again ({again})" in capsys.readouterr().out
    assert path.read_bytes() == original and not records.marker_path(path).exists()
    left = sorted(p.name for p in path.parent.iterdir())
    if how == "mid":  # the interrupted write's own last line, set aside, named
        assert left[0] == "records.jsonl" and len(left) == 2 and \
            left[1].startswith("records.restore-fragments-")
    else:
        assert left == ["records.jsonl"]
    if mode == "repair":
        assert asp("-C", root, "results", "repair", "--accept-reinstated") == 0
        assert len(results.active(results.load(root))) == 3
    else:
        assert mig.migrate(root)["status"] == "migrated"
        assert results.kind_of(results.load(root)[0]) == "migration"


def test_a_complete_retraction_that_is_not_a_record_counts_as_reinstating(tmp_path, capsys):
    """Mutant D3: a whole retraction line that fails the schema (here an unknown field, and
    its target written with a JSON escape, so no text search sees it) is moved aside by
    repair; the record it withdrew is found by comparing the active sets."""
    root = make_study(tmp_path / "s")
    a = add(root, params={"K": 1})
    (done,) = results.retract(root, [a["id"]], "broken")
    path = records_file(root)
    lines = path.read_text().splitlines()
    rx = json.loads(lines[1])
    rx["extra_field"] = 1
    text = json.dumps(rx, separators=(",", ":")).replace(f"retracts:{a['id'][0]}",
                                                        "retracts:\\u00" + f"{ord(a['id'][0]):x}")
    assert f"retracts:{a['id']}" not in text and json.loads(text)["artifacts"] == rx["artifacts"]
    path.write_text(lines[0] + "\n" + text + "\n")
    assert asp("-C", root, "results", "repair", "--accept-reinstated") == 0
    assert "REINSTATED: 1 record(s)" in capsys.readouterr().out
    assert a["id"] in results.load(root)[-1]["note"]
    assert done


def test_the_index_sees_an_edit_in_place_of_the_same_size(tmp_path):
    """An id changed in a middle line by a hand
    edit that keeps the size; the index is read again (the file changed without growing)."""
    root = make_study(tmp_path / "s")
    one = results.record(root, link="cost", tier="synth_fpga", metrics={"lut": 1})
    rows = [{**one, "id": f"20261101T000000-{i:06x}"} for i in range(20)]
    path = records_file(root)
    path.parent.mkdir(parents=True)
    path.write_text("".join(json.dumps(r, separators=(",", ":")) + "\n" for r in rows))
    results.append(root, {**one, "id": "20261101T000001-00aaaa"})  # the index is built
    time.sleep(0.01)
    edited = path.read_text().replace(rows[10]["id"], "20261101T000000-0000ff")
    with path.open("r+") as fh:
        fh.write(edited)  # same size, same inode, same first and last kilobyte
    with pytest.raises(RecordError, match="already a record"):
        results.append(root, {**one, "id": "20261101T000000-0000ff"})


def test_scrub_second_pass_cases(tmp_path, capsys):
    """``<login>_tmp``; a URL's path keeps its shape; a sibling
    named with a plain word is not rewritten in prose; the study's own name glued is kept."""
    user = getpass.getuser()
    cases = tmp_path / "cases"
    root = make_study(cases / "kv-writer-large", name="kv-writer-large")
    make_study(cases / "kv-writer", name="kv-writer")
    make_study(cases / "model", name="model")
    add(root, params={"K": 1},
        note=(f"{user}_tmp at http://h/home/{user}/y; the model failed; "
              "kv-writer-large_v2 beside kv-writer"))
    text = _export_text(root, capsys)
    note = json.loads(text.splitlines()[0])["note"]
    assert note == ("<user>_tmp at http://h/home/<user>/y; the model failed; "
                    "kv-writer-large_v2 beside other-study-1")


def test_restore_checks_the_copy(tmp_path, capsys):
    """``repair --restore`` writes nothing back when the copy is not the size and sha256
    the marker names, and nothing at all without a marker."""
    import sys

    repo = Path(__file__).resolve().parent.parent
    root = make_study(tmp_path / "s")
    for k in range(3):
        add(root, params={"K": k})
    path = records_file(root)
    assert asp("-C", root, "results", "repair", "--restore") == 1  # no marker
    assert "nothing to restore" in capsys.readouterr().err
    path.write_bytes(path.read_bytes()[:-60])
    subprocess.run([sys.executable, "-c", CHILD, "repair", "line", str(root), ""],
                   env={**os.environ, "PYTHONPATH": str(repo), "PYTHONDONTWRITEBYTECODE": "1"},
                   capture_output=True, timeout=120)
    copy = next((root / "results").glob("records.pre-repair-*.jsonl"))
    copy.write_bytes(copy.read_bytes() + b"x")
    short = path.read_bytes()
    assert asp("-C", root, "results", "repair", "--restore") == 1
    assert "not the size and sha256" in capsys.readouterr().err
    assert path.read_bytes() == short and records.marker_path(path).exists()


def test_an_append_waiting_for_the_lock_refuses_a_rewrite_killed_meanwhile(tmp_path):
    """Mutant K7: the marker may appear while an append waits for the lock (a rewrite
    killed while holding it); the append, checked before it waited, checks again."""
    import fcntl

    root = make_study(tmp_path / "s")
    add(root, params={"K": 1})
    path = records_file(root)
    rec = results.record(root, link="cost", tier="synth_fpga", metrics={"lut": 2})
    errors: list = []
    fd = os.open(path, os.O_RDWR)
    fcntl.flock(fd, fcntl.LOCK_EX)
    try:
        def run():
            try:
                results.append(root, rec)
            except RecordError as exc:
                errors.append(exc)
        t = threading.Thread(target=run)
        t.start()
        time.sleep(0.5)  # past its first check, waiting for the lock
        records.marker_path(path).write_text(json.dumps({"copy": "c.jsonl"}) + "\n")
    finally:
        os.close(fd)
    t.join(timeout=10)
    assert errors and "interrupted rewrite" in str(errors[0])
    assert rec["id"] not in path.read_text()


def test_the_dossier_marks_a_pair_of_two_design_revisions(tmp_path):
    """Mutant R1: the dossier passes the design revision (as ``asp results vs-baseline``):
    a baseline measured on another revision of the design, same framework, is marked."""
    from agentsparse import dossier

    root = git_study(tmp_path / "s")
    (root / "study.toml").write_text('[study]\nname = "demo"\ntop = "demo_top"\n'
                                     'flavor = "rtl"\n')
    (root / "hw").mkdir()
    (root / "hw" / "a.sv").write_text("module a; endmodule\n")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "design 1")
    add(root, metrics={"lut": 120}, params={"K": 8, "clk_mhz": 300.0},
        tools={"vivado": "2023.2"})
    (root / "hw" / "a.sv").write_text("module a; wire w; endmodule\n")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "design 2")
    add(root, metrics={"lut": 60}, params={"K": 8, "clk_mhz": 300.0}, role="baseline",
        unit="pass_through", tools={"vivado": "2023.2"})
    audit = dossier.markdown(dossier.build(root, lint=False).audit)
    assert "120 / 60 (baseline of another revision)" in audit and "120 / 60 (×2)" not in audit


def test_the_contract_expectation_takes_no_cross_revision_ratio(tmp_path):
    """Mutant R2: ``dossier.boundary.measured_ratios`` (the contract's expected factors)
    leaves out a pair whose baseline ran on another revision."""
    from agentsparse.dossier import boundary

    root = make_study(tmp_path / "s")
    one = results.record(root, link="cost", tier="synth_fpga", metrics={"lut": 120},
                         params={"K": 8, "clk_mhz": 300.0}, tools={"vivado": "2023.2"})
    base = _at(one, 2, "0.2.0.dev0+bbbbbbb", role="baseline",
               metrics={"lut": {"value": 60, "unit": "count"}})
    for pkg, want in (("0.2.0.dev0+bbbbbbb", 1), ("0.2.0.dev0+aaaaaaa", 0)):
        rows = [_at(one, 1, pkg), base]
        assert len(boundary.measured_ratios("lut", rows, lambda r: True)) == want, pkg



def test_restore_checks_the_copys_sha256_at_its_size(tmp_path, capsys):
    """A copy altered without changing its size is refused,
    and the refusal names the ways out."""
    import sys

    repo = Path(__file__).resolve().parent.parent
    root = make_study(tmp_path / "s")
    for k in range(3):
        add(root, params={"K": k})
    path = records_file(root)
    path.write_bytes(path.read_bytes()[:-60])
    subprocess.run([sys.executable, "-c", CHILD, "repair", "line", str(root), ""],
                   env={**os.environ, "PYTHONPATH": str(repo), "PYTHONDONTWRITEBYTECODE": "1"},
                   capture_output=True, timeout=120)
    copy = next((root / "results").glob("records.pre-repair-*.jsonl"))
    body = bytearray(copy.read_bytes())
    body[10] = ord("X") if body[10] != ord("X") else ord("Y")  # same size, other bytes
    copy.write_bytes(bytes(body))
    short = path.read_bytes()
    assert asp("-C", root, "results", "repair", "--restore") == 1
    err = capsys.readouterr().err
    assert "not the size and sha256" in err and "git history" in err and "remove" in err
    assert path.read_bytes() == short and records.marker_path(path).exists()


@pytest.mark.parametrize("how", ["truncate", "mid"])
def test_restore_keeps_a_record_an_older_writer_appended_meanwhile(tmp_path, capsys, how):
    """Repair killed inside its rewrite; a writer of an older
    framework (the append before the repair marker, which knows no marker) appends into the damaged
    file and prints "appended"; the restore puts the copy back AND that record after it."""
    import sys

    repo = Path(__file__).resolve().parent.parent
    root = make_study(tmp_path / "s")
    for k in range(3):
        add(root, params={"K": k})
    path = records_file(root)
    path.write_bytes(path.read_bytes()[:-60])
    original = path.read_bytes()
    env = {**os.environ, "PYTHONPATH": str(repo), "PYTHONDONTWRITEBYTECODE": "1"}
    child = subprocess.run([sys.executable, "-c", CHILD, "repair", how, str(root), ""],
                           env=env, capture_output=True, timeout=120)
    assert child.returncode == -9
    rec = results.record(root, link="cost", tier="synth_fpga", metrics={"lut": 77},
                         params={"K": 77})
    old = subprocess.run([sys.executable, "-c", OLD_WRITER, str(path), rec["id"],
                          json.dumps(rec)], capture_output=True, text=True, timeout=60)
    assert f"appended {rec['id']}" in old.stdout
    capsys.readouterr()
    assert asp("-C", root, "results", "repair", "--restore") == 0
    out = capsys.readouterr().out
    assert f"kept 1 record(s) appended during the interruption: {rec['id']}" in out
    text = path.read_bytes()
    assert text.startswith(original) and rec["id"].encode() in text[len(original):]
    if how == "mid":  # the interrupted write's own fragment, set aside and named
        assert "fragment(s) of the interrupted write in records.restore-fragments-" in out
    assert asp("-C", root, "results", "repair", "--accept-reinstated") == 0  # the re-run
    assert rec["id"] in {r["id"] for r in results.active(results.load(root))}


def test_a_dry_run_handed_rows_refuses_on_the_marker(tmp_path):
    """Mutant K6: an API dry run given the rows it already read loads nothing, so
    ``records.check`` itself refuses while a rewrite's marker exists."""
    root = make_study(tmp_path / "s")
    a = add(root, params={"K": 1})
    rows = results.load(root)
    records.marker_path(records_file(root)).write_text(json.dumps({"copy": "c.jsonl"}) + "\n")
    with pytest.raises(RecordError, match="interrupted rewrite"):
        results.retract(root, [a["id"]], "x", dry_run=True, rows=rows)
