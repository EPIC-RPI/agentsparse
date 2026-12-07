"""The slice-layout sweep of the memory-path harness (``harness/memory_path/slices``): the
job generator's addressing per layout, tiers, lengths and coalescing, the sweep lists, and
the runner's rows, resume and card loop with the host faked. Simulator-free; one short
simulation runs where Verilator is present."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from agentsparse.harness.memory_path.host import protocol
from agentsparse.harness.memory_path.model import config, index_gather
from agentsparse.harness.memory_path.slices import jobs, run, sweep

P2 = config.params({"OUT_BEATS": 2})


def _slices(layout: str, granule: int, pool: int = 64) -> list[list[int]]:
    """Offsets of the four slices of pages 0..3 of a pool."""
    sh = jobs.Shape(layout, granule, pool)
    return [[sh.slice_offset(p, s) for s in range(jobs.SLICES)] for p in range(4)]


def test_layout_addressing_and_banks():
    # contig: a page is 4 G bytes back to back
    assert _slices("contig", 1024)[1] == [4096, 5120, 6144, 7168]
    # regions: four regions of N G bytes (whole 16 KiB periods): one bank per page
    reg = _slices("regions", 512, pool=64)
    assert reg[0] == [0, 32768, 65536, 98304]
    assert all(len({jobs.bank_of(o) for o in page}) == 1 for page in reg)
    # regions_skew: region s moved by s x 4 KiB: four banks per page
    skew = _slices("regions_skew", 512, pool=64)
    assert skew[0] == [0, 32768 + 4096, 65536 + 8192, 98304 + 12288]
    assert all(len({jobs.bank_of(o) for o in page}) == 4 for page in skew)
    # rowtile: the slices of a page in one 16 KiB block, 4 KiB apart
    tile = _slices("rowtile", 512)
    assert tile[0] == [0, 4096, 8192, 12288] and tile[1] == [512, 4608, 8704, 12800]
    assert all(max(page) // 16384 == min(page) // 16384 for page in tile)
    assert _slices("rowtile", 4096) == _slices("contig", 4096)
    # every slice of every page is distinct, within the stream's area
    for lay in jobs.LAYOUTS:
        for g in (128, 512, 4096):
            sh = jobs.Shape(lay, g, 32)
            offs = {sh.slice_offset(p, s) for p in range(32) for s in range(4)}
            assert len(offs) == 128 and max(offs) + g <= sh.area()
    # contig pages of 16 KiB all start on bank 0; one bank page of padding spreads them
    assert {jobs.bank_of(jobs.Shape("contig", 4096, 64).slice_offset(p, 0))
            for p in range(64)} == {0}
    assert len({jobs.bank_of(jobs.Shape("contig_pad", 4096, 64).slice_offset(p, 0))
                for p in range(64)}) == 16
    assert jobs.Shape("contig_pad", 1024, 8).slice_offset(2, 1) == 2 * 5120 + 1024
    with pytest.raises(ValueError):
        jobs.Shape("contig", 768, 8)
    with pytest.raises(ValueError):
        jobs.Shape("diagonal", 512, 8)


def test_tiers_and_query_bytes():
    assert jobs.tier_counts(8, jobs.MIXES["even"]) == [2, 2, 2, 2]
    assert jobs.tier_counts(8, jobs.MIXES["low"]) == [1, 1, 2, 4]
    assert sum(jobs.tier_counts(17, jobs.MIXES["high"])) == 17
    assert jobs.slices_per_page(4, jobs.MIXES["even"]) == [4, 3, 2, 1]
    assert jobs.query_bytes(32, "even", 1024) == 32 * 2.5 * 1024
    assert jobs.query_bytes(8, "8bit", 512) == 8 * 4 * 512
    assert jobs.mix_of([0.5, 0.5, 0, 0]) == (0.5, 0.5, 0.0, 0.0)
    with pytest.raises(ValueError):
        jobs.mix_of([0.5, 0.6, 0, 0])


def test_plan_lengths_turns_and_streams():
    one = jobs.plan({"layout": "contig", "granule": 1024, "pages": 8, "mix": "8bit",
                     "queries": 1})
    assert len(one.offsets) == one.query_blocks == 8 * 4 * 2 and one.queries == 1
    # a page read at k slices: k G contiguous bytes from the page start, slice 0 first
    first = one.offsets[:8]
    assert first == [first[0] + 512 * i for i in range(8)]
    steady = jobs.plan({"layout": "regions", "granule": 2048, "pages": 32, "streams": 4})
    assert len(steady.offsets) == jobs.DEFAULT_N
    area = jobs.Shape("regions", 2048, jobs.DEFAULT_POOL).area()
    owners = [o // area for o in steady.offsets]
    assert owners[:8] == [0, 1, 2, 3, 0, 1, 2, 3]  # request by request
    by_slice = jobs.plan({"layout": "contig", "granule": 2048, "pages": 32, "streams": 2,
                          "turn": "slice"})
    owners = [o // jobs.Shape("contig", 2048, 256).area() for o in by_slice.offsets]
    assert owners[:8] == [0, 0, 0, 0, 1, 1, 1, 1]  # a 2 KiB slice = 4 requests per turn
    with pytest.raises(ValueError):  # 8 streams x one whole 8-bit query of 128 x 4 KiB
        jobs.plan({"granule": 4096, "pages": 128, "mix": "8bit", "streams": 8, "queries": 1})
    with pytest.raises(ValueError):
        jobs.plan({"pages": 300})  # above the pool
    a = jobs.plan({"layout": "contig", "granule": 512, "seed": 3})
    b = jobs.plan({"layout": "contig", "granule": 512, "seed": 3})
    assert a.offsets == b.offsets


def test_job_is_a_valid_index_gather_job_and_coalesces_below_a_burst():
    j = protocol.build_job("mp_index_gather", {"layout": "regions_skew", "granule": 1024,
                                               "pages": 16, "mix": "even", "streams": 2},
                           P2, sweep.JOB_REF)
    assert j.point["pattern"] == "slices" and j.point["n"] == 1024
    assert all(beats == 16 for _, beats in j.requests) and len(j.requests) == 1024
    pl = jobs.plan(j.point)
    assert [a for a, _ in j.requests] == pl.offsets
    # 128 B slices of a contig page are adjacent: one request per page read
    sub = protocol.build_job("mp_index_gather", {"layout": "contig", "granule": 128,
                                                 "pages": 8, "mix": "8bit", "queries": 1},
                             P2, sweep.JOB_REF)
    assert len(sub.requests) == 8 and {b for _, b in sub.requests} == {16}
    # ... and separate requests in regions
    reg = protocol.build_job("mp_index_gather", {"layout": "regions", "granule": 128,
                                                 "pages": 8, "mix": "8bit", "queries": 1},
                             P2, sweep.JOB_REF)
    assert len(reg.requests) == 32 and {b for _, b in reg.requests} == {4}
    exp = index_gather.output(reg.image, reg.table, 4, P2)
    assert reg.expected.startswith(exp)


def test_sweep_lists():
    pts = sweep.points()
    keys = [sweep.key(p) for p in pts]
    assert len(set(keys)) == len(keys)
    fams = {sweep.family_of(p) for p in pts}
    assert fams == set(sweep.FAMILIES) - {"control"}
    for p in pts:
        assert len(jobs.plan(p).offsets) <= jobs.MAX_REQUESTS
    assert not any(p["layout"] == "rowtile" and p["granule"] == 4096 for p in pts)
    card = sweep.card_specs()
    ck = [sweep.spec_key(s) for s in card]
    assert len(set(ck)) == len(ck)
    assert ck[0] == "control:scattered4" and ck[-1] == "control:regions4bank#rep1"
    assert all(s.get("with_baseline") for s in card if not s.get("control"))
    sim = sweep.sim_specs()
    assert len(sim) == len(pts) + len(sweep.CONTROLS)
    assert all(s.get("with_baseline") for s in sim if sweep.spec_family(s) == "query")
    # the committed lists the card and simulation ran are the sweep's (`run points`)
    here = Path(run.HERE)
    assert json.loads((here / "points_card.json").read_text()) == card
    assert json.loads((here / "points_sim.json").read_text()) == sim
    pad = sweep.pad_card_specs()
    assert json.loads((here / "points_pad_card.json").read_text()) == pad
    pk = [sweep.spec_key(s) for s in pad]
    assert len(set(pk)) == len(pk)
    # every contig point of the follow-up is a second run of a first-sweep point
    first = {sweep.key(p) for p in sweep.points()}
    assert all(sweep.key(s["point"]) in first for s in pad
               if s["point"].get("layout") == "contig")


def test_rows_resume_and_shard_mapping(tmp_path):
    rows = tmp_path / "rows.jsonl"
    run.append_row(rows, {"key": "a", "ok": True})
    run.append_row(rows, {"key": "b", "ok": False})
    with open(rows, "a") as fh:
        fh.write('{"key": "c", "ok": tr')  # a write cut short
    assert run.done_keys(rows) == {"a"}
    specs = [sweep.spec({"layout": "contig", "granule": 512}, baseline=True),
             sweep.spec({"layout": "regions", "granule": 512}, baseline=False)]

    def res(s, role):
        return {"point": jobs.plan(s["point"]).knobs | {"pattern": "slices"},
                "role": role, "bit_exact": True}

    out = {"results": [res(specs[0], "candidate"), res(specs[0], "baseline"),
                       res(specs[1], "candidate")], "params": {}, "verdict": {}}
    got = run._rows_of_shard(specs, out, "hbm_u280_banks2")
    assert [len(r["runs"]) for r in got] == [2, 1] and all(r["ok"] for r in got)
    out["results"] = out["results"][:2]  # the shard stopped early
    assert len(run._rows_of_shard(specs, out, "x")) == 1
    with pytest.raises(RuntimeError):  # results out of step with the specs
        run._rows_of_shard(specs[:1], {"results": [res(specs[1], "candidate")] * 2}, "x")


def test_card_loop_with_a_fake_host(tmp_path, monkeypatch):
    """The card command: one host process per point, rows appended as they come, resume,
    the fail streak; the host is faked, no card is touched."""
    from agentsparse.harness import cli as hcli

    xclbin = tmp_path / "mp_krnl.xclbin"
    xclbin.write_bytes(b"")
    (tmp_path / "build.json").write_text(json.dumps(
        {"units": ["mp_passthrough", "mp_index_gather"], "params": P2, "clk_mhz": 300}))
    monkeypatch.setattr(hcli, "_xrt_setup", lambda: "/dev/null")
    from agentsparse.hwtools import xrt
    monkeypatch.setattr(xrt, "check", lambda: {"version": "fake"})
    # the stand-in bitstream is no xclbin: its identity is read from the bytes, not by the tool
    from agentsparse.hwtools import xclbin as xb
    monkeypatch.setattr(xb, "xclbinutil_path", lambda: None)
    calls = []
    state = {"fail": False}

    def fake_run(script, **kw):
        cmd = ["bash", "-c", script]
        calls.append(cmd)
        pt = json.loads(cmd[2].split("--point ")[1].split(" --mode")[0].strip("'"))
        run_ = {"role": "candidate", "port_efficiency": 0.99, "bit_exact": True,
                "point": pt, "counters": {}}
        res = {"ok": not state["fail"], "clk_mhz": 300.0, "xclbin": str(xclbin),
               "runs": [run_]}
        return launch.Run("bash", cmd, 0, "RESULT " + json.dumps(res) + "\n", "")

    from agentsparse.hwtools import launch

    monkeypatch.setattr(launch, "shell", fake_run)
    pts = tmp_path / "pts.json"
    pts.write_text(json.dumps(sweep.card_specs()[:6]))
    out = tmp_path / "rows.jsonl"
    base = ["card", "--xclbin", str(xclbin), "--out", str(out), "--points", str(pts)]
    assert run.main(base + ["--limit", "4"]) == 0
    assert len(calls) == 4 and len(run.read_rows(out)) == 4
    assert "flock" not in calls[0][2]  # the caller holds the lock around the whole run
    assert "--job-ref" in calls[3][2] and "--with-baseline" in calls[3][2]
    assert run.main(base) == 0  # resumes: only the last two run
    assert len(calls) == 6
    state["fail"] = True
    out2 = tmp_path / "rows2.jsonl"
    assert run.main(["card", "--xclbin", str(xclbin), "--out", str(out2), "--points",
                     str(pts), "--max-fail-streak", "2"]) == 1
    assert len(run.read_rows(out2)) == 2 and not run.done_keys(out2)


@pytest.mark.skipif(shutil.which("verilator") is None, reason="needs Verilator")
def test_sim_two_points(tmp_path):
    """Two slice points through the generated kernel against the default memory preset."""
    specs = [sweep.spec({"layout": "regions", "granule": 512, "pages": 8, "mix": "8bit",
                         "queries": 1}, baseline=True),
             sweep.spec({"layout": "rowtile", "granule": 1024, "pages": 8, "n": 64},
                        baseline=False)]
    pts = tmp_path / "pts.json"
    pts.write_text(json.dumps(specs))
    rows = tmp_path / "rows.jsonl"
    rc = run.main(["sim", "--out", str(rows), "--points", str(pts), "--workers", "1",
                   "--work-dir", str(tmp_path / "w")])
    got = run.read_rows(rows)
    assert rc == 0 and len(got) == 2 and all(r["ok"] for r in got)
    assert got[0]["runs"][0]["counters"]["requests"] == 32
    assert Path(tmp_path / "w" / "w0").is_dir()
