"""Multi-stream units, wide outputs, custom baselines and study creation in the memory-path
harness: response-interleaving policies (unit environment and wrapper memory), the
asp_width / mp_zip2 / mp_dup golden models, OUT_BEATS, ``[harness] baseline_job``,
``--set`` reaching study parameters, ``--memory`` and the bank warning, ``asp new``
defaults. Simulator-free; the RTL runs in ``tests/test_harness_sim.py``."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from agentsparse import cli, results
from agentsparse.flow import new
from agentsparse.flow import records as flow_records
from agentsparse.harness import default_baseline
from agentsparse.harness.cli import StudyDefaults, resolve_ref, split_sets, study_point
from agentsparse.harness.lib.model import asp_width as width
from agentsparse.harness.memory_path import records
from agentsparse.harness.memory_path.host import protocol
from agentsparse.harness.memory_path.model import config, csr, dup, estimate, job, zip2
from agentsparse.harness.memory_path.model.tag_policy import TagPolicy, interleave
from agentsparse.harness.memory_path.sim.memory import (
    MEMORY_ENV,
    TaggedReadMemory,
    bank_period,
    bank_warnings,
    memory,
)

P = config.params()
P2 = config.params({"OUT_BEATS": 2})
P4 = config.params({"OUT_BEATS": 4})


# ── response policies ───────────────────────────────────────────────────────────────────


def test_policy_specs_and_round_robin():
    assert TagPolicy.from_spec(None) is None
    rr = TagPolicy.from_spec("round_robin")
    assert [rr.pick([0, 1, 2], c) for c in range(5)] == [0, 1, 2, 0, 1]
    assert rr.pick([2], 9) == 2 and rr.pick([0, 2], 10) == 0
    st = TagPolicy.from_spec("starve:1:10:30", seed=4)
    assert (st.kind, st.starve_tag, st.starve_cycles, st.starve_period, st.seed) == \
        ("starve", 1, 10, 30, 4)
    assert st.blocked(1, 0) and st.blocked(1, 9) and not st.blocked(1, 10)
    assert st.blocked(1, 31) and not st.blocked(0, 0)
    assert st.pick([1], 5) is None and st.pick([0, 1], 5) == 0
    once = TagPolicy("starve", starve_cycles=5, starve_period=0)
    assert once.blocked(1, 4) and not once.blocked(1, 5) and not once.blocked(1, 105)
    d = TagPolicy.from_spec({"kind": "random", "switch": "burst"}, seed=3)
    assert d.switch == "burst" and d.to_dict()["seed"] == 3
    with pytest.raises(ValueError):
        TagPolicy("fifo")


def test_interleave_keeps_each_tag_in_order_and_mixes_tags():
    queues = {0: list(range(20)), 1: list(range(100, 120))}
    ready = {0: [0] * 20, 1: [0] * 20}
    for spec in ("random", "round_robin", "starve:1:15"):
        sched = interleave(queues, ready, TagPolicy.from_spec(spec, seed=2))
        for t in queues:
            assert [b for _, tag, b in sched if tag == t] == queues[t]
        tags = [tag for _, tag, _ in sched]
        assert any(a != b for a, b in zip(tags, tags[1:], strict=False))
    starved = interleave(queues, ready, TagPolicy.from_spec("starve:1:15"))
    assert all(tag == 0 for c, tag, _ in starved if c < 15)


def _drain(core, cycles: int = 400):
    """Drive an always-ready master on ``core`` and return (cycle, id, beat addr)."""
    out = []
    for _ in range(cycles):
        o = core.begin_cycle()
        if o["rvalid"]:
            out.append((core.cycle, o["rid"], o["rdata"]))
        core.end_cycle(False, 0, 0, 0, True)
    return out


def test_tagged_memory_follows_the_policy_and_keeps_id_order():
    bb = 32
    mem = {a: a.to_bytes(bb, "little") for a in range(0, 8192, bb)}
    core = memory("hbm_u280", mem, "round_robin", n_ids=4, seed=1)
    assert isinstance(core, TaggedReadMemory)
    core.accept_ar(0, 0, 16)
    core.accept_ar(1, 4096, 16)
    got = _drain(core)
    assert [a for _, r, a in got if r == 0] == list(range(0, 512, 32))
    assert [a for _, r, a in got if r == 1] == list(range(4096, 4096 + 512, 32))
    ids = [r for _, r, _ in got]
    assert all(a != b for a, b in zip(ids[:8], ids[1:9], strict=True))  # beat by beat
    burst = memory("hbm_u280", mem, {"kind": "round_robin", "switch": "burst"}, n_ids=4)
    burst.accept_ar(0, 0, 16)
    burst.accept_ar(1, 4096, 16)
    ids = [r for _, r, _ in _drain(burst)]
    assert ids == [0] * 16 + [1] * 16
    starve = memory("hbm_u280", mem, "starve:0:200:0", n_ids=4)
    starve.accept_ar(0, 0, 4)
    starve.accept_ar(1, 4096, 4)
    got = _drain(starve)
    assert all(c >= 200 for c, r, _ in got if r == 0) and got[0][1] == 1
    assert "rsp_policy" in starve.stats()["settings"]
    assert not isinstance(memory("hbm_u280", mem, None), TaggedReadMemory)


# ── golden models ───────────────────────────────────────────────────────────────────────


def test_width_packs_serialises_and_pads():
    w = [bytes([k]) * 4 for k in range(5)]
    out, last = width.adapt(w, [False, False, False, False, True], 4, 8)
    assert out == [w[0] + w[1], w[2] + w[3], w[4] + bytes(4)] and last == [False, False, True]
    out, last = width.adapt([b"abcdefgh"], [True], 8, 4)
    assert out == [b"abcd", b"efgh"] and last == [False, True]
    assert width.adapt(w[:1], [True], 4, 4) == (w[:1], [True])
    with pytest.raises(ValueError):
        width.adapt(w[:1], [True], 4, 6)


def test_out_beats_parameters_header_and_geometry():
    assert P["OUT_W"] == 256 and P2["OUT_W"] == 512 and P4["OUT_BYTES"] == 128
    with pytest.raises(ValueError):
        config.params({"OUT_BEATS": 3})
    assert csr.geometry(P2, 4) & 0xFF == (P2["BEAT_BYTES"] // 4) | (1 << 6)
    assert csr.geometry(P, 2) == ((8) | (16 << 8) | (2 << 16) | (2 << 20) | (10 << 24))
    assert "`define MP_OUT_W 256" in config.header_text(P)


def test_zip2_golden_interleaves_streams_and_states_tag_requests():
    j = zip2.job({"streams": 2, "beats": 300, "stride_pages": 5, "seed": 1}, P)
    bb = P["BEAT_BYTES"]
    a0, b0 = j.image[:bb], j.image[5 * 4096:5 * 4096 + bb]
    assert j.expected[:2 * bb] == a0 + b0 and len(j.expected) == 600 * bb
    assert j.requests is None and sorted(j.tag_requests) == [0, 1]
    assert j.tag_requests[1][0] == (5 * 4096, 16)
    assert sum(b for _, b in j.tag_requests[0]) == 300
    exp = job.expected_counters(j, P)
    assert exp["requests"] == len(j.all_requests()) and exp["beats_delivered"] == 600
    assert j.cfg_user == 1 | (5 << 16)
    four = zip2.job({"streams": 4, "beats": 64, "credit": 40}, P4)
    assert four.out_beats(P4) == 64 and (four.cfg_user >> 8) & 0xFF == 40
    with pytest.raises(ValueError, match="OUT_BEATS"):
        zip2.job({"streams": 2}, P4)
    with pytest.raises(ValueError, match="TAG_W"):
        zip2.job({"streams": 4}, config.params({"TAG_W": 1}))
    assert zip2.credit_limit(0, P) == P["ZIP_FIFO_DEPTH"] and zip2.credit_limit(3, P) == 16
    job.check(j, P)


def test_dup_golden_and_its_consumer_bound():
    j = dup.job({"beats": 3}, P4)
    bb = P4["BEAT_BYTES"]
    x = [j.image[k * bb:(k + 1) * bb] for k in range(3)]
    assert j.expected == x[0] * 2 + x[1] * 2 + x[2] * 2 + bytes(2 * bb)  # padded
    narrow = dup.job({"beats": 4096}, P)
    wide = dup.job({"beats": 4096}, P2)
    e1 = estimate.estimate(narrow, P)
    e2 = estimate.estimate(wide, P2)
    assert e1["binding"].startswith("consumer") and e1["port_efficiency"] == 0.5
    assert e2["port_efficiency"] > 0.9 and not e2["binding"].startswith("consumer")


def test_job_check_rejects_partial_output_beats_and_mixed_requests():
    j = dup.job({"beats": 4}, P2)
    j.expected = j.expected[:-P2["BEAT_BYTES"]]
    with pytest.raises(ValueError, match="output beats"):
        job.check(j, P2)
    z = zip2.job({"beats": 16}, P)
    z.requests = [(0, 16)]
    with pytest.raises(ValueError, match="not both"):
        job.check(z, P)


# ── custom baselines ────────────────────────────────────────────────────────────────────


BASELINE_PY = '''from agentsparse.harness.memory_path.model import passthrough


def same_info(job, p):
    return passthrough.job({"beats": job.cfg_len}, p)


def wrong(job, p):
    return job
'''


def test_baseline_job_default_and_stated():
    j = dup.job({"beats": 100, "seed": 2}, P)
    default = protocol.baseline_job(j, P)
    assert default.cfg_len == 200 and default.point == j.point
    ref = "agentsparse.harness.memory_path.model.dup::same_information_baseline"
    stated = protocol.baseline_job(j, P, ref=ref)
    assert stated.cfg_len == 100 and stated.unit == "mp_passthrough" and stated.point == j.point
    wide = protocol.baseline_job(dup.job({"beats": 100}, P2), P2)
    assert wide.cfg_len == 200 and wide.out_beats(P2) == 100


def test_baseline_job_from_the_study_reaches_points_and_records(tmp_path, monkeypatch):
    root = tmp_path / "s"
    (root / "model").mkdir(parents=True)
    (root / "model" / "base.py").write_text(BASELINE_PY)
    (root / "study.toml").write_text(
        '[study]\nname = "s"\ntop = "mp_dup"\n\n[harness]\nname = "memory-path"\n'
        'baseline = "mp_passthrough"\nbaseline_job = "model/base.py::same_info"\n')
    pts = [{"unit": "mp_dup", "point": {"beats": 64}, "with_baseline": True},
           {"unit": "mp_passthrough", "point": {"beats": 64}}]
    (root / "harness_points.json").write_text(json.dumps(pts))
    d = StudyDefaults(root)
    want = f"{(root / 'model' / 'base.py').resolve()}::same_info"
    assert d.baseline_ref == want and d.study_unit == "mp_dup"
    spec = json.loads(json.dumps(pts))
    d.apply(type("A", (), {"unit": None, "src": None})(), spec)
    assert spec[0]["baseline_ref"] == want and "baseline_ref" not in spec[1]
    with pytest.raises(ValueError, match="mp_passthrough"):
        protocol.baseline_job(dup.job({"beats": 4}, P), P, ref=want.replace("same_info",
                                                                             "wrong"))
    # recorded: the stated baseline pairs with the unit's run, its note says so
    for name in (flow_records.ENV_ROLE, flow_records.ENV_VARIANT, MEMORY_ENV):
        monkeypatch.setenv(name, "")  # recorded, so teardown restores the original
        monkeypatch.delenv(name)

    def fake_simulate(jobs, **kw):
        assert jobs[0]["baseline_ref"] == want
        unit = _run("mp_dup", "candidate", jobs[0]["point"], 64, 128)
        unit["baseline_ref"] = want
        base = _run("mp_passthrough", "baseline", jobs[0]["point"], 64, 64)
        base.update(paired=True, baseline_ref=want)
        return {"ok": True, "results": [unit, base], "params": P, "build_dir": str(tmp_path),
                "verdict": {"tools": {}}}

    monkeypatch.setattr("agentsparse.harness.memory_path.sim.run.simulate", fake_simulate)
    monkeypatch.setattr("agentsparse.harness.memory_path.host.protocol.build_job",
                        lambda unit, point, p, ref=None: dup.job(point, p))
    one = root / "one.json"
    one.write_text(json.dumps(pts[:1]))
    assert cli.main(["-C", str(root), "harness", "sim", "--points", str(one)]) == 0
    recs = results.load(root)
    assert [r["role"] for r in recs] == ["candidate", "baseline"]
    assert recs[0]["params"] == recs[1]["params"]
    assert recs[0]["params"]["baseline_job"] == "base.py::same_info"  # no machine path
    assert "baseline stated" not in (recs[0].get("note") or "")
    assert "baseline stated by the study (base.py::same_info): 64 beats" in recs[1]["note"]
    pair = results.vs_baseline(recs, "port_efficiency", tier="sim_rtl")
    assert len(pair) == 1


def _run(unit, role, point, beats, out_beats):
    return {"unit": unit, "role": role, "mode": "sink", "point": point, "bit_exact": True,
            "mismatches": [], "port_efficiency": beats / 100, "beats_per_request": 16.0,
            "gbps": 1.0, "occ_mean": 2.0, "time_us": 1.0,
            "memory_model": {"preset": "hbm_u280_banks2"},
            "counters": {"requests": beats // 16, "busy_cycles": 100,
                         "beats_delivered": beats, "occ_max": 4, "out_beats": out_beats}}


def test_resolve_ref():
    root = Path("/r")
    assert resolve_ref("model/x.py::f", root) == "/r/model/x.py::f"
    assert resolve_ref("/a/x.py::f", root) == "/a/x.py::f"
    assert resolve_ref("pkg.mod::f", root) == "pkg.mod::f"


# ── --set reaches study parameters; --memory; the bank warning ──────────────────────────


CONFIG_PY = '''PARAMS = {"DEPTH": 8, "MODE": 1}


def derive(p):
    return {}


from agentsparse.flow.params import finalize

finalize(globals())
'''


def test_set_splits_harness_and_study_parameters(tmp_path, monkeypatch):
    root = tmp_path / "s"
    (root / "model").mkdir(parents=True)
    (root / "model" / "config.py").write_text(CONFIG_PY)
    (root / "study.toml").write_text('[study]\nname = "s"\ntop = "u"\n')
    h, s = split_sets(["BEAT_W=512", "DEPTH=16"], root)
    assert h == {"BEAT_W": 512} and s == {"DEPTH": 16}
    with pytest.raises(SystemExit, match="NOPE.*not a harness parameter.*DEPTH"):
        split_sets(["NOPE=1"], root)
    with pytest.raises(SystemExit, match="no study"):
        split_sets(["NOPE=1"], None)
    monkeypatch.setenv("ASP_PARAMS", "{}")  # recorded, so teardown restores the original
    values = study_point(root, {"DEPTH": 16}, tmp_path / "gen")
    assert values["DEPTH"] == 16 and json.loads(os.environ["ASP_PARAMS"])["DEPTH"] == 16
    assert "`define DEPTH 16" in (tmp_path / "gen" / "params.svh").read_text()
    p = records.paired_params([{"point": {"beats": 4}, "mode": "sink", "role": "candidate"}],
                              P, {"DEPTH": 16})
    assert p[0]["DEPTH"] == 16 and "OUT_BEATS" not in p[0]
    assert records.point_params({"point": {}, "mode": "sink"}, P2)["OUT_BEATS"] == 2


def test_memory_option_and_bank_warning(monkeypatch):
    period = bank_period()
    assert period == 16 * 1024
    same = zip2.job({"streams": 2, "beats": 64, "stride_pages": 256}, P)  # 1 MiB apart
    off = zip2.job({"streams": 2, "beats": 64, "stride_pages": 257}, P)
    warn = bank_warnings(same, P, "hbm_u280")
    assert len(warn) == 1 and "16 KiB bank period" in warn[0] and "1048576 B" in warn[0]
    assert bank_warnings(off, P, "hbm_u280") == []
    # no preset models the collision (README, *Several streams and banks*): always warned
    assert len(bank_warnings(same, P, "hbm_u280_banks2")) == 1
    four = zip2.job({"streams": 4, "beats": 64, "stride_pages": 4}, P)  # 16 KiB apart
    assert "0/1" in bank_warnings(four, P, "hbm_u280_banks")[0]
    assert bank_warnings(dup.job({"beats": 64}, P), P, "hbm_u280") == []
    monkeypatch.setenv(MEMORY_ENV, "")  # recorded, so teardown restores the original
    parser = cli.build_parser()
    args = parser.parse_args(["harness", "sim", "--memory", "hbm_u280_banks", "--no-record"])
    from agentsparse.harness.cli import _memory_arg

    assert _memory_arg(args) == "hbm_u280_banks" and os.environ[MEMORY_ENV] == "hbm_u280_banks"
    with pytest.raises(SystemExit, match="one of"):
        _memory_arg(parser.parse_args(["harness", "sim", "--memory", "ddr"]))


# ── asp new ─────────────────────────────────────────────────────────────────────────────


TEMPLATE_TOML = '''[study]
name       = "t"
visibility = "open"            # or "private"
flavor     = "rtl"             # or "hls"
top        = "a"
package    = "0"

[harness]
name     = "none"              # "memory-path", "replay", "kernel-slot", "none"
baseline = "none"              # baseline unit in that harness
'''


def _template(tmp_path: Path) -> Path:
    t = tmp_path / "tmpl"
    (t / "hw" / "rtl").mkdir(parents=True)
    (t / "hw" / "rtl" / "a.sv").write_text("x\n")
    (t / "study.toml").write_text(TEMPLATE_TOML)
    (t / "template.toml").write_text('[flavor.rtl]\ntop = "a"\n[flavor.hls]\ntop = "b"\n')
    return t


def test_new_rewrites_alternative_comments_and_sets_the_harness_baseline(tmp_path):
    t = _template(tmp_path)
    new.create(tmp_path / "p", flavor="rtl", template=t, harness="memory-path",
               visibility="private", git=False)
    toml = (tmp_path / "p" / "study.toml").read_text()
    assert 'visibility = "private"         # or "open"' in toml  # column kept
    assert 'flavor     = "rtl"             # or "hls"' in toml
    assert 'baseline = "mp_passthrough"' in toml and "# baseline unit in that harness" in toml
    new.create(tmp_path / "q", flavor="hls", template=t, harness="replay", git=False)
    toml = (tmp_path / "q" / "study.toml").read_text()
    assert '# or "rtl"' in toml and '# or "private"' in toml
    assert 'baseline = "mul_exact"' in toml
    new.create(tmp_path / "r", flavor="rtl", template=t, git=False)
    assert 'baseline = "none"' in (tmp_path / "r" / "study.toml").read_text()
    assert default_baseline("memory-path") == "mp_passthrough"
    assert default_baseline("kernel-slot") is None


# ── asp deploy cost ─────────────────────────────────────────────────────────────────────


EXAMPLE_REPORT = (Path(__file__).resolve().parents[1] / "agentsparse" / "harness" /
                  "memory_path" / "example" / "reports" / "kernel_util_hier_routed.rpt")


def test_cost_parses_the_routed_hierarchy_and_records_pairs(tmp_path, monkeypatch):
    from agentsparse.harness.memory_path.fpga import build, cost

    rows = cost.parse_hierarchy(EXAMPLE_REPORT.read_text())
    got = cost.unit_costs(rows, ["mp_passthrough", "mp_index_gather"])
    assert got["units"]["mp_passthrough"]["lut"] == 72
    assert got["units"]["mp_index_gather"] == {"lut": 218, "lut_as_memory": 56, "ff": 245,
                                               "uram": 0, "dsp": 0, "bram_tiles": 0.0}
    assert got["kernel"]["lut"] == 1903 and got["wrapper"]["lut"] == 1903 - 72 - 218
    assert got["wrapper"]["uram"] == 1
    with pytest.raises(ValueError, match="u_unit2"):
        cost.unit_costs(rows, ["mp_passthrough", "mp_index_gather", "mp_zip2"])
    assert cost.worst_slack("Slack (MET) :             0.320ns  (required time") == 0.320
    # the command, on a build whose reports exist (no Vivado), records the pairs
    bdir = tmp_path / "b"
    build.prepare(bdir, units=["mp_passthrough", "mp_index_gather"])
    (bdir / "mp_krnl.xclbin").write_bytes(b"x")
    (bdir / "link_exit.txt").write_text("0\n")
    (bdir / "cost").mkdir()
    (bdir / "cost" / cost.HIER_REPORT).write_text(EXAMPLE_REPORT.read_text())
    root = tmp_path / "s"
    root.mkdir()
    (root / "study.toml").write_text('[study]\nname = "s"\ntop = "u"\n')
    monkeypatch.setattr(build, "_achieved_mhz", lambda x: 300.0)
    assert cli.main(["-C", str(root), "deploy", "cost", "--build-dir", str(bdir)]) == 0
    recs = results.load(root)
    assert [(r["unit"], r["role"], r.get("variant")) for r in recs] == [
        ("mp_index_gather", "candidate", None), ("mp_passthrough", "baseline", None),
        ("mp_krnl", "baseline", "wrapper")]
    assert all(r["tier"] == "fpga" and r["link"] == "cost" for r in recs)
    pairs = results.vs_baseline(recs, "lut", tier="fpga")
    assert len(pairs) == 1
    with pytest.raises(SystemExit, match="not in this bitstream"):
        cli.main(["-C", str(root), "deploy", "cost", "--build-dir", str(bdir),
                  "--unit", "mp_zip2"])
