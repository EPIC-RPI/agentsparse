"""What the memory-path and stream harnesses record of a card run and of a simulation:
the bitstream that ran by its digest and UUID with the card
check, the build description of THAT bitstream, the harness parameters the run applied,
and stream kernel simulations that record at all. The card and the simulators are mocked:
the card host's ``RESULT`` line is what ``launch.shell`` returns."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from agentsparse import cli, results
from agentsparse.flow import records as flow_records
from agentsparse.harness.memory_path.model import config
from agentsparse.harness.memory_path.sim.memory import MEMORY_ENV
from agentsparse.harness.stream.model import config as st_config
from agentsparse.hwtools import launch
from agentsparse.results import card_identity as ci

P = config.params()
UUID_A, UUID_B = "aa" * 16, "bb" * 16
LINKED = "2026-11-20T10:00:00-05:00"
STARTED = "2026-11-24T22:00:00-05:00"
POINTS = [{"unit": "mp_index_gather", "point": {"pattern": "runs", "n": 32}, "mode": "drain",
           "with_baseline": True}]


def _xclbin(path: Path, uuid: str) -> Path:
    """A stand-in bitstream: an ``xclbin2`` header carrying ``uuid`` where XRT's ``axlf``
    keeps it, so the identity reads the UUID from the binary."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"xclbin2\0" + bytes(408) + bytes.fromhex(uuid) + path.name.encode())
    (path.parent / "link_finished.txt").write_text(LINKED + "\n")
    return path


def _build(bdir: Path, uuid: str, beat_w: int, **extra: Any) -> Path:
    p = config.params({"BEAT_W": beat_w})
    x = _xclbin(bdir / "mp_krnl.xclbin", uuid)
    (bdir / "build.json").write_text(json.dumps(
        {"build_dir": str(bdir), "name": "mp_krnl", "units": ["mp_passthrough",
         "mp_index_gather"], "params": p, "clk_mhz": 300, "bank": 0, **extra}))
    return x


def _mp_run(unit: str, role: str, paired: bool = False, bit_exact: bool = True
            ) -> dict[str, Any]:
    return {"unit": unit, "role": role, "mode": "drain", "point": {"pattern": "runs", "n": 32},
            "paired": paired, "bit_exact": bit_exact,
            "mismatches": [] if bit_exact else ["checksum differs"],
            "port_efficiency": 0.5, "beats_per_request": 4.0, "gbps": 1.0, "occ_mean": 2.0,
            "time_us": 1.0, "memory_model": {"preset": "hbm_u280_banks2"},
            "counters": {"requests": 8, "busy_cycles": 64, "beats_delivered": 32,
                         "occ_max": 4, "out_beats": 32}}


@pytest.fixture
def study(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "mp"
    (root / "model").mkdir(parents=True)
    (root / "study.toml").write_text('[study]\nname = "mp"\nflavor = "rtl"\ntop = "u"\n')
    (root / "model" / "config.py").write_text('PARAMS = {"DEPTH": 8}\n')
    (root / "points.json").write_text(json.dumps(POINTS))
    for name in (flow_records.ENV_ROLE, flow_records.ENV_VARIANT, MEMORY_ENV,
                 "XCL_EMULATION_MODE", "ASP_PARAMS"):
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)
    from agentsparse.harness import cli as hcli
    from agentsparse.harness.memory_path.fpga import build
    from agentsparse.hwtools import xclbin as xb
    from agentsparse.hwtools import xrt

    monkeypatch.setattr(xb, "xclbinutil_path", lambda: None)
    monkeypatch.setattr(build, "status", lambda d: {
        "xclbin": str(Path(d) / "mp_krnl.xclbin"), "state": "done", "achieved_mhz": None})
    monkeypatch.setattr(hcli, "_xrt_setup", lambda: "/dev/null")
    monkeypatch.setattr(xrt, "check", lambda: {"version": "test"})
    return root


def _card(monkeypatch, runs_of, *, loaded: str | None, seen: list[str] | None = None):
    """The card host of each point: ``runs_of(script)`` its runs; the RESULT line names
    the UUID the card held (``loaded``; None: an older host that does not say)."""
    from agentsparse.harness import cli as hcli

    def fake_shell(script, **kw):
        if seen is not None:
            seen.append(script)
        xclbin = script.split("--xclbin ")[1].split()[0]  # as the real host echoes it
        line: dict[str, Any] = {"ok": True, "clk_mhz": 300, "runs": runs_of(script),
                                "started": STARTED, "xclbin": xclbin}
        if loaded is not None:
            line["loaded"] = {"uuid": loaded, "device": "0000:01:00.1"}
        return launch.Run(tool="bash", cmd=["bash", "-c", script], returncode=0,
                          stdout=f"RESULT {json.dumps(line)}\n")

    monkeypatch.setattr(hcli.launch, "shell", fake_shell)


def _mp_runs(script: str) -> list[dict[str, Any]]:
    return [_mp_run("mp_index_gather", "candidate"),
            _mp_run("mp_passthrough", "baseline", paired=True)]


# ── memory-path asp deploy run ──────────────────────────────────────────────────────────


def test_deploy_run_records_what_ran_on_the_card(study, tmp_path, monkeypatch):
    """Each record names the bitstream by the sha256 of the file that ran and its UUID from
    the binary, checked against the UUID the card held; the run is verified."""
    x = _build(tmp_path / "b512", UUID_B, 512, study_params={"DEPTH": 16})
    seen: list[str] = []
    _card(monkeypatch, _mp_runs, loaded=UUID_B, seen=seen)
    assert cli.main(["-C", str(study), "deploy", "run", "--points",
                     str(study / "points.json"), "--xclbin", str(x)]) == 0
    recs = results.load(study)
    assert len(recs) == 2
    digest = hashlib.sha256(x.read_bytes()).hexdigest()
    for r in recs:
        t = r["tools"]
        assert t["xclbin_sha256"] == digest and t["xclbin_uuid"] == UUID_B
        assert t["card_xclbin_check"] == "match" and t["identity_verified"] == "true"
        assert t["backend"] == "card" and t["bitstream_linked"] == LINKED
        assert t["clk_mhz"] == "300"  # the clock the run used
        # the build's study parameters (mutant mp_run_study_params)
        assert r["params"]["DEPTH"] == 16
    assert all(ci.record_verified(r) for r in recs)
    assert f"--build-json {x.with_name('build.json')}" in seen[0]


def test_deploy_run_takes_the_build_beside_the_bitstream(study, tmp_path, monkeypatch):
    """``--xclbin`` of a 512-bit build while the study's default
    build directory holds a 256-bit build recorded BEAT_W 256."""
    from agentsparse.study import build_root

    _build(build_root(study) / "deploy" / "mp_krnl", UUID_A, 256)
    x = _build(tmp_path / "b512", UUID_B, 512)
    _card(monkeypatch, _mp_runs, loaded=UUID_B)
    assert cli.main(["-C", str(study), "deploy", "run", "--points",
                     str(study / "points.json"), "--xclbin", str(x)]) == 0
    assert {r["params"]["BEAT_W"] for r in results.load(study)} == {512}


def test_deploy_run_refuses_a_build_dir_of_another_bitstream(study, tmp_path, monkeypatch):
    a = tmp_path / "b256"
    _build(a, UUID_A, 256)
    x = _build(tmp_path / "b512", UUID_B, 512)
    _card(monkeypatch, _mp_runs, loaded=UUID_B)
    with pytest.raises(SystemExit, match="name different builds"):
        cli.main(["-C", str(study), "deploy", "run", "--points", str(study / "points.json"),
                  "--xclbin", str(x), "--build-dir", str(a)])
    assert not (study / "results" / "records.jsonl").exists()
    # the bitstream's own directory is no mismatch
    assert cli.main(["-C", str(study), "deploy", "run", "--points",
                     str(study / "points.json"), "--xclbin", str(x), "--build-dir",
                     str(x.parent)]) == 0


@pytest.mark.parametrize("loaded, why", [
    (UUID_A, "held xclbin " + UUID_A),       # the card held another bitstream
    (None, "card check was asked for"),      # the host did not say: not established
])
def test_deploy_run_without_the_card_check_is_unverified(study, tmp_path, monkeypatch,
                                                          loaded, why):
    x = _build(tmp_path / "b512", UUID_B, 512)
    _card(monkeypatch, _mp_runs, loaded=loaded)
    assert cli.main(["-C", str(study), "deploy", "run", "--points",
                     str(study / "points.json"), "--xclbin", str(x)]) == 0
    recs = results.load(study)
    assert recs and all(r["tools"]["identity_verified"] == "false" for r in recs)
    assert all(why in r["tools"]["identity_unverified"] for r in recs)
    assert not any(ci.record_verified(r) for r in recs)


def test_deploy_run_refuses_the_xrt_emulator(study, tmp_path, monkeypatch):
    x = _build(tmp_path / "b512", UUID_B, 512)
    _card(monkeypatch, _mp_runs, loaded=UUID_B)
    monkeypatch.setenv("XCL_EMULATION_MODE", "hw_emu")
    assert cli.main(["-C", str(study), "deploy", "run", "--points",
                     str(study / "points.json"), "--xclbin", str(x)]) == 2
    assert not (study / "results" / "records.jsonl").exists()


def test_deploy_run_records_the_study_unit_against_its_build(study, tmp_path, monkeypatch):
    """A build since 2026-11-25 lists the study unit's sources by sha256; the card run
    says whether the study still holds them (``unit_matches_bitstream``)."""
    from agentsparse.harness import cli as hcli

    (study / "hw" / "rtl").mkdir(parents=True)
    src = study / "hw" / "rtl" / "u.sv"
    src.write_text("module u; endmodule\n")
    ident = hcli.build_identity(study, "u", [str(src)])
    assert ident["study_units"]["u"]["sources_sha256"] == {
        str(src.resolve()): hashlib.sha256(src.read_bytes()).hexdigest()}
    assert ident["unit_params"] == {"u": {"DEPTH": 8}}
    info = {"study_units": ident["study_units"], "unit_params": ident["unit_params"]}
    assert hcli.unit_identity(info, "u", study, "u")["unit_matches_bitstream"] == "true"
    src.write_text("module u; wire w; endmodule\n")
    assert hcli.unit_identity(info, "u", study, "u")["unit_matches_bitstream"] == \
        "false: hw/rtl/u.sv"
    assert hcli.unit_identity({}, "u", study, "u")["unit_matches_bitstream"].startswith(
        "unknown")
    assert hcli.unit_identity(info, "mp_passthrough", study, "u") == {}


def test_a_failed_card_run_is_recorded_not_ok(study, tmp_path, monkeypatch):
    """(mutant mp_ok: every memory-path record ``ok`` survived the merge tier)"""
    x = _build(tmp_path / "b512", UUID_B, 512)
    _card(monkeypatch, lambda s: [_mp_run("mp_index_gather", "candidate", bit_exact=False)],
          loaded=UUID_B)
    cli.main(["-C", str(study), "deploy", "run", "--points", str(study / "points.json"),
              "--xclbin", str(x)])
    (rec,) = results.load(study)
    assert rec["ok"] is False and rec["metrics"]["bit_exact"]["value"] is False


# ── memory-path asp harness sim ─────────────────────────────────────────────────────────


def _fake_sim(seen: dict[str, Any]):
    def simulate(pts, **kw):
        seen.update(kw)
        p = config.params(kw.get("overrides"))
        return {"ok": True, "results": _mp_runs(""), "params": p, "build_dir": "/nowhere",
                "verdict": {"tools": {"verilator": "5"}}}
    return simulate


def test_sim_records_the_harness_parameters_it_applied(study, monkeypatch):
    seen: dict[str, Any] = {}
    monkeypatch.setattr("agentsparse.harness.memory_path.sim.run.simulate", _fake_sim(seen))
    assert cli.main(["-C", str(study), "harness", "sim", "--points", str(study / "points.json"),
                     "--set", "MAX_OUTSTANDING=8", "--set", "RSP_FIFO_DEPTH=32",
                     "--set", "TAG_W=1", "--set", "CLK_MHZ=250", "--set", "DEPTH=16"]) == 0
    assert seen["overrides"] == {"MAX_OUTSTANDING": 8, "RSP_FIFO_DEPTH": 32, "TAG_W": 1,
                                 "CLK_MHZ": 250}
    for r in results.load(study):
        assert {k: r["params"][k] for k in ("MAX_OUTSTANDING", "RSP_FIFO_DEPTH", "TAG_W",
                                            "CLK_MHZ")} == seen["overrides"]
        assert r["params"]["DEPTH"] == 16  # the study's (mutant mp_sim_study_over)


def test_sim_at_the_defaults_keeps_the_point_it_had(study, monkeypatch):
    monkeypatch.setattr("agentsparse.harness.memory_path.sim.run.simulate", _fake_sim({}))
    assert cli.main(["-C", str(study), "harness", "sim", "--points",
                     str(study / "points.json")]) == 0
    keys = {k for r in results.load(study) for k in r["params"]}
    assert keys == {"pattern", "n", "mode", "BEAT_W", "MAX_BURST", "memory"}


def test_cost_records_carry_the_clock_and_the_builds_study_parameters(tmp_path):
    """(mutant mp_cost_clk survived; the build's study parameters were dropped)"""
    from agentsparse.harness.memory_path.fpga import cost

    root = tmp_path / "s"
    root.mkdir()
    (root / "study.toml").write_text('[study]\nname = "s"\ntop = "u"\n')
    m = {"lut": 10, "ff": 5}
    costs = {"units": {"mp_index_gather": m, "mp_passthrough": m}, "wrapper": m,
             "kernel": {**m, "wns_ns": 0.1}, "report": "r.rpt"}
    info = {"params": P, "units": ["mp_passthrough", "mp_index_gather"], "name": "mp_krnl",
            "achieved_mhz": 250.0, "study_params": {"DEPTH": 16}}
    recs = cost.record(root, info, costs)
    assert all(r["params"]["clk_mhz"] == 250.0 for r in recs)
    assert all(r["params"]["DEPTH"] == 16 for r in recs if r["params"]["scope"] == "unit")


# ── stream harness ──────────────────────────────────────────────────────────────────────


def _st_res(unit: str, role: str, baseline: bool = False, bit_exact: bool = True,
            violations: list[str] | None = None, preset: str | None = "hbm_u280_banks2"
            ) -> dict[str, Any]:
    point = {"st_unit": unit, "n": 64, "mean_run": 4, "frames": 1}
    if baseline:
        point["st_as_baseline"] = True
    sc = {"busy_cycles": 80, "in_beats": 64, "out_beats": 32, "latency_cycles": 3,
          "in_stall_cycles": 0, "out_stall_cycles": 0}
    out = {"unit": f"slot_{unit}", "role": role, "paired": baseline, "mode": "sink",
           "point": point, "bit_exact": bit_exact,
           "mismatches": [] if bit_exact else ["checksum differs"],
           "protocol_violations": violations or [], "stream_counters": sc,
           "st_in_beats_per_cycle": 0.8, "st_out_beats_per_cycle": 0.4, "time_us": 1.0,
           "port_efficiency": 0.5, "beats_per_request": 4.0, "gbps": 1.0,
           "counters": {"requests": 8, "busy_cycles": 90, "out_beats": 32,
                        "rsp_stall_cycles": 0}}
    if preset:
        out["memory_model"] = {"preset": preset}
    return out


@pytest.fixture
def stream_study(study: Path) -> Path:
    (study / "study.toml").write_text('[study]\nname = "st"\nflavor = "rtl"\ntop = "u"\n\n'
                                      '[harness]\nname = "stream"\n')
    (study / "card_points.json").write_text(json.dumps(
        [{"st_unit": "st_rle", "point": {"n": 64, "mean_run": 4}, "mode": "sink",
          "with_baseline": True}]))
    return study


def _st_build(bdir: Path, uuid: str, in_w: int) -> Path:
    x = _xclbin(bdir / "st_krnl.xclbin", uuid)
    st = st_config.params({"IN_W": in_w})
    (bdir / "build.json").write_text(json.dumps(
        {"build_dir": str(bdir), "name": "st_krnl", "units": ["slot_st_passthrough",
         "slot_st_rle"], "stream_units": ["st_passthrough", "st_rle"], "params": P,
         "stream_params": st, "stream_overrides": {"IN_W": in_w}, "clk_mhz": 300,
         "bank": 0}))
    return x


def _st_runs(script: str) -> list[dict[str, Any]]:
    return [_st_res("st_rle", "candidate"), _st_res("st_rle", "baseline", baseline=True)]


def test_stream_deploy_run_names_the_bitstream_and_its_own_build(stream_study, tmp_path,
                                                               monkeypatch):
    from agentsparse.study import build_root

    _st_build(build_root(stream_study) / "deploy" / "st_krnl", UUID_A, 32)  # another build
    x = _st_build(tmp_path / "st64", UUID_B, 64)
    seen: list[str] = []
    _card(monkeypatch, _st_runs, loaded=UUID_B, seen=seen)
    assert cli.main(["-C", str(stream_study), "deploy", "run", "--xclbin", str(x)]) == 0
    recs = results.load(stream_study)
    assert len(recs) == 2 and {r["params"]["IN_W"] for r in recs} == {64}
    digest = hashlib.sha256(x.read_bytes()).hexdigest()
    assert all(r["tools"]["xclbin_sha256"] == digest and r["tools"]["identity_verified"]
               == "true" and r["tools"]["card_xclbin_check"] == "match" for r in recs)
    assert f"--build-json {x.with_name('build.json')}" in seen[0]
    with pytest.raises(SystemExit, match="name different builds"):
        cli.main(["-C", str(stream_study), "deploy", "run", "--xclbin", str(x),
                  "--build-dir", str(build_root(stream_study) / "deploy" / "st_krnl")])


def test_stream_deploy_run_with_another_bitstream_loaded_is_unverified(stream_study, tmp_path,
                                                                       monkeypatch):
    x = _st_build(tmp_path / "st64", UUID_B, 64)
    _card(monkeypatch, _st_runs, loaded=UUID_A)
    assert cli.main(["-C", str(stream_study), "deploy", "run", "--xclbin", str(x)]) == 0
    assert all(r["tools"]["card_xclbin_check"] == "MISMATCH"
               for r in results.load(stream_study))


def test_stream_kernel_simulation_records(stream_study, monkeypatch):
    """Every stream-kernel simulation record was refused by the writer
    (no memory preset), after the whole simulation."""
    (stream_study / "sim_points.json").write_text(json.dumps(
        [{"st_unit": "st_rle", "point": {"n": 64, "mean_run": 4}, "mode": "sink",
          "with_baseline": True}]))

    def simulate_kernel(pts, **kw):
        return {"ok": True, "results": _st_runs(""), "params": st_config.params(),
                "mp_params": P, "verdict": {"tools": {"verilator": "5"}}}

    monkeypatch.setattr("agentsparse.harness.stream.sim.kernel_run.simulate_kernel",
                        simulate_kernel)
    assert cli.main(["-C", str(stream_study), "harness", "sim", "--points",
                     str(stream_study / "sim_points.json")]) == 0
    recs = results.load(stream_study)
    assert len(recs) == 2 and {r["tier"] for r in recs} == {"sim_rtl"}
    assert {r["params"]["memory"] for r in recs} == {"hbm_u280_banks2"}
    assert recs[0]["params"] == recs[1]["params"]  # the baseline at its unit's point
    # a study parameter is refused: the stream kernel would not apply it
    with pytest.raises(SystemExit, match="study parameter"):
        cli.main(["-C", str(stream_study), "harness", "sim", "--points",
                  str(stream_study / "sim_points.json"), "--set", "DEPTH=16"])


def test_stream_records_name_cfg_w_and_fail_on_a_violation(tmp_path):
    """(mutant st_ok survived; CFG_W applied but not recorded)"""
    from agentsparse.harness.stream import records as st_records

    root = tmp_path / "s"
    root.mkdir()
    (root / "study.toml").write_text('[study]\nname = "s"\ntop = "u"\n\n[harness]\n'
                                     'name = "stream"\n')
    p = st_config.params({"CFG_W": 16})
    res = {"unit": "st_rle", "role": "candidate", "point": {"n": 8}, "bit_exact": True,
           "mismatches": [], "protocol_violations": ["out_valid dropped"],
           "traffic": {"source": "full", "consumer": "sink"},
           "counters": {"busy_cycles": 9, "in_beats": 8, "out_beats": 4, "latency_cycles": 1,
                        "in_stall_cycles": 0, "out_stall_cycles": 0},
           "in_beats_per_cycle": 0.9, "out_beats_per_cycle": 0.4,
           "memory_model": {"preset": "hbm_u280_banks2"}}
    (params,) = st_records.paired_params([res], p)
    assert params["CFG_W"] == 16
    rec = st_records.record_run(root, res, params, tier="sim_rtl", tools={})
    assert rec["ok"] is False
    rec = st_records.record_run(root, {**res, "protocol_violations": [], "bit_exact": False,
                                       "mismatches": ["x"]}, params, tier="sim_rtl", tools={})
    assert rec["ok"] is False
    assert "CFG_W" not in st_records.paired_params([res], st_config.params())[0]


# ── the card hosts report when they ran and what the card held ─────────────────────────


class _FakeDevice:
    """XRT's device as the card hosts drive it, without a card: the MAGIC and GEOMETRY
    registers answer for the build."""

    def __init__(self, card, p=None, n_units=2):
        from agentsparse.harness.memory_path.model import csr

        self.csr, self.p, self.n = csr, p, n_units
        self.loaded = None

    def load_xclbin(self, path):
        self.loaded = path

    def open_cu(self, name):
        pass

    def reg_read(self, off):
        if off == self.csr.MAGIC:
            return self.csr.MAGIC_VALUE
        if off == self.csr.GEOMETRY:
            return self.csr.geometry(self.p, self.n)
        return 0

    def arg_bank(self, name, i):
        return 0

    def close(self):
        pass


def _host_result(capsys) -> dict[str, Any]:
    out = capsys.readouterr().out
    line = next(ln for ln in out.splitlines() if ln.startswith("RESULT "))
    return json.loads(line[len("RESULT "):])


def test_the_memory_path_host_reports_started_and_loaded(tmp_path, monkeypatch, capsys):
    """(review mutant R7: the host omitting ``loaded`` survived)"""
    from agentsparse.harness.memory_path.host import run_point
    from agentsparse.results import card_identity

    x = _build(tmp_path / "b", UUID_B, 256)
    monkeypatch.setattr(run_point, "Device", lambda card: _FakeDevice(card, P))
    monkeypatch.setattr(run_point, "run_job", lambda *a, **k: {"bit_exact": True})
    monkeypatch.setattr(card_identity, "loaded_on_card",
                        lambda card: {"uuid": UUID_B, "device": f"dev{card}"})
    assert run_point.main(["--xclbin", str(x), "--unit", "mp_passthrough", "--card", "3",
                           "--point", json.dumps({"beats": 16})]) == 0
    res = _host_result(capsys)
    assert res["loaded"] == {"uuid": UUID_B, "device": "dev3"}
    assert res["started"][:4].isdigit() and "T" in res["started"]


def test_the_stream_host_reports_started_and_loaded(tmp_path, monkeypatch, capsys):
    """(review mutant R8: the host omitting ``loaded`` survived)"""
    from agentsparse.harness.memory_path.host import xrt_shim
    from agentsparse.harness.stream.host import run_point
    from agentsparse.results import card_identity

    x = _st_build(tmp_path / "st", UUID_B, 32)
    monkeypatch.setattr(xrt_shim, "Device", lambda card: _FakeDevice(card, P))
    monkeypatch.setattr(run_point, "one", lambda *a, **k: {"bit_exact": True})
    monkeypatch.setattr(card_identity, "loaded_on_card",
                        lambda card: {"uuid": UUID_B, "device": f"dev{card}"})
    assert run_point.main(["--xclbin", str(x), "--card", "1",
                           "--point", json.dumps({"st_unit": "st_rle", "n": 8})]) == 0
    res = _host_result(capsys)
    assert res["loaded"] == {"uuid": UUID_B, "device": "dev1"} and res["started"]


def test_a_bitstream_beside_another_builds_json_is_refused(study, tmp_path, monkeypatch):
    """The link writes the bitstream's sha256 beside build.json; a bitstream that is not
    that one (copied beside another build's build.json) is refused, and so is one other
    than the bitstream build.json names in an unmoved build directory."""
    from agentsparse.harness import cli as hcli

    x = _build(tmp_path / "b512", UUID_B, 512)
    _card(monkeypatch, _mp_runs, loaded=UUID_B)
    (x.parent / hcli.XCLBIN_DIGEST).write_text(
        hashlib.sha256(b"another bitstream").hexdigest() + "  mp_krnl.xclbin\n")
    with pytest.raises(SystemExit, match="another build's bitstream"):
        cli.main(["-C", str(study), "deploy", "run", "--points", str(study / "points.json"),
                  "--xclbin", str(x)])
    (x.parent / hcli.XCLBIN_DIGEST).write_text(
        hashlib.sha256(x.read_bytes()).hexdigest() + "  mp_krnl.xclbin\n")
    assert cli.main(["-C", str(study), "deploy", "run", "--points",
                     str(study / "points.json"), "--xclbin", str(x)]) == 0
    (x.parent / hcli.XCLBIN_DIGEST).unlink()
    info = json.loads((x.parent / "build.json").read_text())
    other = _xclbin(x.parent / "other.xclbin", UUID_A)
    (x.parent / "build.json").write_text(json.dumps({**info, "xclbin": str(x)}))
    with pytest.raises(SystemExit, match="describes mp_krnl.xclbin, not other.xclbin"):
        cli.main(["-C", str(study), "deploy", "run", "--points", str(study / "points.json"),
                  "--xclbin", str(other)])


def _run_link(root: Path, fail_sha: bool, monkeypatch) -> tuple[Path, Any]:
    """Execute the generated link script with a stand-in v++ and settings script, in a
    path with a space; ``fail_sha``: the settings make ``sha256sum`` fail."""
    import subprocess

    from agentsparse.harness.memory_path.fpga import build

    monkeypatch.setenv("ASP_LINK_KEEP", "all")  # no linkkeep step: not under test here
    bindir = root / "bin dir"
    bindir.mkdir(parents=True)
    vpp = bindir / "v++"
    vpp.write_text('#!/bin/bash\nwhile [ $# -gt 0 ]; do [ "$1" = "-o" ] && '
                   '{ echo fakexclbin > "$2"; }; shift; done\nexit 0\n')
    vpp.chmod(0o755)
    settings = root / "settings.sh"
    settings.write_text(f'export PATH="{bindir}:$PATH"\n' + (
        'sha256sum() { echo "write error" >&2; return 1; }\n' if fail_sha else ""))
    bdir = root / "build dir"
    bdir.mkdir()
    prep = {"build_dir": str(bdir), "name": "k", "clk_mhz": 300,
            "xclbin": str(bdir / "k.xclbin"), "xo": str(bdir / "k.xo")}
    (bdir / "k.xo").write_text("xo")
    script = bdir / "link.sh"
    script.write_text(build.link_script(prep, {"vitis_settings": str(settings),
                                               "platform": "p"}))
    script.chmod(0o755)
    run = subprocess.run([str(script)], cwd=bdir, capture_output=True, text=True,
                         timeout=60)
    return bdir, run


def test_the_link_writes_the_bitstreams_digest(tmp_path, monkeypatch):
    bdir, run = _run_link(tmp_path / "ok", False, monkeypatch)
    assert run.returncode == 0
    assert (bdir / "link_exit.txt").read_text().strip() == "0"
    assert (bdir / "link_finished.txt").is_file()
    digest = (bdir / "xclbin.sha256").read_text().split()[0]
    assert digest == hashlib.sha256((bdir / "k.xclbin").read_bytes()).hexdigest()
    assert not (bdir / "xclbin.sha256.tmp").exists()


def test_a_failed_digest_never_fails_the_link(tmp_path, monkeypatch):
    """(under set -e a failing sha256sum aborted the script after the link:
    no link_exit.txt, no link_finished.txt, an empty digest that refused the bitstream)"""
    bdir, run = _run_link(tmp_path / "bad", True, monkeypatch)
    assert (bdir / "link_exit.txt").read_text().strip() == "0"
    assert (bdir / "link_finished.txt").is_file()
    assert not (bdir / "xclbin.sha256").exists() and not (bdir / "xclbin.sha256.tmp").exists()
    assert "xclbin.sha256 not written" in run.stderr


def test_an_empty_digest_file_is_no_digest(tmp_path):
    from agentsparse.harness import cli as hcli

    x = _xclbin(tmp_path / "b" / "mp_krnl.xclbin", UUID_B)
    (x.parent / hcli.XCLBIN_DIGEST).write_text("")
    assert hcli.not_this_build(x, {"build_dir": str(x.parent), "xclbin": str(x)}) == ""
    assert "describes" in hcli.not_this_build(
        x, {"build_dir": str(x.parent), "xclbin": str(x.parent / "other.xclbin")})


def test_the_slices_card_runner_records_what_ran(tmp_path, monkeypatch):
    """The slice sweep's card rows recorded the file name only."""
    from agentsparse.harness import cli as hcli
    from agentsparse.harness.memory_path.slices import run as slices
    from agentsparse.harness.memory_path.slices import sweep
    from agentsparse.hwtools import xclbin as xb
    from agentsparse.hwtools import xrt

    monkeypatch.setattr(xb, "xclbinutil_path", lambda: None)
    monkeypatch.setattr(hcli, "_xrt_setup", lambda: "/dev/null")
    monkeypatch.setattr(xrt, "check", lambda: {"version": "test"})
    monkeypatch.delenv("XCL_EMULATION_MODE", raising=False)
    x = _build(tmp_path / "b", UUID_B, 256)
    spec = {"unit": sweep.UNIT, "point": {"pattern": "runs", "n": 32}, "mode": "sink"}
    monkeypatch.setattr(sweep, "card_specs", lambda: [spec])
    _card(monkeypatch, lambda s: [_mp_run(sweep.UNIT, "candidate")], loaded=UUID_B)
    monkeypatch.setattr(slices.launch, "shell", hcli.launch.shell)
    rows = tmp_path / "rows_card.jsonl"
    assert slices.main(["card", "--xclbin", str(x), "--out", str(rows)]) == 0
    (row,) = slices.read_rows(rows)
    t = row["result"]["runs"][0]["card_tools"]
    assert t["xclbin_sha256"] == hashlib.sha256(x.read_bytes()).hexdigest()
    assert t["card_xclbin_check"] == "match" and t["identity_verified"] == "true"
    # recorded into a study, the identity is in the record's tools
    root = tmp_path / "s"
    root.mkdir()
    (root / "study.toml").write_text('[study]\nname = "s"\ntop = "u"\n')
    monkeypatch.setattr(slices, "STUDY", root)
    assert slices.main(["record", "--rows", str(rows)]) == 0
    (rec,) = results.load(root)
    assert rec["tier"] == "fpga" and rec["tools"]["xclbin_sha256"] == t["xclbin_sha256"]
    monkeypatch.setenv("XCL_EMULATION_MODE", "hw_emu")
    assert slices.main(["card", "--xclbin", str(x), "--out", str(tmp_path / "e.jsonl")]) == 2


@pytest.mark.parametrize("harness", ["operator", "stream"])
def test_every_harness_deploy_run_refuses_the_xrt_emulator(tmp_path, monkeypatch, harness):
    root = tmp_path / "s"
    root.mkdir()
    (root / "study.toml").write_text(f'[study]\nname = "s"\ntop = "u"\n\n[harness]\n'
                                     f'name = "{harness}"\n')
    monkeypatch.setenv("XCL_EMULATION_MODE", "sw_emu")
    assert cli.main(["-C", str(root), "deploy", "run", "--xclbin", str(tmp_path / "x")]) == 2
    assert not (root / "results" / "records.jsonl").exists()


def test_the_runtime_card_refuses_the_xrt_emulator_before_opening(tmp_path, monkeypatch):
    """Program runs, engine runs, scenarios and operator calls on the card all open the
    card through ``runtime.card._Card``: refused there before build.json, the lock or XRT
    is touched (the bitstream named here does not even exist)."""
    from agentsparse.runtime.card import RuntimeCallError, _Card

    monkeypatch.setenv("XILINX_XRT", str(tmp_path))
    monkeypatch.setenv("XCL_EMULATION_MODE", "hw_emu")
    lock = tmp_path / "card.lock"
    with pytest.raises(RuntimeCallError, match="XCL_EMULATION_MODE=hw_emu"):
        _Card(tmp_path / "missing" / "op_krnl.xclbin", 0, lock=str(lock))
    assert not lock.exists()


def test_asp_xclbin_run_refuses_the_xrt_emulator_before_writing(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from agentsparse.foreign import runner

    monkeypatch.setenv("XCL_EMULATION_MODE", "sw_emu")
    out = tmp_path / "out"
    with pytest.raises(runner.RunError, match="XCL_EMULATION_MODE=sw_emu"):
        runner.run(SimpleNamespace(outdir=out))
    assert not out.exists()
