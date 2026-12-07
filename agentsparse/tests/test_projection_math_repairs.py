"""Regression tests for projection-math fixes: projection physics,
operator & testbench traffic accounting, bridge multi-record import & mismatch
propagation, ASIC/Vivado DRC, hold, fmax, activity failure & provenance fixes,
cost record clk_mhz & clean CLI slot errors, and runner/conftest
reliability fixes."""

from __future__ import annotations

import asyncio
import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from agentsparse import cli, project, results
from agentsparse.asic import design as asic_design
from agentsparse.asic import platform as asic_platform
from agentsparse.asic import reports as asic_reports
from agentsparse.asic import run as asic_run
from agentsparse.bridge.evidence import from_document, import_documents, records_from_document
from agentsparse.estimators.hbm_pricing import hbm_pricing
from agentsparse.flow import hls, regress, rtl, tb
from agentsparse.harness.operator import cli as op_cli
from agentsparse.hwtools import slots, vivado
from agentsparse.project import landing

ROOT = Path(__file__).resolve().parents[1]
ASIC_FIX = Path(__file__).parent / "fixtures" / "asic"
DOSSIER_FIX = Path(__file__).parent / "fixtures" / "dossier" / "study"


@pytest.fixture(autouse=True)
def _restore_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


def _load_run_tests():
    script = ROOT / "scripts" / "run_tests.py"
    spec = importlib.util.spec_from_file_location("run_tests_mod", script)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["run_tests_mod"] = mod
    spec.loader.exec_module(mod)
    return mod


def _import_op_common(monkeypatch):
    if importlib.util.find_spec("cocotb") is None:
        fake_cocotb = SimpleNamespace(start_soon=lambda _c: None,
                                      test=lambda *_a, **_k: (lambda f: f))
        fake_clock = SimpleNamespace(Clock=object)
        fake_triggers = SimpleNamespace(FallingEdge=object, ReadOnly=object, RisingEdge=object)
        monkeypatch.setitem(sys.modules, "cocotb", fake_cocotb)
        monkeypatch.setitem(sys.modules, "cocotb.clock", fake_clock)
        monkeypatch.setitem(sys.modules, "cocotb.triggers", fake_triggers)
        monkeypatch.delitem(sys.modules, "agentsparse.harness.operator.tb.common", raising=False)
    from agentsparse.harness.operator.tb import common

    return common


# ── Runner & conftest fixes ──────────────────────────────────────────────────────────────


def test_runner_short_tmpdir_devnull_and_pythonpath(tmp_path, monkeypatch):
    rt = _load_run_tests()
    monkeypatch.setenv("PYTHONPATH", "/tmp/other_pkg")
    code = rt.main(["--tier", "ci", "--files", "tests/test_test_tiers.py", "--plan"])
    assert code == 0

    seen: dict[str, object] = {}

    class FakeProc:
        pid = 999999

        def wait(self, timeout=None):
            return 0

    def fake_popen(cmd, **kw):
        seen["env"] = kw["env"]
        seen["stdin"] = kw.get("stdin")
        return FakeProc()

    monkeypatch.setattr(rt.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(rt, "kill_group", lambda proc: None)
    tier = rt.TIERS["merge"]
    args = SimpleNamespace(
        python=sys.executable, slot_wait=10.0, asic_route=False, test_timeout=None,
        unit_timeout=60.0, wall=600.0, keep_tmp=False, no_audit=True, pytest_arg=[],
    )
    log_dir = tmp_path / "logs"
    log_dir.mkdir()
    base_env = {"PATH": os.environ.get("PATH", ""),
                "PYTHONPATH": os.pathsep.join([str(ROOT), "/tmp/other_pkg"])}
    runner = rt.Runner(tier, args, log_dir, base_env)
    unit = rt.Unit("test_very_long_unit_name_for_yosys_abc_pty_limit.py",
                   ["tests/test_test_tiers.py"], 1.0, phase=tier.phases[0], items=1)
    runner.run_unit(unit)
    assert seen["stdin"] == subprocess.DEVNULL
    tmpdir = str(seen["env"]["TMPDIR"])
    assert Path(tmpdir).name.startswith("asp-t-")
    assert len(tmpdir) < 40, f"TMPDIR {tmpdir!r} >= 40 chars triggers yosys-abc 0.68 PTY hang"
    pp_parts = str(seen["env"]["PYTHONPATH"]).split(os.pathsep)
    assert Path(pp_parts[0]).resolve() == ROOT


def test_conftest_timeout_handles_redirected_stderr(monkeypatch):
    import asp_suite_conftest as conftest  # tests/conftest.py, whatever ran before

    monkeypatch.setenv(conftest.TIMEOUT_ENV, "0.03")
    monkeypatch.setattr(sys, "stderr", io.StringIO())
    monkeypatch.setattr(sys, "__stderr__", io.StringIO())
    item = SimpleNamespace(nodeid="tests/test_projection_math_repairs.py::fake_slow")
    gen = conftest.pytest_runtest_call(item)
    next(gen)
    with pytest.raises(conftest.TestTimeout, match="ran past 0.03 s") as exc_info:
        time.sleep(0.08)
    with pytest.raises(conftest.TestTimeout):
        gen.throw(exc_info.value)


# ── Projection physics fixes ─────────────────────────────────────────────────────────────


def test_cxl_decompressor_does_not_fabricate_link_speedup():
    """A 4x DRAM decompressor emits the full 1 MiB output over the 23 GB/s CXL link just
    like the uncompressed baseline: link-bound speedup is ~1.0x, never 4.0x."""
    spot = landing.get("cxl_type3_expander")
    # Candidate reads 256 KiB (8192 x 32 B) and emits 1 MiB; baseline reads & emits 1 MiB.
    cand = landing.Side(((512, 16),), beat_bytes=32, out_bytes=1048576.0)
    base = landing.Side(((2048, 16),), beat_bytes=32, out_bytes=1048576.0)
    res = landing.project_pair(spot, cand, base)
    assert res["cand"]["binding"] == "consumer"
    assert res["base"]["binding"] == "consumer"
    assert res["nominal"]["speedup"] == pytest.approx(1.0, rel=1e-9)


def test_cxl_matvec_prices_internal_reads_at_dram_and_derives_out_beats(tmp_path):
    """Near-data reduction (11.5 MiB DRAM read -> 8 KiB output) binds on 200 GB/s local
    DRAM, not the 23 GB/s CXL host link; memory-path out_beats*OUT_BEATS derives out_bytes."""
    spot = landing.get("cxl_type3_expander[in_flight=128]")
    # 11.5 MiB internal weight read (22528 x 16 x 32 B), only 8 KiB output sums delivered.
    dense = landing.Side(((22528, 16),), beat_bytes=32, out_bytes=8192.0)
    buggy = landing.Side(((22528, 16),), beat_bytes=32, out_bytes=None)
    units = {k: c.unit for k, c in spot.coefficients.items()}
    priced = landing.price_job(dense, spot.nominal(), units)
    throttled = landing.price_job(buggy, spot.nominal(), units)
    assert priced["binding"] == "port"
    assert throttled["binding"] == "consumer"
    assert throttled["time_us"] / priced["time_us"] > 8.0

    # End-to-end record binding: memory-path decompressor with OUT_BEATS=4 and out_beats.
    dst = tmp_path / "mp_study"
    dst.mkdir()
    (dst / "study.toml").write_text('[study]\nname = "mp"\ntop = "u"\n')
    common_p = {"BEAT_W": 256, "MAX_BURST": 16, "OUT_BEATS": 4, "mode": "sink"}
    results.append(dst, results.record(
        dst, link="behaviour", tier="fpga", role="candidate", unit="mp_decomp4",
        harness="memory-path", params=common_p, tools={"xrt": "2.16"},
        metrics={"requests": 512, "beats_per_request": 16.0, "bytes_read": 262144,
                 "out_beats": (8192, "count"), "port_efficiency": 0.95, "cycles": 8600}))
    results.append(dst, results.record(
        dst, link="behaviour", tier="fpga", role="baseline", unit="mp_passthrough",
        harness="memory-path", params=common_p, tools={"xrt": "2.16"},
        metrics={"requests": 2048, "beats_per_request": 16.0, "bytes_read": 1048576,
                 "out_beats": (8192, "count"), "port_efficiency": 0.98, "cycles": 33400}))
    projs, skipped = project.run("request_pricing", results.load(dst), dest=dst, record=False,
                                 settings={"spot": "cxl_type3_expander"})
    assert not skipped and len(projs) == 1
    assert projs[0].values["out_bytes"] == 8192 * 4 * 32
    assert projs[0].records[0]["metrics"]["speedup"]["value"] == pytest.approx(1.0, rel=1e-9)

    # Fallback note when out_bytes / out_beats are absent on a spot with consumer_bandwidth.
    fn = project.get("request_pricing").fn
    fb = fn({"requests": 64, "beats_per_request": 16.0, "profile": "axi3_hbm_pc_256",
             "fixed_cycles": 0, "spot": "cxl_type3_expander"})
    assert "consumer_bandwidth priced on the bytes read" in fb["note"]


def test_one_sided_out_bytes_is_refused():
    """Only one side with an output volume would price that side on its output and the
    other on everything it read: a made-up ratio. Both or neither, else an error."""
    fn = project.get("request_pricing").fn
    pair = {"requests": 64, "beats_per_request": 16.0, "base_requests": 256,
            "base_beats_per_request": 16.0, "profile": "axi3_hbm_pc_256", "fixed_cycles": 0,
            "spot": "cxl_type3_expander"}
    with pytest.raises(ValueError, match="only the candidate has"):
        fn({**pair, "out_bytes": 8192.0})
    with pytest.raises(ValueError, match="only the baseline has"):
        fn({**pair, "base_out_bytes": 8192.0})
    both = fn({**pair, "out_bytes": 8192.0, "base_out_bytes": 8192.0})
    assert "priced on the bytes read" not in both["note"]
    neither = fn(pair)
    assert "priced on the bytes read" in neither["note"]
    # A spot without a consumer term does not care.
    fn({**pair, "spot": "ddr5_controller", "out_bytes": 8192.0})


def test_sub_granule_requests_include_bus_overfetch():
    """Scattered 32 B reads on a 64 B DDR5 bus pay full-granule bus bytes on the port term
    (request_bytes_kind = "atom"), capping useful delivered port_efficiency at 50 %. At the
    H100 TMA a request is *at most* one 128 B line answered in 32 B sectors
    (request_bytes_kind = "max"), so a 32 B read moves 32 B."""
    side_32b = landing.Side(((4096, 1),), beat_bytes=32)
    ddr5 = landing.get("ddr5_controller[latency=1,in_flight=512,residual=0]")
    p_ddr5 = landing.project_pair(ddr5, side_32b, None)["cand"]
    assert p_ddr5["bus_bytes"] == 4096 * 64
    assert p_ddr5["binding"] == "port"
    assert p_ddr5["port_efficiency"] == pytest.approx(0.5, rel=1e-9)

    tma = landing.get(
        "nvidia_tma_h100[latency=1,in_flight=512,request_issue=0.01,op_issue=0.01,"
        "op_latency=0,ops_in_flight=512,job_setup=0]"
    )
    assert tma.request_bytes_kind == "max" and ddr5.request_bytes_kind == "atom"
    p_tma = landing.project_pair(tma, side_32b, None)["cand"]
    assert p_tma["bus_bytes"] == 4096 * 32
    assert p_tma["spot_requests"] == 4096


def test_fixed_fetch_unit_is_a_stated_spot_property(tmp_path):
    """The rounding rule comes from the spot file's request_bytes_kind, not from its
    status: a file without it is refused, and every shipped spot states it."""
    for name in landing.available():
        assert landing.get(name).request_bytes_kind in landing.REQUEST_BYTES_KINDS
    src = (landing.SPOT_DIR / "ddr5_controller.toml").read_text()
    bad = tmp_path / "ddr5_controller.toml"
    bad.write_text(src.replace('request_bytes_kind = "atom"\n', ""))
    with pytest.raises(landing.SpotError, match="missing 'request_bytes_kind'"):
        landing.load_file(bad)
    bad.write_text(src.replace('request_bytes_kind = "atom"', 'request_bytes_kind = "line"'))
    with pytest.raises(landing.SpotError, match="request_bytes_kind 'line'"):
        landing.load_file(bad)


def test_request_pricing_banked_profiles_require_and_forward_locality(tmp_path):
    fn = project.get("request_pricing").fn
    for banked in ("axi3_hbm_pc_256_banks", "axi3_hbm_pc_256_banks2"):
        with pytest.raises(ValueError, match="requires row-locality and bank-activation"):
            fn({"requests": 256, "beats_per_request": 4.0, "profile": banked, "fixed_cycles": 0})

    got = fn({
        "requests": 256, "beats_per_request": 4.0, "profile": "axi3_hbm_pc_256_banks2",
        "fixed_cycles": 0, "local_requests": 192, "bank_activations": 20, "bank_busy": 350.0,
    })
    direct = hbm_pricing(
        [{"name": "stream", "ports": [{"name": "port", "requests": [(256, 4)],
                                       "local_requests": 192, "bank_activations": 20,
                                       "bank_busy": 350.0}]}],
        profile="axi3_hbm_pc_256_banks2",
    )
    assert got["candidate"]["cycles"] == pytest.approx(direct["cycles"])

    # Binds row_hits / bank_activations (busiest bank) directly from behaviour records.
    dst = tmp_path / "bank_study"
    dst.mkdir()
    (dst / "study.toml").write_text('[study]\nname = "b"\ntop = "u"\n')
    for role, reqs, hits, acts in (("candidate", 256, 200, 12), ("baseline", 512, 480, 16)):
        results.append(dst, results.record(
            dst, link="behaviour", tier="sim_rtl", role=role, unit="u", harness="memory-path",
            params={"N": 1024, "memory": "hbm_u280_banks2"}, tools={"verilator": "5"},
            metrics={"requests": reqs, "beats_per_request": 4.0,
                     "row_hits": (hits, "count"), "bank_activations": (acts, "count")}))
    projs, skipped = project.run("request_pricing", results.load(dst), dest=dst, record=False,
                                 settings={"profile": "axi3_hbm_pc_256_banks"})
    assert not skipped and len(projs) == 1
    assert "speedup" in projs[0].records[0]["metrics"]
    assert projs[0].values["bank_activations"] == 12


def test_all_bank_activations_counter_is_not_read_as_busiest_bank(tmp_path):
    """hwtools.sim's ``activations`` counts row openings in every bank; hbm_pricing's
    bank_activations is the busiest bank's. A record with only the former is refused."""
    dst = tmp_path / "bank_study2"
    dst.mkdir()
    (dst / "study.toml").write_text('[study]\nname = "b"\ntop = "u"\n')
    for role, reqs in (("candidate", 256), ("baseline", 512)):
        results.append(dst, results.record(
            dst, link="behaviour", tier="sim_rtl", role=role, unit="u", harness="memory-path",
            params={"N": 1024, "memory": "hbm_u280_banks2"}, tools={"verilator": "5"},
            metrics={"requests": reqs, "beats_per_request": 4.0,
                     "row_hits": (100, "count"), "activations": (512, "count")}))
    projs, skipped = project.run("request_pricing", results.load(dst), dest=dst,
                                 record=False, settings={"profile": "axi3_hbm_pc_256_banks"})
    assert not projs
    assert "busiest bank" in str(skipped) and "all-bank `activations`" in str(skipped)


def test_paired_lower_tier_beats_unpaired_higher_tier(tmp_path):
    dst = tmp_path / "pair_study"
    dst.mkdir()
    (dst / "study.toml").write_text('[study]\nname = "p"\ntop = "u"\n')
    # Paired sim_rtl behaviour records + unpaired fpga candidate record.
    for role, reqs in (("candidate", 128), ("baseline", 512)):
        results.append(dst, results.record(
            dst, link="behaviour", tier="sim_rtl", role=role, unit="u", harness="operator",
            params={"K": 8, "memory": "hbm_u280_banks2"}, tools={"verilator": "5"},
            metrics={"requests": reqs, "beats_per_request": 16.0}))
    results.append(dst, results.record(
        dst, link="behaviour", tier="fpga", role="candidate", unit="u", harness="operator",
        params={"K": 8}, tools={"xrt": "2.16"},
        metrics={"requests": 128, "beats_per_request": 16.0}))

    projs, skipped = project.run("request_pricing", results.load(dst), dest=dst, record=False)
    assert not skipped and len(projs) == 1
    cand_rec = projs[0].records[0]
    assert "speedup" in cand_rec["metrics"]
    assert projs[0].result["baseline"] is not None


# ── Operator & testbench traffic accounting fixes ────────────────────────────────────────


def test_per_elem_scales_counts_and_keeps_cycles_and_elems_of_the_call(monkeypatch):
    """harness.md: ``cycles`` is the call's busy cycles and ``elems`` its logical items;
    ``per_elem`` states the counts per item; the ratios are the call's."""
    common = _import_op_common(monkeypatch)

    env = SimpleNamespace(
        memory=SimpleNamespace(name="hbm_u280", stats=lambda: {"beats": 64, "requests": 8}),
        active_cycles=320,
    )
    whole = common.traffic(env, 400, elems=8, beat_bytes=32, per_elem=False)
    per = common.traffic(env, 400, elems=8, beat_bytes=32, per_elem=True)

    assert per["cycles"] == 400 and per["elems"] == 8
    assert whole["cycles"] == 400 and whole["elems"] == 8
    assert per["bytes_read"] == (256.0, "bytes") and whole["bytes_read"] == (2048.0, "bytes")
    assert per["requests"] == (1.0, "count")
    assert per["res_active_cycles"] == (40.0, "cycles")
    assert per["port_efficiency"] == whole["port_efficiency"]
    folded = op_cli._traffic_metrics([{"memory": "hbm_u280", "metrics": per}])
    assert folded["cycles_per_elem"] == pytest.approx(50.0)


def test_multi_call_env_resets_active_cycles_and_memory_deltas(monkeypatch):
    common = _import_op_common(monkeypatch)

    async def _noop_trigger(*_a, **_kw):
        await asyncio.sleep(0)

    monkeypatch.setattr(common, "ReadOnly", _noop_trigger)
    monkeypatch.setattr(common, "FallingEdge", _noop_trigger)

    class Sig:
        def __init__(self, v: int = 0) -> None:
            self.value = v

    class FakeDut:
        """Issues one 4-beat read at the cycle after start, waits 6 cycles, pulses done."""

        def __init__(self) -> None:
            self.clk = object()
            for name in ("start", "cfg_frames", "cfg_user", "cfg_opnd_base", "cfg_opnd_bytes",
                         "req_valid", "req_ready", "req_tag", "req_addr", "req_beats",
                         "rsp_valid", "rsp_ready", "rsp_data", "rsp_tag", "rsp_last", "done"):
                setattr(self, name, Sig(0))
            self.rsp_ready.value = 1
            self._rem = 0
            self._issued = False

        def step(self) -> None:
            self.done.value = 0
            self.req_valid.value = 0
            if self.start.value:
                self._rem = 8
                self._issued = False
            elif self._rem > 0:
                if not self._issued:
                    self.req_valid.value = 1
                    self.req_tag.value = 0
                    self.req_addr.value = 0
                    self.req_beats.value = 4
                    if self.req_ready.value:
                        self._issued = True
                self._rem -= 1
                if self._rem == 0:
                    self.done.value = 1

    class StepHook:
        def drive(self, e):
            e.dut.step()

        def sample(self, e):
            pass

    dut = FakeDut()
    image = {i * 32: bytes(32) for i in range(8)}
    mem = common.FixedMemory(image, beat_bytes=32, latency=1)
    env = common.OperatorUnitEnv(dut, 0, memory=mem, hooks=[StepHook()])

    async def _two_calls():
        c1 = await env.call(1, 0, [0, 0, 0, 0], [128, 0, 0, 0])
        t1 = common.traffic(env, c1, elems=1, beat_bytes=32)
        await env.run(3)  # idle gap between calls
        c2 = await env.call(1, 0, [0, 0, 0, 0], [128, 0, 0, 0])
        t2 = common.traffic(env, c2, elems=1, beat_bytes=32)
        return t1, t2

    t1, t2 = asyncio.run(_two_calls())
    assert t1["bytes_read"] == (128, "bytes") and t2["bytes_read"] == (128, "bytes")
    assert t1["requests"] == (1, "count") and t2["requests"] == (1, "count")
    assert 0 < t2["port_efficiency"][0] <= 1.0
    assert t2["res_active_cycles"] == t1["res_active_cycles"]


def test_multi_call_fold_sums_cycles_and_elems_and_refuses_a_disagreement(
        tmp_path, monkeypatch):
    """The folds keep what the contract says: cycles and elems summed (cycles_per_elem over
    every call); every other metric must agree across the calls. Before 2026-11-27 the
    last report's was kept (contract harness.md then); since the contract adopted the report
    fold of 2026-11-27 a disagreement is refused, in both folds (no record)."""
    call1 = {
        "cycles": 100, "elems": 2,
        "bytes_read": [2048.0, "bytes"], "requests": [4, "count"],
        "port_efficiency": [0.64, "fraction"],
    }
    call2 = {
        "cycles": 300, "elems": 2,
        "bytes_read": [1024.0, "bytes"], "requests": [4, "count"],
        "port_efficiency": [32.0 / 300.0, "fraction"],
    }
    lines = [{"memory": "hbm_u280", "metrics": call1}, {"memory": "hbm_u280", "metrics": call2}]
    with pytest.raises(tb.ReportError, match="bytes_read, port_efficiency"):
        op_cli._traffic_metrics(lines)

    rep_file = tmp_path / "tb.jsonl"
    monkeypatch.setenv(tb.ENV, str(rep_file))
    tb.report(**{k: tuple(v) if isinstance(v, list) else v for k, v in call1.items()})
    tb.report(**{k: tuple(v) if isinstance(v, list) else v for k, v in call2.items()})
    with pytest.raises(tb.ReportError, match="disagree"):
        tb.summarize(tb.read(rep_file))

    # calls that agree on everything but the counts fold as before
    agree = {k: v for k, v in call2.items() if k in ("cycles", "elems", "requests")}
    m = op_cli._traffic_metrics([
        {"memory": "hbm_u280", "metrics": {"cycles": 100, "elems": 2, "requests": [4, "count"]}},
        {"memory": "hbm_u280", "metrics": agree}])
    assert m["cycles"] == 400 and m["elems"] == (4, "count") and m["cycles_per_elem"] == 100
    assert m["requests"] == (4, "count")


# ── Bridge evidence import fixes ─────────────────────────────────────────────────────────


def test_import_multi_record_dedupes_and_propagates_mismatch_failure(tmp_path):
    study = tmp_path / "s"
    (study / "model").mkdir(parents=True)
    (study / "study.toml").write_text('[study]\nname = "s"\ntop = "u"\n')
    (study / "model" / "config.py").write_text('PARAMS = {"K": 704, "N_IN": 5632}\n')

    acc_block = {
        "link": "accuracy", "tier": "eval", "ok": True, "role": "candidate",
        "variant": "card-run", "params": {"k": 704, "n_in": 5632}, "workload": "wikitext",
        "metrics": {"ppl": {"value": 12.34, "unit": "1"}}, "tools": {"tmi": "0.1"},
    }
    fn_ok = {
        "link": "function", "tier": "fpga", "ok": True, "role": "candidate",
        "variant": "card-run", "params": {"k": 704, "n_in": 5632}, "workload": "wikitext",
        "metrics": {
            "vectors": {"value": 100, "unit": "count"},
            "frames_checked": {"value": 100, "unit": "count"},
            "words_checked": {"value": 204800, "unit": "count"},
            "words_mismatched": {"value": 0, "unit": "count"},
            "mismatches": {"value": 0, "unit": "count"},
            "bit_exact": {"value": True, "unit": "bool"},
        },
        "tools": {"tmi": "0.1"},
    }
    doc_pass = tmp_path / "card_pass.json"
    doc_pass.write_text(json.dumps({"record": acc_block, "records": [acc_block, fn_ok]}))

    recs = records_from_document(study, doc_pass)
    assert len(recs) == 2
    assert [(r["link"], r["tier"], r["ok"]) for r in recs] == [
        ("accuracy", "eval", True), ("function", "fpga", True)
    ]
    assert recs[1]["metrics"]["words_checked"]["value"] == 204800

    done = import_documents(study, [doc_pass])
    assert [d["status"] for d in done] == ["imported", "imported"]
    assert len(results.load(study)) == 2
    again = import_documents(study, [doc_pass])
    assert [d["status"] for d in again] == ["duplicate", "duplicate"]

    # Failing full-check run: doc["record"]["ok"] was True in JSON, words_mismatched > 0!
    fn_bad = {
        **fn_ok, "variant": "card-bad",
        "metrics": {**fn_ok["metrics"], "words_mismatched": {"value": 5, "unit": "count"}},
    }
    acc_bad = {**acc_block, "variant": "card-bad", "ok": True}
    doc_fail = tmp_path / "card_fail.json"
    doc_fail.write_text(json.dumps({"record": acc_bad, "records": [acc_bad, fn_bad]}))
    assert from_document(study, doc_fail)["ok"] is False
    bad_recs = records_from_document(study, doc_fail)
    assert len(bad_recs) == 2 and all(r["ok"] is False for r in bad_recs)
    assert bad_recs[1]["metrics"]["bit_exact"]["value"] is False


# ── ASIC & Vivado fixes ──────────────────────────────────────────────────────────────────


def test_asic_drc_gates_ok_and_fmax_guards_nonpositive_period():
    assert asic_reports.fmax_mhz(1000.0, None) is None
    assert asic_reports.fmax_mhz(None, 100.0) is None
    assert asic_reports.fmax_mhz(1000.0, 1000.0) is None
    assert asic_reports.fmax_mhz(1000.0, 1200.0) is None
    assert asic_reports.fmax_mhz(1000.0, 200.0) == 1250.0

    ok, msg = asic_run.timing_verdict(50.0, 10.0, 3)
    assert not ok and "DRC VIOLATED after routing: 3 violation(s)" in msg

    a = {
        "area_logic_um2": 10.0, "area_macro_um2": 0.0, "macros": 0, "cells": 5,
        "seq_cells": 1, "core_area_um2": 40.0, "wns_ps": 100.0, "tns_ps": 0.0,
        "whs_ps": 5.0, "ths_ps": 0.0, "power_internal_w": 1e-5, "power_switching_w": 2e-5,
        "power_leak_w": 1e-8, "power_total_w": 3.001e-5, "paths_file": "p.json",
        "path_groups": {},
    }
    target = {
        "ok": True, "clk_mhz": 300.0, "period_ps": 3333.3, "analysis": a,
        "checks": {"drc_violations": 2, "antenna_nets": 0, "hold_buffers": 0},
        "flow": {"workdir": "w", "stage_seconds": {"synth": 1.0}},
        "utilization_target": 40.0, "io_delay_pct": 0.2, "hold_margin_ps": 10.0,
    }
    assert asic_run._met(target) is False
    d = asic_design.explicit([ASIC_FIX / "ram_user.sv"], "ram_user")
    recs = asic_run._route_records(
        d, {"target": target, "search": []}, asic_platform.CORNERS["tt"], 300.0, {},
        {"mode": "none", "fifos": [], "rams": []}, None, None,
    )
    assert all(not r["ok"] and "DRC VIOLATED" in r["note"] for r in recs)


def test_vivado_timing_verdict_fails_negative_hold_slack():
    stage = {"wns_ns": 0.35, "whs_ns": -0.042, "timed": True}
    assert vivado.timing_verdict(stage) == "failed"
    assert "hold violated: WHS -0.042 ns" in vivado.timing_note(stage)
    assert vivado.timing_verdict({"wns_ns": 0.35, "whs_ns": 0.0, "timed": True}) == "met"


def test_asic_failed_activity_records_failure_and_exits_nonzero(tmp_path, monkeypatch):
    plat = asic_platform.Platform(tmp_path / "flow", "openroad", "yosys", None, None)
    monkeypatch.setattr(asic_platform, "find", lambda: (plat, ""))
    monkeypatch.setattr(asic_run, "prepare_memories",
                        lambda *a, **k: {"mode": "none", "rams": [], "fifos": []})
    monkeypatch.setattr(asic_platform, "versions", lambda _p: {"openroad": "test"})
    monkeypatch.setattr(asic_run, "flop_array_area", lambda *a, **k: None)

    a = {
        "ok": True, "area_logic_um2": 10.0, "area_macro_um2": 0.0, "macros": 0, "cells": 5,
        "seq_cells": 1, "core_area_um2": 40.0, "wns_ps": 100.0, "tns_ps": 0.0,
        "whs_ps": 5.0, "ths_ps": 0.0, "power_internal_w": 1e-5, "power_switching_w": 2e-5,
        "power_leak_w": 1e-8, "power_total_w": 3.001e-5, "paths_file": "p.json",
        "path_groups": {},
    }
    pt = {
        "ok": True, "clk_mhz": 300.0, "period_ps": 3333.3, "analysis": a,
        "checks": {"drc_violations": 0, "antenna_nets": 0, "hold_buffers": 0},
        "flow": {"workdir": str(tmp_path / "wd"), "stage_seconds": {"synth": 1.0}},
        "utilization_target": 40.0, "io_delay_pct": 0.2, "hold_margin_ps": 10.0,
    }
    monkeypatch.setattr(asic_run, "_one_point", lambda *a_, **k_: dict(pt))
    monkeypatch.setattr(asic_run, "power_analyses",
                        lambda *a_, **k_: {"gate": {"ok": False, "error": "GLS compile failed"}})

    rec_file = tmp_path / "records.jsonl"
    code = cli.main([
        "asic", "--route", "--sources", str(ASIC_FIX / "ram_user.sv"), "--top", "ram_user",
        "--activity", "gate", "--activity-from", str(ASIC_FIX / "sparsify_unit.vcd"),
        "--activity-scope", "sparsify_unit", "--workdir", str(tmp_path / "wd"),
        "--records", str(rec_file),
    ])
    assert code == 1
    rows = results.load(rec_file)
    gate_recs = [r for r in rows if str(r.get("workload", "")).startswith("gate:")]
    assert len(gate_recs) == 1
    assert gate_recs[0]["ok"] is False and "GLS compile failed" in gate_recs[0]["note"]


def test_asic_baseline_workdir_isolated_and_dynamic_source_package(tmp_path):
    root = tmp_path / "s"
    (root / "hw" / "rtl" / "gen").mkdir(parents=True)
    (root / "model").mkdir()
    (root / "study.toml").write_text(
        '[study]\nname = "s"\ntop = "u"\n[baseline]\nparams = {DENSE = 1, K = "@N_IN"}\n'
    )
    (root / "model" / "config.py").write_text("PARAMS = {'DENSE': 0, 'K': 8, 'N_IN': 64}\n")
    (root / "hw" / "rtl" / "gen" / "params.svh").write_text(
        "`define DENSE 0\n`define K 8\n`define N_IN 64\n"
    )
    (root / "hw" / "rtl" / "u.sv").write_text("module u; endmodule\n")

    cand = asic_run.resolve(root, overrides={"K": 8}, role="candidate")
    b8 = asic_run.resolve(root, overrides={"K": 8}, role="baseline")
    b16 = asic_run.resolve(root, overrides={"K": 16}, role="baseline")
    wd_cand = asic_run._default_workdir(cand)
    wd_b8 = asic_run._default_workdir(b8)
    wd_b16 = asic_run._default_workdir(b16)
    assert len({wd_cand, wd_b8, wd_b16}) == 3
    assert "baseline" in wd_b8.parents[1].name and "baseline" in wd_b16.parents[1].name

    from agentsparse.results import records as rec_mod

    pkg = asic_run._package_version()
    in_git = rec_mod._git(Path(rec_mod.__file__).parent, "rev-parse", "HEAD") is not None
    assert ("+" in pkg) == in_git


def test_package_version_marks_a_dirty_framework_tree(monkeypatch):
    """A modified framework checkout is not stamped with HEAD's hash as if clean."""
    from agentsparse.results import records as rec_mod

    def fake_git(status: str | None):
        def _git(cwd, *args):
            if args[:1] == ("rev-parse",):
                return "abc1234\n"
            return status
        return _git

    for status, want in (("", "+abc1234"), (" M agentsparse/results/query.py\n",
                                            "+abc1234.dirty"), (None, "+abc1234.dirty")):
        monkeypatch.setattr(rec_mod, "_git", fake_git(status))
        rec_mod.package_version.cache_clear()
        try:
            assert rec_mod.package_version().endswith(want), status
        finally:
            rec_mod.package_version.cache_clear()
    monkeypatch.setattr(rec_mod, "_git", lambda cwd, *a: None)
    try:
        assert "+" not in rec_mod.package_version()
    finally:
        rec_mod.package_version.cache_clear()


# ── Cost record clk_mhz & clean CLI SlotError fixes ──────────────────────────────────────


def test_hls_and_deploy_cost_records_carry_clk_mhz(tmp_path, monkeypatch):
    # 1. HLS _hls_synth records params.clk_mhz
    hls_study = tmp_path / "hls_s"
    (hls_study / "model").mkdir(parents=True)
    (hls_study / "hw" / "hls" / "gen").mkdir(parents=True)
    (hls_study / "study.toml").write_text(
        '[study]\nname = "hs"\ntop = "top"\nflavor = "hls"\n[target]\nclk_mhz = 250\n'
    )
    (hls_study / "model" / "config.py").write_text("PARAMS = {'N': 16}\n")
    (hls_study / "hw" / "hls" / "gen" / "params.hpp").write_text(
        "#pragma once\nstatic constexpr int N = 16;\n"
    )
    run = regress.Run(hls_study, through="synth_fpga", echo=None)
    run.values = {"N": 16}
    run.rec = run._recorder()
    run.ctx["vitis"] = {
        "tools": {"vitis_hls": "2023.2"},
        "csynth": {
            "ok": True, "target_clock_ns": 4.0, "estimated_clock_ns": 2.9,
            "latency_min": 10, "latency_max": 10, "portable_rtl": True,
            "resources": {"LUT": 50, "FF": 40, "DSP": 1, "BRAM_18K": 0, "URAM": 0},
            "loops": [],
        },
    }
    monkeypatch.setattr(hls, "write_result", lambda *a, **k: None)
    step = regress.Step("synth_fpga")
    run._hls_synth(step)
    assert step.status == "pass"
    hls_recs = results.load(hls_study)
    assert len(hls_recs) == 1 and hls_recs[0]["params"]["clk_mhz"] == 250.0
    assert results.clock_of(hls_recs[0]) == 250.0

    # 2. memory_path.fpga.cost.record records params.clk_mhz
    from agentsparse.harness.memory_path.fpga import cost as mp_cost

    mp_dir = tmp_path / "mp_s"
    mp_dir.mkdir()
    (mp_dir / "study.toml").write_text('[study]\nname = "mps"\ntop = "u"\n')
    mp_info = {
        "name": "mp_krnl", "units": ["mp_passthrough", "mp_u"], "clk_mhz": 300,
        "params": {"BEAT_W": 256, "MAX_BURST": 16, "CLK_MHZ": 300},
    }
    zero = {"lut": 10, "lut_as_memory": 0, "ff": 20, "uram": 0, "dsp": 0, "bram_tiles": 0.0}
    mp_costs = {"units": {"mp_passthrough": zero, "mp_u": zero}, "wrapper": zero,
                "kernel": zero, "report": "r.rpt"}
    mp_recs = mp_cost.record(mp_dir, mp_info, mp_costs)
    assert all(r["params"]["clk_mhz"] == 300.0 and results.clock_of(r) == 300.0 for r in mp_recs)

    # 3. stream.fpga.cost.record records params.clk_mhz
    from agentsparse.harness.stream.fpga import cost as st_cost

    st_dir = tmp_path / "st_s"
    st_dir.mkdir()
    (st_dir / "study.toml").write_text('[study]\nname = "sts"\ntop = "u"\n')
    st_info = {
        "name": "st_krnl", "units": ["mp_passthrough", "st_slot_st_passthrough", "st_slot_st_u"],
        "clk_mhz": 285.0, "stream_params": {"IN_W": 256, "OUT_W": 256},
        "params": {"BEAT_W": 256, "CLK_MHZ": 300},
    }
    st_slots = {"st_passthrough": {"unit": zero, "slot": zero},
                "st_u": {"unit": zero, "slot": zero}}
    st_recs = st_cost.record(st_dir, st_info, mp_costs, st_slots)
    assert all(r["params"]["clk_mhz"] == 285.0 and results.clock_of(r) == 285.0 for r in st_recs)


def test_flow_cli_catches_slot_forbidden_cleanly(tmp_path, monkeypatch, capsys):
    dst = tmp_path / "slot_s"
    shutil.copytree(DOSSIER_FIX, dst)
    monkeypatch.setenv("ASP_SLOT_POLICY", "forbid")
    monkeypatch.setattr(rtl, "yosys_estimate", lambda *a: {"ok": False, "skipped": True})
    monkeypatch.setattr(rtl, "vivado_tools", lambda: True)

    def _hit_slot(*_a, **_kw):
        with slots.vendor_slot("vivado"):
            return {"ok": True}

    monkeypatch.setattr(rtl, "vivado_run", _hit_slot)
    code = cli.main(["-C", str(dst), "synth", "--no-record"])
    captured = capsys.readouterr()
    lines = [ln for ln in captured.out.splitlines() if ln.strip()]
    assert code == 2
    assert "Traceback" not in captured.out and "Traceback" not in captured.err
    err_lines = [ln for ln in lines if ln.startswith("asp:")]
    assert len(err_lines) == 1
    assert err_lines[0].startswith("asp: 'vivado' asked for a host 'vendor' slot")


def test_stream_synth_record_keeps_power_in_a_companion_record(tmp_path):
    """clean-v1 stopped recording the stream kernel's synth power when cost_metrics
    stopped adding it; it is back, as its own record naming the activity source."""
    from agentsparse.harness.stream.fpga import build as st_build

    dst = tmp_path / "st"
    dst.mkdir()
    (dst / "study.toml").write_text('[study]\nname = "st"\ntop = "u"\n')
    prep = {"overrides": {}, "mp_overrides": {}, "params": {"IN_W": 256, "OUT_W": 256},
            "mp_params": {"BEAT_W": 256}, "stream_units": ["st_passthrough"],
            "name": "st_krnl", "units": ["st_passthrough"]}
    stage = {"utilization": {"lut": 100, "ff": 50, "dsp": 0, "bram_tiles": 0, "uram": 0,
                             "lut_as_memory": 0}, "wns_ns": 0.5,
             "dynamic_power_w": 0.25}
    res = {"synth": stage, "vivado_version": "2023.2", "part": "xcu280", "clk_mhz": 300,
           "workdir": str(tmp_path)}
    rec = st_build.record(dst, prep, res)
    assert "power_dyn_w" not in rec["metrics"] and rec["workload"] == ""
    rows = results.load(dst)
    power = [r for r in rows if "power_dyn_w" in r["metrics"]]
    assert len(rows) == 2 and len(power) == 1
    assert power[0]["workload"] == "default-activity"
    assert power[0]["params"] == rec["params"] and power[0]["tier"] == "synth_fpga"


def test_mem_ctrl_fpga_metrics_guard_the_fmax_division():
    from agentsparse.harness.mem_ctrl import cost as mc_cost

    util = {"lut": 1, "ff": 1, "dsp": 0, "bram_tiles": 0}
    ok = mc_cost._fpga_metrics({"clk_mhz": 300.0, "synth": {"utilization": util,
                                                           "wns_ns": 0.5}})
    assert ok["fmax_mhz"][0] == pytest.approx(1000.0 / (1000.0 / 300.0 - 0.5), abs=0.1)
    bad = mc_cost._fpga_metrics({"clk_mhz": 300.0, "synth": {"utilization": util,
                                                            "wns_ns": 1000.0 / 300.0}})
    assert "fmax_mhz" not in bad
