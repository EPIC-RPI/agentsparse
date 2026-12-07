"""Simulation tests of the mem-ctrl harness (cocotb + Verilator): every module testbench,
the controller under random traffic with the DRAM timing checker for every timing set and
both schedulers (validation (i) of the brief), the slot units, and memory-path units in
front of the controller. Skipped cleanly when the simulator is absent."""

from pathlib import Path

import pytest

from agentsparse.harness.lib import cocotb_run
from agentsparse.harness.mem_ctrl.model import timing
from agentsparse.harness.mem_ctrl.sim.run import random_traffic, simulate
from agentsparse.harness.mem_ctrl.tb import MODULES, run_module_tb

AVAILABLE, WHY = cocotb_run.available()
pytestmark = [pytest.mark.hardware,
              pytest.mark.skipif(not AVAILABLE, reason=f"simulator absent: {WHY}")]


def _ok(r):
    assert r["ok"], r.get("error") or (r.get("verdict") or r).get("log_tail") or r


@pytest.mark.parametrize("module", MODULES)
def test_module_testbench(module, tmp_path):
    _ok(run_module_tb(module, tmp_path))


@pytest.mark.parametrize(("module", "overrides"), [
    ("mc_sched", {"SCHED": "fcfs"}), ("mc_sched", {"TIMING": "ddr5_4800_r21"}),
    ("mc_addr_map", {"ADDR_MAP": "rbc"}), ("mc_addr_map", {"TIMING": "ddr5_4800_r21"}),
    ("mc_cmd", {"TIMING": "ddr5_4800_r21"}), ("mc_chan", {"TIMING": "ddr5_4800_r21"}),
    ("mc_queue", {"QUEUE_DEPTH": 8, "RETURN_DEPTH": 32}), ("mc_return", {"QUEUE_DEPTH": 8}),
    ("mc_return", {"QUEUE_DEPTH": 16, "RETURN_DEPTH": 64}), ("mc_sched", {"QUEUE_DEPTH": 128}),
    ("mc_policy", {"QUEUE_DEPTH": 128}), ("mc_port", {"PORT_LIMIT": 5, "PORT_DELAY": 40}),
    ("mc_port", {"PORT_LIMIT": 17})])
def test_module_testbench_other_configurations(module, overrides, tmp_path):
    _ok(run_module_tb(module, tmp_path, overrides))


@pytest.mark.parametrize("sched", ["frfcfs", "fcfs"])
@pytest.mark.parametrize("ts", timing.names())
def test_random_traffic_timing_clean(ts, sched, tmp_path):
    """Validation (i): no timing violation, every beat right, counters agree with the
    device, refresh keeps up, no pick found illegal at issue, the oldest request's wait
    within the starvation bound; at least one refresh for every set."""
    refi = timing.load(ts).ck["REFI"]
    beats = max(1500, refi // (4 if timing.load(ts).ck["BL"] > 2 else 2))
    out = random_traffic({"TIMING": ts, "SCHED": sched}, seed=3, beats=beats,
                         build_dir=tmp_path)
    _ok(out)
    assert out["result"]["refreshes"] >= 1


def test_reset_mid_traffic_leaves_nothing_behind(tmp_path):
    """The controller reset in the middle of traffic (requests queued, reads in flight),
    the device re-initialised with it, then fresh traffic checked as random traffic is
    (nightly: the memory-path kernel's mid-job reset is the merge tier's reset check)."""
    out = random_traffic({"TIMING": "hbm2_u280", "SCHED": "frfcfs"}, seed=3, beats=400,
                         build_dir=tmp_path, reset_mid_traffic=True)
    _ok(out)
    rst = out["reset"]  # written only when the reset bench ran to its end
    assert rst and rst["accepted_before_reset"] > 0 and rst["transactions_after"] > 0


@pytest.mark.parametrize("overrides", [
    {"RD_SLOT": "mc_rd_mask"}, {"REQ_SLOT": "mc_req_dedup"}, {"QUEUE_DEPTH": 4},
    {"QUEUE_DEPTH": 64, "ADDR_MAP": "rbc"}, {"TAG_W": 4, "MAX_BURST": 64},
    {"REFRESH": 0}, {"QUEUE_DEPTH": 128, "RETURN_DEPTH": 256},
    {"QUEUE_DEPTH": 16, "RETURN_DEPTH": 64, "TIMING": "ddr5_4800_r21"}])
def test_random_traffic_configurations(overrides, tmp_path):
    out = random_traffic(overrides, seed=5, beats=1500, slot_cfg=5, build_dir=tmp_path)
    _ok(out)
    if overrides.get("REQ_SLOT"):  # merged neighbours are fetched once
        assert out["result"]["fetched"] <= out["result"]["transactions"]


@pytest.mark.parametrize(("unit", "point", "extra"), [
    ("mp_passthrough", {"beats": 1024}, {"RD_SLOT": "mc_rd_mask"}),
    ("mp_index_gather", {"pattern": "scattered", "n": 128, "block_beats": 4, "seed": 2}, {}),
    ("mp_zip2", {"streams": 4, "beats": 512}, {"SCHED": "fcfs"}),
    ("mp_index_gather", {"pattern": "scattered", "n": 128, "block_beats": 1, "seed": 3},
     {"PORT_LIMIT": 17, "PORT_DELAY": 149, "QUEUE_DEPTH": 64, "RETURN_DEPTH": 256}),
])
def test_memory_path_units_in_front(unit, point, extra, tmp_path):
    out = simulate([{"unit": unit, "point": point, "slot_cfg": 4},
                    {"unit": unit, "point": point, "slot_cfg": 0, "port": "u280"}],
                   overrides={"UNIT": unit, **extra}, build_dir=tmp_path)
    _ok(out)
    assert all(r["bit_exact"] for r in out["results"])
    assert out["results"][1]["port_efficiency_card"] <= 1.0 + 1e-9


def test_controller_rtl_lints_clean():
    """Hardware-style rules, Verilator -Wall and verible on every mem-ctrl module, no
    waivers (the memory-path units the simulation top instantiates resolve through -y)."""
    from agentsparse import lint
    from agentsparse.harness.mem_ctrl.sim.run import RTL_DIR
    from agentsparse.harness.memory_path.kernel import RTL_DIR as MP_RTL

    report = lint.lint_files([RTL_DIR], include_dirs=[MP_RTL])
    # The package's RTL is not bound to the house style yet (a later round
    # binds it); its findings are pinned, so a new one fails. Since hardware-style
    # 1.4 the queue's entry payload, registered whole after always_comb writes it at
    # the tail, is exempt from S9 (e): every entry is read at once (e_bank = bank_q, ...).
    got = {(Path(v.file).name, v.line, v.rule) for v in report.violations}
    assert got == set(), [v.format() for v in report.violations]
    assert sum("mc_queue.sv" in n and "exempt from the whole-array copy" in n
               for n in report.notes) == 4
    assert report.modules == 30
