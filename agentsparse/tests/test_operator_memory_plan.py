"""Per-master memory binding (``harness/operator/memory_plan.py``, ``asp deploy build
--bind``), the opt-out of ``op_dense_small``, up to 32 engines, the plain reader
``op_rd_probe``, and two reporting fixes: a baseline's ``useful_bytes`` and the card
memory topology cache (never in the build directory)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from agentsparse.harness.operator import cli as op_cli
from agentsparse.harness.operator import engine_sim, engines, fastsim, memory_plan, units
from agentsparse.harness.operator.build_options import add_build_options, build_options
from agentsparse.harness.operator.fpga import build
from agentsparse.harness.operator.host import memory
from agentsparse.harness.operator.model import config
from agentsparse.harness.operator.model import rd_probe as rp
from agentsparse.runtime import hostmem
from agentsparse.runtime.session import _placement

P = config.params()
FAST, WHY = fastsim.available()
DDR = memory_plan.DDR_CHANNEL


def _args(*argv: str) -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    add_build_options(ap)
    return ap.parse_args(list(argv))


def test_names_channels_and_capacity():
    assert memory_plan.parse("HBM[3]") == [3] and memory_plan.parse("HBM[0:7]") == list(range(8))
    assert memory_plan.parse("DDR[1]") == [DDR + 1] and memory_plan.name_of(DDR) == "DDR[0]"
    assert memory_plan.topology_tag(DDR + 1) == "bank1"  # the U280 platform's names
    for bad in ("HBM[32]", "DDR[2]", "HBM[5:2]", "PLRAM[0]", "hbm[1]"):
        with pytest.raises(ValueError):
            memory_plan.parse(bad)
    plan = memory_plan.plan(None, {"res": "DDR[0]"}, P)
    assert plan.binding("in") == "HBM[0:7]" and plan.kinds()["res"] == "ddr"
    assert plan.fits({"res": 15 << 30}) == [] and plan.fits({"res": 17 << 30})
    assert memory_plan.plan(None, {"out": "HBM[0:1]", "in": "HBM[0:1]"}, P).fits(
        {"in": 300 << 20, "out": 300 << 20})  # two ports on one range add up: 600 > 512 MiB


def test_bind_options_fold_into_engines_and_link_options():
    eng, lo = build_options(_args("--engines", "op_rd_probe=4", "--bind", "e2=DDR[0]",
                                  "--bind", "res=HBM[4:7]"))
    assert eng == {"op_rd_probe": {"n": 4, "pcs": [8, 9, DDR, 11]}}
    assert lo["memory"] == {"res": "HBM[4:7]"}
    for bad in (("--bind", "e0=HBM[8:9]", "--engines", "op_rd_probe=2"),
                ("--bind", "e5=DDR[0]", "--engines", "op_rd_probe=2"),
                ("--bind", "e0=DDR[0]"), ("--bind", "res")):
        with pytest.raises(SystemExit):
            build_options(_args(*bad))


def test_default_files_unchanged_and_bound_link_cfg(tmp_path):
    a = build.prepare(tmp_path / "a", units=list(op_cli.kernel.BUILTIN_UNITS))
    b = build.prepare(tmp_path / "b", units=list(op_cli.kernel.BUILTIN_UNITS),
                      link_options={"memory": None})
    assert (tmp_path / "a" / "link.cfg").read_text() == (tmp_path / "b" / "link.cfg").read_text()
    assert "memory" not in a and "memory" not in b
    prep = build.prepare(tmp_path / "c", units=["op_passthrough", "op_rd_probe"],
                         extra_sources=units.get("op_rd_probe").sources,
                         engines={"op_rd_probe": {"n": 2, "pcs": [2, DDR + 1]}},
                         link_options={"memory": {"in": "HBM[0:1]", "res": "HBM[0:1]",
                                                  "out": "HBM[0:1]"}})
    cfg = (tmp_path / "c" / "link.cfg").read_text()
    assert "sp=op_krnl_1.res_mem:HBM[0:1]" in cfg and "sp=op_krnl_1.e0_mem:HBM[2]" in cfg
    assert "sp=op_krnl_1.e1_mem:DDR[1]" in cfg
    assert prep["memory"]["out"] == "HBM[0:1]" and prep["engines"]["pcs"] == [2, DDR + 1]
    with pytest.raises(ValueError, match="belong to the shell"):  # HBM[2] inside the range
        build.prepare(tmp_path / "d", units=["op_passthrough", "op_rd_probe"],
                      extra_sources=units.get("op_rd_probe").sources,
                      engines={"op_rd_probe": {"n": 2, "pcs": [2, 3]}})


def test_thirty_two_engines_move_the_kernel_arguments(tmp_path):
    pcs = list(range(2, 32)) + [DDR, DDR + 1]
    prep = build.prepare(tmp_path, units=["op_passthrough", "op_rd_probe"],
                         extra_sources=units.get("op_rd_probe").sources,
                         engines={"op_rd_probe": {"n": 32, "pcs": pcs}},
                         link_options={"memory": {p: "HBM[0:1]" for p in ("in", "res", "out")}})
    offs = [a["offset"] for a in prep["args"]]
    assert min(offs) == build.ARGS_WIDE and max(offs) < 0x1000  # above engine 31's bank
    assert engines.ENG_BASE + engines.ENG_STRIDE * 32 <= build.ARGS_WIDE
    bank = engines.RegisterBank(32, 1)
    bank.write(engines.table_offset(31, 1), 7)
    assert bank.read(engines.table_offset(31, 1)) == 7
    # sixteen engines or fewer: the arguments where every earlier kernel had them
    s16 = engines.spec_for(["op_passthrough", "op_rd_probe"], {"op_rd_probe": 16})
    assert [o for _, _, o in build.kernel_args(s16)][:4] == [0x800, 0x808, 0x810, 0x818]


def test_dense_small_opt_out(tmp_path):
    root = None
    a = op_cli.prepare_kernel(SimpleNamespace(), root, tmp_path / "a")
    b = op_cli.prepare_kernel(SimpleNamespace(no_dense_small=True), root, tmp_path / "b")
    assert a["units"] == ["op_passthrough", "op_dense_small"]
    assert b["units"] == ["op_passthrough"]
    assert _args("--no-dense-small").no_dense_small


def test_session_placement_follows_the_binding():
    p = dict(P)
    assert _placement(p, None) is p
    q = _placement(p, memory_plan.port_channels({"memory": {"res": "DDR[0]",
                                                            "out": "HBM[0:1]",
                                                            "in": "HBM[0:1]"}}, P))
    assert q["RES_CHANNELS"] == (DDR,) and q["IN_CHANNEL"] == 0 and q["OUT_CHANNEL"] == 0
    assert q["EMPTY_CHANNELS"] == (1,)
    arena = hostmem.HostArena()
    buf = arena.alloc(1 << 20, DDR + 1)
    assert buf.address == memory_plan.sim_base(DDR + 1)
    assert memory_plan.sim_channel(buf.address) == DDR + 1
    assert arena.channel_capacity(DDR) == 16 << 30
    arena.free(buf)


def test_rd_probe_golden():
    img = np.arange(1 << 14, dtype=np.uint32).view(np.uint8)
    x = np.stack([rp.sequential(1 << 12), rp.scattered(1 << 14, 8, page=512),
                  rp.descriptor(0, 0, 32)])
    y = rp.rd_probe(x, img)
    w = img[:1 << 12].view("<u8").reshape(-1, 4)
    assert np.array_equal(y[0].view("<u8"), np.bitwise_xor.reduce(w, axis=0))
    assert not y[2].any()
    pages = sorted({int(s) for s in rp.addresses(x[1])[0]})
    assert len(pages) == 8 and all(p % 512 == 0 for p in pages)
    with pytest.raises(ValueError, match="crosses 4 KiB"):
        rp.rd_probe(rp.descriptor(4064, 1, 0, beats=2)[None], img)


@pytest.mark.sim
@pytest.mark.skipif(not FAST, reason=f"verilator absent: {WHY}")
def test_probe_engines_on_hbm_and_ddr_bit_exact(tmp_path):
    rng = np.random.default_rng(4)
    imgs = [[rng.integers(0, 256, 1 << 15, dtype=np.uint8)] for _ in range(4)]
    x = np.stack([rp.sequential(1 << 13), rp.scattered(1 << 15, 32),
                  rp.sequential(1 << 12, beats=4), rp.scattered(1 << 15, 16, page=256)] * 2)
    r = engine_sim.run("op_rd_probe", 4, x, imgs, pcs=[2, 3, DDR, DDR + 1],
                       memory={p: "HBM[0:1]" for p in ("in", "res", "out")},
                       build_dir=tmp_path)
    assert r["bit_exact"], r
    occ = [e["res_occ_max"] for e in r["engines"]]
    assert max(occ[:2]) <= 17 and occ[2] == 19  # 19 bursts in flight on DDR, 17 on HBM (card)


def test_baseline_useful_bytes_are_its_own():
    """A capture's useful_bytes are the candidate's sparse payload; the dense baseline
    reads every resident byte (a foreign kernel's bring-up records reported the capture's
    57,216 B for both)."""
    u = units.get("op_dense_small")
    x = np.zeros((2, 64), np.int8)
    w = np.zeros((32, 64), np.int8)
    call = units.OperatorCall([x, w], useful_bytes=100)
    assert op_cli.run_useful_bytes(call, "candidate", u, [x, w]) == 100
    assert op_cli.run_useful_bytes(call, "baseline", u, [x, w]) == w.nbytes


def test_topology_cache_is_not_written_beside_the_bitstream(tmp_path, monkeypatch):
    xclbin = tmp_path / "build" / "op_krnl.xclbin"
    xclbin.parent.mkdir()
    xclbin.write_bytes(b"x")
    doc = {"mem_topology": {"m_mem_data": [{"m_tag": "HBM[0]", "m_base_address": "0x0",
                                             "m_sizeKB": "0x40000", "m_used": "1"}]}}

    def fake_tool(name, args, **kw):
        out = Path(str(args[-1]).split(":")[-1])
        out.write_text(json.dumps(doc))
        return SimpleNamespace(ok=True, stderr="", why=lambda: "")

    monkeypatch.setattr(memory, "_xclbinutil", lambda: "xclbinutil")
    monkeypatch.setattr(memory.launch, "tool", fake_tool)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    b = memory.banks(xclbin)
    assert b["HBM[0]"]["size"] == 256 << 20
    assert sorted(p.name for p in xclbin.parent.iterdir()) == ["op_krnl.xclbin"]
    assert memory.cache_path(xclbin).is_file()
    assert memory.banks(xclbin) == b  # from the cache


def test_build_json_identity_and_achieved_clock(tmp_path, monkeypatch):
    prep = build.prepare(tmp_path, units=list(op_cli.kernel.BUILTIN_UNITS))
    assert prep["build_id"].startswith("op_krnl-") and prep["requested_mhz"] == prep["clk_mhz"]
    assert set(prep["agentsparse"]) == {"commit", "dirty"}
    monkeypatch.setattr(build.mp_build, "status",
                        lambda d: {"state": "done", "achieved_mhz": 143.0})
    before = (tmp_path / "build.json").read_bytes()
    assert build.status(tmp_path)["achieved_mhz"] == 143.0
    assert (tmp_path / "build.json").read_bytes() == before  # a query writes nothing


def test_build_json_says_the_framework_commit_is_unknown_outside_git(tmp_path, monkeypatch):
    """A downloaded archive of the framework: the key went missing (a KeyError for a
    reader); it is there, null."""
    monkeypatch.setattr(build, "_git", lambda root, **kw: None)
    prep = build.prepare(tmp_path, units=list(op_cli.kernel.BUILTIN_UNITS))
    assert prep["agentsparse"] == {"commit": None, "dirty": None}


def test_card_refuses_a_bitstream_of_another_shell(tmp_path, monkeypatch):
    from agentsparse.hwtools import xclbin as xb
    from agentsparse.runtime import card

    x = tmp_path / "k.xclbin"
    x.write_bytes(b"x")
    monkeypatch.setattr(xb, "info", lambda p, digest=True: {"interface_uuids": ["aa"],
                                                            "platform_vbnv": "p"})
    monkeypatch.setattr(xb, "card_state", lambda: {"devices": [
        {"bdf": "0000:01:00.1", "shell": "p", "interface_uuids": ["bb"], "ready": True}]})
    card._COMPAT.clear()
    with pytest.raises(card.RuntimeCallError, match="does not fit card"):
        card.check_compatible(x, 0)
    monkeypatch.setattr(xb, "card_state", lambda: {"devices": [
        {"bdf": "0000:01:00.1", "shell": "p", "interface_uuids": ["aa"], "ready": True}]})
    assert card.check_compatible(x, 0)["loadable"] is True
    card._COMPAT.clear()
    monkeypatch.setattr(xb, "card_state", lambda: {"devices": [], "error": "no xbutil"})
    assert card.check_compatible(x, 0)["loadable"] is False  # unknown: the load goes ahead


def test_session_refuses_a_tensor_its_master_cannot_reach():
    """A kernel with res bound to DDR[0]: a card tensor on HBM given to a plain unit's
    resident operand, or an out= tensor the out master cannot reach, is refused."""
    from agentsparse import runtime
    from agentsparse.runtime.session import RuntimeCallError

    s = runtime.open("golden", "op_dense_small", params={"N_IN": 64})
    s.backend.port_channels = memory_plan.port_channels({"memory": {"res": "DDR[0]"}}, P)
    try:
        x = np.zeros((2, 64), np.int8)
        w = np.zeros((32, 64), np.int8)
        bad = s.to(w, layout="w", channel=4)
        with pytest.raises(RuntimeCallError, match="reaches DDR\\[0\\] only"):
            s.call(x, bad)
        good = s.to(w, layout="w", channel=DDR)
        assert s.call(x, good).shape == (2, 32)
        with pytest.raises(RuntimeCallError, match="'out' master"):
            s.call(x, good, out=s.empty((2, 32), np.int32, channel=DDR + 1))
    finally:
        s.close()


@pytest.mark.sim
@pytest.mark.skipif(not FAST, reason=f"verilator absent: {WHY}")
def test_fastsim_faults_a_read_the_master_cannot_reach(tmp_path):
    rng = np.random.default_rng(4)
    img = [[rng.integers(0, 256, 1 << 13, dtype=np.uint8)]] * 2
    x = np.stack([rp.sequential(1 << 12)] * 2)
    mem = {p: "HBM[0:1]" for p in ("in", "res", "out")}
    ok = engine_sim.run("op_rd_probe", 2, x, img, pcs=[2, 3], memory=mem, build_dir=tmp_path)
    assert ok["bit_exact"], ok
    # the stream (the in master) placed on HBM[3], an engine's channel: in reaches HBM[0:1]
    bad = engine_sim.run("op_rd_probe", 2, x, img, pcs=[2, 4],
                         memory={**mem, "in": "HBM[0:1]"}, build_dir=tmp_path,
                         in_channel=3)
    assert not bad["ok"] and "outside the memory" in (bad.get("error") or ""), bad


@pytest.mark.sim
@pytest.mark.skipif(not FAST, reason=f"verilator absent: {WHY}")
def test_thirty_two_engines_in_rtl(tmp_path):
    """The register decode above 16 engines (banks 0x800..0xBFF) in the RTL: each engine
    its own image and frames, every frame bit-exact, every engine's counters read back."""
    pcs = list(range(4, 32)) + [DDR, DDR, DDR + 1, DDR + 1]
    rng = np.random.default_rng(6)
    imgs = [[rng.integers(0, 256, 1 << 13, dtype=np.uint8)] for _ in range(32)]
    x = np.stack([rp.sequential(1 << 11, beats=1 + f % 16 if (1 << 11) % (32 * (1 + f % 16)) == 0
                                else 16) for f in range(64)])
    r = engine_sim.run("op_rd_probe", 32, x, imgs, pcs=pcs,
                       memory={p: "HBM[0:3]" for p in ("in", "res", "out")}, build_dir=tmp_path)
    assert r["bit_exact"], r
    beats = [e["res_beats_delivered"] for e in r["engines"]]
    assert all(b == 2 * (1 << 11) // 32 for b in beats), beats
    assert [e["res_requests"] for e in r["engines"]][16:] == \
        [sum(2048 // (32 * rp.addresses(x[k + 32 * j])[1]) for j in range(2))
         for k in range(16, 32)]


def test_at_most_fifteen_masters_on_a_ddr_bank(tmp_path):
    u = ["op_passthrough", "op_rd_probe"]
    s16 = engines.spec_for(u, {"op_rd_probe": {"n": 16, "pcs": [DDR] * 16}})
    with pytest.raises(ValueError, match="at most 15 per DDR bank"):
        memory_plan.plan(s16, None, P)
    s15 = engines.spec_for(u, {"op_rd_probe": {"n": 16, "pcs": [DDR] * 15 + [8]}})
    assert memory_plan.plan(s15, None, P).fits({"e0": 1 << 30}) == []
    prep = build.prepare(tmp_path, units=u, extra_sources=units.get("op_rd_probe").sources,
                         engines={"op_rd_probe": {"n": 2, "pcs": [8, DDR]}})
    assert prep["memory_capacity"]["e1"] == 16 << 30 and prep["memory_capacity"]["e0"] == 256 << 20


def test_engine_counts_saturate():
    """Requests (32 bits) and write acknowledgements (16 bits) saturate instead of
    wrapping."""
    c = engines.count([{}] + [{"run": 1, "b_fire": 1, "req_fire": 1}] * 70_000)
    assert c["wr_acks"] == 0xFFFF and c["res_requests"] == 70_000


def test_plan_checks_what_the_engine_spec_cannot_see(tmp_path):
    """EngineSpec checks engines against the shell's default range; a --bind of a shell
    master onto an engine's channel is only seen by the plan."""
    s = engines.spec_for(["op_passthrough", "op_rd_probe"], {"op_rd_probe": {"n": 2,
                                                                              "pcs": [8, 9]}})
    with pytest.raises(ValueError, match="inside the 'res' master's range"):
        memory_plan.plan(s, {"res": "HBM[8:9]"}, P)


def test_build_provenance_reads_a_dirty_checkout(tmp_path):
    from agentsparse.hwtools import launch

    repo = tmp_path / "r"
    repo.mkdir()
    for args in (["init", "-q"], ["config", "user.email", "t@t"], ["config", "user.name", "t"]):
        launch.git(["-C", str(repo), *args])
    (repo / "f").write_text("a")
    launch.git(["-C", str(repo), "add", "f"])
    launch.git(["-C", str(repo), "commit", "-qm", "x"])
    clean = build._git(repo)
    (repo / "f").write_text("b")
    dirty = build._git(repo)
    assert clean["dirty"] is False and dirty["dirty"] is True
    assert clean["commit"] == dirty["commit"] and len(clean["commit"]) == 40


def test_unit_bench_offers_no_beat_while_the_unit_is_in_reset():
    """OperatorUnitEnv withdraws its stream offer while rst_n is low (an offer standing
    across a reset is dropped untaken, which the port-level stream checkers flag)."""
    pytest.importorskip("cocotb")  # tb.common imports it (no simulator is started here)
    from agentsparse.harness.operator.tb import common

    class Sig:
        def __init__(self, v=0):
            self.value = v

    dut = SimpleNamespace(rst_n=Sig(1), in_valid=Sig(), in_data=Sig(), in_last=Sig(),
                          in_ready=Sig(0))
    env = common.OperatorUnitEnv(dut, 0, source=common.StreamSource([5, 6], [False, True]))
    env._drive()
    assert dut.in_valid.value == 1 and dut.in_data.value == 5
    dut.rst_n.value = 0
    env._drive()
    assert dut.in_valid.value == 0 and not env.source.offered
    dut.rst_n.value = 1
    env._drive()
    assert dut.in_valid.value == 1


def test_build_json_framework_dirty_counts_only_the_frameworks_own_files(tmp_path,
                                                                        monkeypatch):
    """In the public layout the framework is agentsparse/ beside the template and the
    injector in one repository: an edit of the template marked the framework dirty."""
    import subprocess

    repo = tmp_path / "repo"
    for rel in ("agentsparse/x.py", "agentsparse-hw-template/t.md"):
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text("a\n")

    def git(*args: str) -> None:
        subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t",
                        *args], check=True, capture_output=True)

    git("init", "-q")
    git("add", "-A")
    git("commit", "-qm", "both")
    monkeypatch.setattr(build, "FRAMEWORK_DIR", repo / "agentsparse")
    (repo / "agentsparse-hw-template" / "t.md").write_text("b\n")
    prep = build.prepare(tmp_path / "b", units=list(op_cli.kernel.BUILTIN_UNITS))
    assert prep["agentsparse"]["dirty"] is False and prep["agentsparse"]["commit"]
    (repo / "agentsparse" / "x.py").write_text("b\n")
    prep = build.prepare(tmp_path / "c", units=list(op_cli.kernel.BUILTIN_UNITS))
    assert prep["agentsparse"]["dirty"] is True
