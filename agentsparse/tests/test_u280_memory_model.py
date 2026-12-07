"""One model of the U280's memories: what every consumer computes, pinned.

The card's memories (HBM pseudo-channels, DDR banks, the DRAM bank map inside a
pseudo-channel) are read from one data file, ``memplan/data/u280.toml``, by the operator
kernel's memory plan, the engine array's checks, the host stand-in's address layout, the
simulation presets, the pricing profiles, the slice jobs and ``asp memplan``.

Two kinds of test here:

- the card file against an independent source: the memory topology of one of our own
  bitstreams (``tests/data/xclbin/opspa4.*``, captured from ``xclbinutil``), so a wrong
  number in the data file fails;
- a characterisation of every consumer on fixed inputs, with the values the code computed
  before the consumers were made to read the data file:
  moving the numbers to one file was meant to change nothing, and these show that.
  Where two models answer differently today the test pins both answers and says so; it
  does not pick one.
"""

from __future__ import annotations

import hashlib
import json
import tempfile
import textwrap
from pathlib import Path

import pytest

from agentsparse.estimators.hbm_pricing import PROFILES
from agentsparse.foreign import job as jobmod
from agentsparse.harness.memory_path.sim import memory as mp_memory
from agentsparse.harness.memory_path.slices import jobs as slice_jobs
from agentsparse.harness.operator import engine_sim, engines, memory_plan
from agentsparse.harness.operator.fpga import build as op_build
from agentsparse.harness.operator.model import config
from agentsparse.hwtools import xclbin as xb
from agentsparse.hwtools.sim import AxiReadMemory
from agentsparse.memplan import card as card_mod
from agentsparse.memplan import public, run
from agentsparse.memplan.link import OPERATOR_SHELL_PCS, connectivity, engine_options
from agentsparse.runtime import hostmem

ROOT = Path(__file__).resolve().parents[1]
XCLBIN = Path(__file__).parent / "data" / "xclbin"
EX8 = ROOT / "docs/examples/memplan_llama31_8b.toml"
EX1 = ROOT / "docs/examples/memplan_llama32_1b.toml"
P = config.params()
MiB, GiB = 1 << 20, 1 << 30


def _err(f, *a, **kw) -> str:
    with pytest.raises(ValueError) as e:
        f(*a, **kw)
    return str(e.value)


# ── the data file against a bitstream's memory topology (independent) ────────────────────


def _opspa4() -> dict:
    return xb.parse_info((XCLBIN / "opspa4.info.txt").read_text(),
                         json.loads((XCLBIN / "opspa4.sys.json").read_text()),
                         (XCLBIN / "opspa4.emb.xml").read_text())


def test_the_card_file_agrees_with_a_bitstreams_memory_topology():
    """``xclbinutil``'s MEM_TOPOLOGY of our operator bitstream (300 MHz, U280 platform
    202211_1): every HBM pseudo-channel it uses is 256 MiB at c x 256 MiB, and the DDR
    banks are memories 32 and 33 named bank0 and bank1. The card file and the operator
    memory plan must say the same."""
    v = _opspa4()
    assert v["platform_vbnv"] == card_mod.load("u280").platform
    hbm = card_mod.load("u280").memory("HBM")
    mems = {m["tag"]: m for m in v["memories"]}
    seen = 0
    for tag, m in mems.items():
        if tag.startswith("HBM["):
            c = int(tag[4:-1])
            assert m["index"] == c and m["size"] == hbm.capacity == memory_plan.capacity(c)
            assert m["base"] == c * hbm.capacity == memory_plan.sim_base(c)
            assert memory_plan.topology_tag(c) == tag
            seen += 1
    assert seen == 8  # HBM[0..7], the shell's range in that bitstream
    for i in range(2):
        tag = f"bank{i}"
        assert mems[tag]["index"] == memory_plan.DDR_CHANNEL + i
        assert memory_plan.topology_tag(memory_plan.DDR_CHANNEL + i) == tag
        assert memory_plan.name_of(mems[tag]["index"]) == f"DDR[{i}]"


# ── the operator kernel's memory plan (harness/operator/memory_plan.py) ──────────────────


def test_memory_plan_constants_and_names():
    got = (memory_plan.HBM_CHANNELS, memory_plan.HBM_PC_BYTES, memory_plan.DDR_CHANNEL,
           memory_plan.DDR_BANKS, memory_plan.DDR_BYTES, memory_plan.DDR_MAX_MASTERS,
           memory_plan.DDR_SIM_BASE)
    assert got == (32, 256 * MiB, 32, 2, 16 * GiB, 15, 64 * GiB)
    assert memory_plan.DDR_TOPOLOGY_TAG == {0: "bank0", 1: "bank1"}
    assert memory_plan.parse("HBM[0]") == [0] and memory_plan.parse("HBM[31]") == [31]
    assert memory_plan.parse("HBM[0:7]") == list(range(8))
    assert memory_plan.parse("HBM[8:31]") == list(range(8, 32))
    assert memory_plan.parse("DDR[0]") == [32] and memory_plan.parse("DDR[1]") == [33]
    assert _err(memory_plan.parse, "HBM[32]") == \
        "memory 'HBM[32]': HBM pseudo-channels are 0..31, a <= b"
    assert _err(memory_plan.parse, "HBM[7:3]") == \
        "memory 'HBM[7:3]': HBM pseudo-channels are 0..31, a <= b"
    assert _err(memory_plan.parse, "DDR[2]") == "memory 'DDR[2]': the U280 has DDR[0] and DDR[1]"
    assert _err(memory_plan.parse, "PLRAM[0]") == \
        "memory 'PLRAM[0]': HBM[c], HBM[a:b] (c 0..31) or DDR[0], DDR[1]"
    table = {c: (memory_plan.name_of(c), memory_plan.capacity(c), memory_plan.topology_tag(c),
                 memory_plan.sim_base(c), memory_plan.kind(c)) for c in (0, 31, 32, 33)}
    assert table == {0: ("HBM[0]", 256 * MiB, "HBM[0]", 0, "hbm"),
                     31: ("HBM[31]", 256 * MiB, "HBM[31]", 31 * 256 * MiB, "hbm"),
                     32: ("DDR[0]", 16 * GiB, "bank0", 64 * GiB, "ddr"),
                     33: ("DDR[1]", 16 * GiB, "bank1", 80 * GiB, "ddr")}
    for c in (34, -1):
        for f in (memory_plan.name_of, memory_plan.capacity, memory_plan.sim_base):
            assert _err(f, c) == f"channel {c}: 0..31 (HBM) or 32, 33 (DDR)"


def test_the_channel_of_a_host_stand_in_address():
    """``sim_channel`` (the host stand-in's address -> channel). Pinned as it is, including
    what it does not check: an address past the HBM window or past DDR[1] still gets a
    channel number (32, 34)."""
    cases = {0: 0, 256 * MiB - 1: 0, 256 * MiB: 1, 31 * 256 * MiB: 31,
             32 * 256 * MiB: 32, 64 * GiB: 32, 80 * GiB - 1: 32, 80 * GiB: 33, 96 * GiB: 34}
    assert {a: memory_plan.sim_channel(a) for a in cases} == cases
    arena = hostmem.HostArena()
    got = (hostmem.CHANNEL_BYTES, arena.capacity, engine_sim.PC_BYTES, engine_sim.OUT_BASE)
    assert got == (256 * MiB, 256 * MiB, 256 * MiB, 512 * MiB)
    assert (arena.channel_capacity(5), arena.channel_capacity(33)) == (256 * MiB, 16 * GiB)
    assert (arena.base(5), arena.base(33)) == (5 * 256 * MiB, 80 * GiB)
    assert arena.alloc(100, 5).address == 5 * 256 * MiB
    assert arena.alloc(100, 33).address == 80 * GiB
    # for messages, an address in no window says so (sim_channel above is unchanged)
    assert [memory_plan.outside(a) for a in (0, 32 * 256 * MiB - 1, 32 * 256 * MiB,
                                             64 * GiB - 1, 64 * GiB, 96 * GiB - 1, 96 * GiB)
            ] == [None, None, "past the end of HBM[31]", "past the end of HBM[31]", None, None,
                  "past the end of DDR[1]"]


def test_an_engine_image_past_the_hbm_window_is_named_so():
    """An engine's operand that overflowed the last pseudo-channel is "past the end of
    HBM[31]", not "on channel 32" (DDR[0]'s number); one on another channel as before."""
    s = engines.EngineSpec(unit="op_spa", n=2, slot=1, pcs=[30, 31])
    assert engines.check_image_channels(s, [[30 * 256 * MiB + 64], [32 * 256 * MiB + 64]]) == [
        "engine 1: operand at 0x200000040 is past the end of HBM[31], its master reaches "
        "HBM[31] only"]
    assert engines.check_image_channels(s, [[9 * 256 * MiB], []]) == [
        "engine 0: operand at 0x90000000 is on channel 9, its master reaches HBM[30] only"]
    assert engines.check_image_channels(s, [[9 * 4096], []], pc_bytes=4096) == [
        "engine 0: operand at 0x9000 is on channel 9, its master reaches HBM[30] only"]


def test_the_plan_of_one_engine():
    s = engines.EngineSpec(unit="op_spa", n=1, slot=1)
    assert s.pcs == [8] and s.shell == tuple(range(8))
    pl = memory_plan.plan(s, None, P)
    assert pl.mem == {"in": "HBM[0:7]", "res": "HBM[0:7]", "out": "HBM[0:7]", "e0": "HBM[8]"}
    assert pl.changed == [] and set(pl.kinds().values()) == {"hbm"}
    assert pl.fits({"e0": 300 * MiB, "in": GiB, "res": GiB, "out": 1}) == [
        "HBM[0:7] holds 2048 MiB, ['in', 'out', 'res'] need 2048 MiB",
        "HBM[8] holds 256 MiB, ['e0'] need 300 MiB"]
    pl = memory_plan.plan(s, {"e0": "DDR[0]"}, P)
    assert pl.mem["e0"] == "DDR[0]" and pl.changed == ["e0"] and pl.to_json() == {"e0": "DDR[0]"}
    assert pl.kinds()["e0"] == "ddr"
    assert op_build.link_cfg("op_krnl", P, s) == (
        "# v++ link configuration for op_krnl (generated).\n[connectivity]\n"
        "sp=op_krnl_1.in_mem:HBM[0:7]\nsp=op_krnl_1.res_mem:HBM[0:7]\n"
        "sp=op_krnl_1.out_mem:HBM[0:7]\nsp=op_krnl_1.e0_mem:HBM[8]\n\n"
        "[advanced]\nparam=general.maxThreads=16\n")
    assert memory_plan.port_channels(
        {"memory": {"res": "DDR[0]"}, "engines": {"pcs": [8, 33]}}, P) == {
        "in": list(range(8)), "res": [32], "out": list(range(8)), "e0": [8], "e1": [33]}


def test_the_plan_of_a_32_engine_array():
    """32 engines: the default channels (8 + k) run past HBM[31] and are refused; 24 on
    HBM[8..31] and 8 sharing DDR[0] pass; 16 on one DDR bank exceed its 15 masters; with the
    shell's masters moved to DDR[1], 32 engines take HBM[0..31]."""
    assert _err(engines.EngineSpec, unit="op_spa", n=32, slot=1) == (
        "pseudo-channels are 0..31 (DDR banks 32, 33), got "
        f"{list(range(8, 40))}")
    s = engines.EngineSpec(unit="op_spa", n=32, slot=1, pcs=list(range(8, 32)) + [32] * 8)
    pl = memory_plan.plan(s, None, P)
    assert [pl.mem[f"e{k}"] for k in range(32)] == \
        [f"HBM[{c}]" for c in range(8, 32)] + ["DDR[0]"] * 8
    assert pl.changed == []
    text = op_build.link_cfg("op_krnl", P, s)
    assert text.count("sp=") == 35 and "sp=op_krnl_1.e23_mem:HBM[31]" in text
    assert "sp=op_krnl_1.e31_mem:DDR[0]" in text
    s16 = engines.EngineSpec(unit="op_spa", n=32, slot=1,
                             pcs=list(range(8, 24)) + [32] * 16)
    assert _err(memory_plan.plan, s16, None, P) == (
        f"DDR[0]: 16 masters ({[f'e{k}' for k in range(16, 32)]}); the platform takes at "
        "most 15 per DDR bank")
    s_all = engines.EngineSpec(unit="op_spa", n=32, slot=1, pcs=list(range(32)), shell=())
    pl = memory_plan.plan(s_all, {"in": "DDR[1]", "res": "DDR[1]", "out": "DDR[1]"}, P)
    assert [pl.mem[f"e{k}"] for k in range(32)] == [f"HBM[{c}]" for c in range(32)]
    assert pl.changed == ["in", "res", "out"]
    assert _err(memory_plan.plan, s_all, None, P) == (
        "engine e0 on HBM[0], inside the 'in' master's range HBM[0:7]: an engine's channel "
        "is its own")


def test_engine_and_slot_checks():
    def spec(**kw):
        return _err(engines.EngineSpec, unit="u", slot=1, **kw)

    assert spec(n=2, pcs=[8, 8]) == "engines of u: 2 distinct pseudo-channels needed, got [8, 8]"
    assert spec(n=2, pcs=[3, 9]) == "HBM[0:7] belong to the shell's masters; engines got [3, 9]"
    assert spec(n=2, pcs=[8, 34]) == "pseudo-channels are 0..31 (DDR banks 32, 33), got [8, 34]"
    assert spec(n=2, pcs=[40, 9]) == "pseudo-channels are 0..31 (DDR banks 32, 33), got [40, 9]"
    assert spec(n=3) == "engines of u: n = 3, a power of two 1..32"
    assert spec(n=64) == "engines of u: n = 64, a power of two 1..32"
    assert engines.EngineSpec(unit="u", n=2, slot=1, pcs=[32, 32]).pcs == [32, 32]  # shared DDR
    one = engines.EngineSpec(unit="u", n=1, slot=1)
    assert _err(memory_plan.plan, one, {"e0": "HBM[8:9]"}, P) == (
        "--bind e0=HBM[8:9]: an engine's master is bound to one bank (HBM[c] or DDR[i]), "
        "never a range")
    assert _err(memory_plan.plan, one, {"e0": "HBM[3]"}, P) == (
        "engine e0 on HBM[3], inside the 'in' master's range HBM[0:7]: an engine's channel "
        "is its own")
    assert _err(memory_plan.plan, one, {"x": "HBM[3]"}, P) == (
        "--bind: unknown port(s) ['x']; this kernel's masters are ['in', 'res', 'out', 'e0']")
    assert _err(op_build.check_link_options, {"slr": "SLR3"}) == \
        "slr 'SLR3': SLR0, SLR1 or SLR2 (U280)"


# ── the DRAM bank map inside a pseudo-channel ─────────────────────────────────────────────


def test_the_bank_map_of_every_consumer():
    """16 banks of 1 KiB pages, repeating every 16 KiB: the simulation presets, the
    pricing profiles, the memory-path warnings, the slice jobs and the card file."""
    for name in ("hbm_u280_banks", "hbm_u280_banks2"):
        kw = AxiReadMemory.PRESETS[name]
        assert (kw["banks"], kw["bank_page_bytes"], kw["row_bytes"]) == (16, 1024, 16384)
    assert "banks" not in AxiReadMemory.PRESETS["hbm_u280"]
    assert list(AxiReadMemory.PRESETS["hbm_u280_banks2"]) == [
        "beat_bytes", "latency", "jitter", "max_outstanding", "max_burst_beats", "row_bytes",
        "row_hit_saving", "bank_page_bytes", "banks", "bank_cycle", "row_open", "dram_beat",
        "calibration"]
    assert list(PROFILES["axi3_hbm_pc_256_banks2"]) == [
        "beat_bytes", "clock_mhz", "latency_cycles", "in_flight_cap", "in_flight_default",
        "max_burst_beats", "residual", "row_hit_saving", "bank_cycle", "row_open", "dram_beat",
        "row_bytes", "bank_page_bytes", "banks", "source"]
    for name in ("axi3_hbm_pc_256_banks", "axi3_hbm_pc_256_banks2"):
        prof = PROFILES[name]
        assert (prof["banks"], prof["bank_page_bytes"], prof["row_bytes"]) == (16, 1024, 16384)
    assert mp_memory.bank_period() == 16384
    assert [slice_jobs.bank_of(o) for o in (0, 1023, 1024, 15 * 1024, 16 * 1024, 17 * 1024 + 5)
            ] == [0, 0, 1, 15, 0, 1]
    hbm = card_mod.load("u280").memory("HBM")
    assert (hbm.bank_period, hbm.bank_page) == (16384, 1024)
    # the simulator's bank and row of an address: row | 16 banks | 1 KiB column
    m = AxiReadMemory.preset("hbm_u280_banks", {})
    m._open_banks(0x4400, 2048)  # 17 KiB .. 19 KiB: banks 1 and 2 of row 1
    m._open_banks(0x3C00, 32)  # 15 KiB: bank 15 of row 0
    assert m._bank_row == {1: 1, 2: 1, 15: 0}


# ── asp memplan (memplan/) ────────────────────────────────────────────────────────────────


def test_memplan_card_values():
    c = card_mod.load("u280")
    got = {k: (m.count, m.capacity, m.slr, m.masters_per_memory, m.raw, m.rate,
               m.bank_period, m.bank_page, m.default_efficiency) for k, m in c.memories.items()}
    assert got == {
        "HBM": (32, 256 * MiB, ["SLR0"], 1, 14.4e9, 13.27e9, 16384, 1024, None),
        "DDR": (2, 16 * GiB, ["SLR0", "SLR1"], 15, 19.2e9, 18.0e9, 0, 0, 0.85),
        "PLRAM": (6, 128 * 1024, ["SLR0", "SLR0", "SLR1", "SLR1", "SLR2", "SLR2"], 15, None,
                  None, 0, 0, 1.0)}
    # the platform's master limits and the topology names (platforminfo, MEM_TOPOLOGY)
    assert {k: (m.max_masters, m.topology, [m.tag(i) for i in range(min(m.count, 2))])
            for k, m in c.memories.items()} == {
        "HBM": (32, [], ["HBM[0]", "HBM[1]"]), "DDR": (15, ["bank0", "bank1"], ["bank0", "bank1"]),
        "PLRAM": (15, [], ["PLRAM[0]", "PLRAM[1]"])}

    rates = {a: (round(c.master_rate(*a).value), c.master_rate(*a).kind) for a in (
        ("HBM", 256, 300), ("HBM", 256, 290), ("HBM", 512, 300), ("HBM", 512, 225),
        ("DDR", 256, 300), ("DDR", 512, 300), ("PLRAM", 256, 300), ("HBM", 128, 300))}
    assert rates == {("HBM", 256, 300): (9302400000, "measured"),
                     ("HBM", 256, 290): (8992320000, "assumed"),
                     ("HBM", 512, 300): (12600000000, "measured"),
                     ("HBM", 512, 225): (11790000000, "assumed"),
                     ("DDR", 256, 300): (9600000000, "measured"),
                     ("DDR", 512, 300): (16320000000, "assumed"),
                     ("PLRAM", 256, 300): (9600000000, "assumed"),
                     ("HBM", 128, 300): (4700000000, "published")}
    gathers = {a: (c.gather_fraction(*a).value, c.gather_fraction(*a).kind) for a in (
        ("HBM", 256, 1), ("HBM", 256, 4), ("HBM", 256, 8), ("HBM", 256, 16), ("DDR", 256, 1),
        ("DDR", 256, 4), ("DDR", 128, 4))}
    assert gathers == {("HBM", 256, 1): (0.21, "measured"), ("HBM", 256, 4): (0.69, "measured"),
                       ("HBM", 256, 8): (0.69, "measured"), ("HBM", 256, 16): (1.0, "measured"),
                       ("DDR", 256, 1): (0.226, "measured"),
                       ("DDR", 256, 4): (0.931, "measured"),
                       ("DDR", 128, 4): (1.0, "assumed")}



def test_a_bad_card_file_fails_with_one_message_naming_it(tmp_path):
    """The card file is read at import by the memory plan and the simulators: a malformed
    one says which file and what is wrong (not an IndexError or KeyError later)."""
    good = (ROOT / "agentsparse/memplan/data/u280.toml").read_text()
    cases = {
        "topology": good.replace('topology = ["bank0", "bank1"]', 'topology = ["bank0"]'),
        "count": good.replace("count = 2\n", "", 1),
        "syntax": good + "\n[[memory]\n",
    }
    for what, text in cases.items():
        path = tmp_path / f"{what}.toml"
        path.write_text(text)
        with pytest.raises(card_mod.CardError) as e:
            card_mod.load(path)
        msg = str(e.value)
        assert msg.startswith(f"card data {path} cannot be read: "), (what, msg)
    assert "1 topology names for 2 instances" in _load_err(tmp_path / "topology.toml")
    assert "no 'count'" in _load_err(tmp_path / "count.toml")
    with pytest.raises(card_mod.CardError, match="no card data .*nope.toml"):
        card_mod.load(tmp_path / "nope.toml")
    with pytest.raises(card_mod.CardError, match=r"u280\.toml\): no memory 'SRAM'"):
        card_mod.load("u280").memory("SRAM")


def _load_err(path: Path) -> str:
    with pytest.raises(card_mod.CardError) as e:
        card_mod.load(path)
    return str(e.value)


def _rounded(v):
    """``v`` with every float cut to 12 significant digits: the digests must not depend on
    the last bit of a sum (Python 3.12's ``sum`` of floats is compensated, 3.11's is not:
    0.002359189841269841 against ...8414 for one token time, found by the hosted CI run)."""
    if isinstance(v, float):
        return float(f"{v:.12g}")
    if isinstance(v, dict):
        return {k: _rounded(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_rounded(x) for x in v]
    return v


def _digest(r: dict) -> str:
    """The placement and the ceiling of a result (its plan-file inputs and the wording of
    its assumptions left out), floats at 12 significant digits (:func:`_rounded`)."""
    keep = {k: v for k, v in public(r).items() if k not in ("inputs", "assumptions")}
    # the declared-sharing fields (2026-11-27, `beside`) left out when empty, so a plan that
    # declares none keeps its digest: the placement is what is pinned, not the schema
    keep["masters"] = [{k: v for k, v in m.items() if not (k == "assumed" and not v)}
                       for m in keep.get("masters", [])]
    if "capacity" in keep:
        keep["capacity"] = {**keep["capacity"], "memories": [
            {k: v for k, v in m.items() if not (k == "shared_by_declaration" and not v)}
            for m in keep["capacity"].get("memories", [])]}
    return hashlib.sha256(json.dumps(_rounded(keep), sort_keys=True,
                                     default=str).encode()).hexdigest()[:16]


MEMPLAN_POINTS = [
    (EX8, {"wbits": 4, "ctx": 65536, "attn": "sparse", "w_width": 256}, ["28526d384a0ea61e"]),
    (EX8, {"wbits": 8, "ctx": 4096, "attn": "dense", "w_width": 512}, ["c92610ee7cc1c0fa"]),
    (EX1, {"wbits": 4, "ctx": 4096}, ["844ea84e61c22d95", "e5be770c86e8ec63",
                                      "c3ffaace0e643bab", "48b6e1a7aa2e3ca7"]),
]


@pytest.mark.parametrize("path,fixed,digests", MEMPLAN_POINTS,
                         ids=["8b-int4-64k-sparse", "8b-int8-4k-dense-512", "1b-int4-4k"])
def test_memplan_placements_of_the_examples(path, fixed, digests):
    _plan, res = run(path, fixed)
    assert [_digest(r) for r in res] == digests


OPERATOR = """
    [kernel]
    name = "op_krnl"
    shell = "operator"
    [[unit]]
    name = "attn"
    count = {n}
    phase = "attention"
    engines = "op_spa"
    args = {{ HBM = "e{{k}}_mem", DDR = "d{{k}}_mem" }}
    [[resident]]
    name = "kv"
    unit = "attn"
    bytes = "{n} * 1e6"
    memory = ["HBM"]
    read = 0
    share = "kv"
    [[resident]]
    name = "planes"
    unit = "attn"
    bytes = "{n} * {planes}"
    memory = ["HBM", "DDR"]
    read = 0
    share = "kv"
"""


def _operator(n: int, planes: str):
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "p.toml"
        p.write_text(textwrap.dedent(OPERATOR.format(n=n, planes=planes)))
        plan, (r,) = run(p)
    return plan, r


def test_memplan_on_the_operator_shell():
    """``asp memplan`` reserves HBM[0:7] for the operator shell (``OPERATOR_SHELL_PCS``,
    the same range as the memory plan's default shell) and names a DDR master of an engine
    as a gap: the memory plan accepts ``--bind e<k>=DDR[i]`` (a disagreement, pinned)."""
    assert OPERATOR_SHELL_PCS == memory_plan.default_shell(P) == "HBM[0:7]"
    plan, r = _operator(4, "1e6")
    assert [m["memory"] for m in r["masters"]] == ["HBM[8]", "HBM[9]", "HBM[10]", "HBM[11]"]
    assert engine_options(plan, r["_point"], r["_placement"]) == [
        "--engines op_spa=4 --engine-pcs 8,9,10,11"]
    assert connectivity(plan, r["_placement"]).splitlines()[1:] == [
        f"sp=op_krnl_1.e{k}_mem:HBM[{8 + k}]" for k in range(4)]
    plan, r = _operator(4, "300e6")
    assert sorted({m["memory"] for m in r["masters"]}) == [
        "DDR[0]", "DDR[1]", "HBM[10]", "HBM[11]", "HBM[8]", "HBM[9]"]
    assert engine_options(plan, r["_point"], r["_placement"]) == [
        "--engines op_spa=4 --engine-pcs 8,9,10,11",
        "# gap: 4 master(s) of attn on ['DDR[0]', 'DDR[1]'] have no port in the operator "
        "shell's engine array (one HBM master per engine today)"]
    # 32 engines, one PC each: HBM[0:7] stay the shell's, so engines 24..31 find none
    # (the memory plan takes 32 engines once the shell's masters are bound to DDR)
    plan, r = _operator(32, "1e6")
    assert not r["ok"] and len(r["refusals"]) == 8 and _digest(r) == "34fe97c30314ce3a"
    assert r["refusals"][0] == (
        "kv shard(s) 24..24 of attn instance 24 (1.0 MB): HBM: no memory left for a new "
        "master (32 considered, 8 reserved, the rest at 1 master(s) each)")


# ── the foreign xclbin planner (foreign/job.py): sizes from the xclbin itself ─────────────


def _job(tmp: Path, body: str) -> jobmod.Job:
    p = tmp / "job.toml"
    p.write_text(f'xclbin = "{tmp / "k.xclbin"}"\n' + body)
    return jobmod.load(p)


SHELL3 = ("[buffers.in_mem]\nsize = 4096\n[buffers.res_mem]\nsize = {res}\n"
          "[buffers.out_mem]\nsize = 4096\n")


def test_the_foreign_planner_on_our_bitstream(tmp_path):
    v = _opspa4()
    pl = jobmod.plan(_job(tmp_path, SHELL3.format(res=GiB)), v)
    assert [(b.name, b.index, b.size, b.memory, b.bank_index) for b in pl.buffers] == [
        ("in_mem", 0, 4096, "HBM[0:7]", None), ("res_mem", 1, GiB, "HBM[0:7]", None),
        ("out_mem", 2, 4096, "HBM[0:7]", None)]
    with pytest.raises(jobmod.JobError) as e:
        jobmod.plan(_job(tmp_path, SHELL3.format(res=2 * GiB)), v)
    assert "memory HBM[0:7]: buffers need 2147491840 bytes, the 8 banks have 2147483648" \
        in str(e.value)
    absolute = 'addressing = "absolute"\n' + SHELL3.format(res=4096)
    pl = jobmod.plan(_job(tmp_path, absolute + '[memory."HBM[3]"]\nsize = 8192\n'), v)
    assert [(b.name, b.memory, b.bank_index, b.must_be_at) for b in pl.buffers][-1] == \
        ("HBM[3]", "HBM[3]", 3, 3 * 256 * MiB)
    with pytest.raises(jobmod.JobError) as e:
        jobmod.plan(_job(tmp_path, absolute + '[memory."DDR[0]"]\nsize = 4096\n'), v)
    assert "memory.DDR[0]: the xclbin does not use bank0: XRT cannot allocate there" \
        in str(e.value)
