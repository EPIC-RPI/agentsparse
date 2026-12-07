"""``asp memplan``: capacity refusal, bank-trap offsets, one master per resident unless
shared, ceilings against hand-computed cases, the two shipped examples, the link lines."""

from __future__ import annotations

import json
import re
import textwrap
from pathlib import Path

import pytest

from agentsparse import cli
from agentsparse.memplan import card as card_mod
from agentsparse.memplan import run
from agentsparse.memplan.expr import ExprError, evaluate
from agentsparse.memplan.link import connectivity, engine_options
from agentsparse.memplan.spec import PlanError

ROOT = Path(__file__).resolve().parents[1]
EX8 = ROOT / "docs/examples/memplan_llama31_8b.toml"
EX1 = ROOT / "docs/examples/memplan_llama32_1b.toml"
MiB = 2**20
HBM256 = 0.969 * 32 * 300e6  # the card file's measured 256-bit rate


def _plan(tmp_path: Path, body: str, name: str = "p.toml") -> Path:
    p = tmp_path / name
    p.write_text(textwrap.dedent(body))
    return p


def _one(path: Path, **fixed):
    plan, res = run(path, fixed)
    assert len(res) == 1
    return plan, res[0]


SIMPLE = """
    title = "t"
    [[unit]]
    name = "w"
    count = 4
    phase = "weights"
    [[resident]]
    name = "weights"
    unit = "w"
    bytes = 1e9
    memory = ["HBM"]
    read = 1e9
"""


# ---- the card file ---------------------------------------------------------------------

def test_card_file_numbers_have_sources():
    c = card_mod.load("u280")
    assert c.memory("HBM").count == 32 and c.memory("HBM").capacity == 256 * MiB
    assert c.memory("DDR").capacity == 16 * 2**30 and c.memory("PLRAM").count == 6
    for m in c.memories.values():
        assert "capacity" in m.src and "masters_per_memory" in m.src
    r = c.master_rate("HBM", 256, 300)
    assert r.kind == "measured" and r.value == pytest.approx(HBM256)
    # an unlisted clock takes the listed entry's efficiency and says so
    r = c.master_rate("HBM", 256, 290)
    assert r.kind == "assumed" and r.value == pytest.approx(0.969 * 32 * 290e6)
    assert "not listed" in r.note
    # DDR: a 256-bit master measured (probe32); 512 bits capped at the bank's measured rate
    assert c.master_rate("DDR", 256, 300).kind == "measured"
    assert c.master_rate("DDR", 512, 300).value == pytest.approx(16.32e9)  # 0.85 assumed
    assert c.gather_fraction("HBM", 256, 4).value == 0.69
    assert c.gather_fraction("HBM", 256, 8).value == 0.69  # the shorter entry's
    assert c.gather_fraction("DDR", 256, 4).kind == "measured"
    assert c.gather_fraction("DDR", 128, 4).kind == "assumed"


# ---- expressions -----------------------------------------------------------------------

def test_expressions_are_arithmetic_only():
    env = {"a": 3, "mode": "sparse"}
    assert evaluate("2 * a + 1", env) == 7
    assert evaluate("ceil(a / 2) if mode == 'sparse' else 0", env) == 2
    assert evaluate(5, env) == 5
    for bad in ("__import__('os')", "a.real", "[1][0]", "open('x')", "b + 1"):
        with pytest.raises(ExprError):
            evaluate(bad, env)


# ---- capacity --------------------------------------------------------------------------

def test_refuses_a_shard_larger_than_a_pseudo_channel():
    # int8 8B weights on 24 PCs: 312.8 MB a shard against 268.4 MB
    _, r = _one(EX8, wbits=8, ctx=4096, attn="sparse", w_width=256, n_w=24, n_attn=8)
    assert not r["ok"]
    assert any("weights" in x and "larger than one HBM memory" in x for x in r["refusals"])
    assert "tok_s" not in r


def test_refuses_when_the_memories_are_full(tmp_path):
    # 40 shards of 200 MB: 32 PCs take one each (one master a PC), 8 find no PC
    p = _plan(tmp_path, SIMPLE.replace("count = 4", "count = 40").replace("1e9", "8e9", 1))
    _, r = _one(p)
    assert not r["ok"] and len(r["refusals"]) == 8
    assert "no memory left for a new master" in r["refusals"][0]
    # the same bytes fit on fewer, fuller shards
    p = _plan(tmp_path, SIMPLE.replace("count = 4", "count = 32").replace("1e9", "8e9", 1))
    assert _one(p)[1]["ok"]


def test_falls_back_to_the_next_memory_kind(tmp_path):
    body = SIMPLE.replace('memory = ["HBM"]', 'memory = ["HBM[0:1]", "DDR"]')
    _, r = _one(_plan(tmp_path, body))
    mems = [g["memory"] for g in r["regions"]]
    assert mems == ["HBM[0]", "HBM[1]", "DDR[0]", "DDR[1]"]


def test_no_spill_into_a_neighbour_on_a_shared_master(tmp_path):
    # a second resident on the same instance's master must fit in that PC, else it goes
    # to the next kind: never to another PC through the same master
    body = SIMPLE + """
    [[resident]]
    name = "more"
    unit = "w"
    bytes = 1e9
    memory = ["HBM"]
    read = 0
    share = "s"
    """
    body = body.replace('read = 1e9\n', 'read = 1e9\n    share = "s"\n')
    _, r = _one(_plan(tmp_path, body))
    assert not r["ok"] and "this instance's master is on HBM[0]" in r["refusals"][0]


# ---- bank traps ------------------------------------------------------------------------

def test_concurrent_regions_start_on_different_banks(tmp_path):
    body = """
    [[unit]]
    name = "e"
    count = 1
    phase = "a"
    [[resident]]
    name = "x"
    unit = "e"
    shards = 3
    bytes = "3 * 65536"
    memory = ["HBM"]
    share = "kv"
    read = 0
    [[resident]]
    name = "g"
    unit = "e"
    bytes = 1000
    memory = ["HBM"]
    share = "kv"
    read = 0
    shape = "gather"
    beats = 4
    """
    _, r = _one(_plan(tmp_path, body))
    bases = [g["base"] for g in r["regions"]]
    # three 64 KiB shards: residues 0, 1, 2 KiB; the 4-beat gather takes a 4 KiB window
    # clear of them, at 4 KiB
    assert [b % 16384 for b in bases] == [0, 1024, 2048, 4096]
    assert bases[1] >= bases[0] + 65536 and bases[2] >= bases[1] + 65536
    assert len({g["memory"] for g in r["regions"]}) == 1 and not r["warnings"]


def test_more_regions_than_banks_warns(tmp_path):
    body = """
    [[unit]]
    name = "e"
    count = 1
    phase = "a"
    [[resident]]
    name = "x"
    unit = "e"
    shards = 17
    bytes = "17 * 4096"
    memory = ["HBM"]
    read = 0
    """
    _, r = _one(_plan(tmp_path, body))
    assert r["ok"] and any("share a bank window" in w for w in r["warnings"])
    assert len({g["base"] % 16384 for g in r["regions"]}) == 16


def test_ddr_regions_are_page_aligned_without_stagger(tmp_path):
    body = SIMPLE.replace('memory = ["HBM"]', 'memory = ["DDR[0]"]').replace(
        "count = 4", "count = 1").replace("bytes = 1e9", "bytes = 3000")
    body += """
    [[resident]]
    name = "b"
    unit = "w"
    bytes = 100
    memory = ["DDR[0]"]
    read = 0
    share = "t"
    """
    body = body.replace('read = 1e9\n', 'read = 1e9\n    share = "t"\n')
    _, r = _one(_plan(tmp_path, body))
    assert [g["base"] for g in r["regions"]] == [0, 4096]


# ---- masters ---------------------------------------------------------------------------

TWO = """
    [[unit]]
    name = "e"
    count = 2
    phase = "a"
    [[resident]]
    name = "x"
    unit = "e"
    bytes = 1e6
    memory = ["HBM"]
    read = 0
    {share}
    [[resident]]
    name = "y"
    unit = "e"
    bytes = 1e6
    memory = ["HBM"]
    read = 0
    {share}
"""


def test_two_residents_never_share_a_master_unless_declared(tmp_path):
    _, r = _one(_plan(tmp_path, TWO.format(share="")))
    by_master = {}
    for g in r["regions"]:
        by_master.setdefault(g["master"], set()).add(g["resident"])
    assert all(len(v) == 1 for v in by_master.values()) and len(by_master) == 4
    # each new master took its own pseudo-channel
    assert len({m["memory"] for m in r["masters"]}) == 4
    assert {m["name"] for m in r["masters"]} == {"e0_hbm_x", "e0_hbm_y", "e1_hbm_x", "e1_hbm_y"}
    _, r = _one(_plan(tmp_path, TWO.format(share='share = "kv"')))
    assert len(r["masters"]) == 2
    assert all(m["residents"] == ["x", "y"] for m in r["masters"])


def test_one_master_per_pseudo_channel(tmp_path):
    body = TWO.format(share="").replace('memory = ["HBM"]', 'memory = ["HBM[3:4]"]')
    _, r = _one(_plan(tmp_path, body))
    assert not r["ok"] and len(r["refusals"]) == 2
    assert "no memory left for a new master" in r["refusals"][0]


def test_ddr_banks_take_several_masters(tmp_path):
    body = TWO.format(share="").replace('memory = ["HBM"]', 'memory = ["DDR"]')
    _, r = _one(_plan(tmp_path, body))
    assert r["ok"]
    assert sorted(m["memory"] for m in r["masters"]) == ["DDR[0]", "DDR[0]", "DDR[1]", "DDR[1]"]


# ---- ceilings against hand-computed cases ----------------------------------------------

def test_ceiling_bound_by_the_masters(tmp_path):
    _, r = _one(_plan(tmp_path, SIMPLE))
    t = 0.25e9 / HBM256  # each of 4 masters reads a quarter of 1 GB
    assert r["token_seconds"] == pytest.approx(t)
    assert r["tok_s"] == pytest.approx(1 / t)
    assert r["binding"].startswith("phase weights: master w0_hbm")
    assert r["read_per_token_by_kind"] == {"HBM": pytest.approx(1e9)}


def test_ceiling_bound_by_compute_and_phases_add(tmp_path):
    body = SIMPLE + """
    [[unit]]
    name = "a"
    count = 2
    phase = "attention"
    cycles_per_token = 3e6
    [[resident]]
    name = "kv"
    unit = "a"
    bytes = 1e6
    memory = ["HBM"]
    read = 2e6
    """
    _, r = _one(_plan(tmp_path, body))
    t_w, t_a = 0.25e9 / HBM256, 3e6 / 300e6  # compute: 10 ms > 1 MB / 9.3 GB/s
    assert [p["phase"] for p in r["phases"]] == ["weights", "attention"]
    assert r["phases"][1]["binding"]["term"] == "compute"
    assert r["token_seconds"] == pytest.approx(t_w + t_a)


def test_ceiling_bound_by_a_shared_ddr_bank(tmp_path):
    body = SIMPLE.replace('memory = ["HBM"]', 'memory = ["DDR[0]"]')
    _, r = _one(_plan(tmp_path, body))
    # 4 masters at 9.6 GB/s each (measured, 256 bits), but one bank of 18.0 GB/s for all
    assert r["phases"][0]["binding"]["term"] == "memory"
    assert r["token_seconds"] == pytest.approx(1e9 / 18.0e9)


def test_gather_is_priced_at_the_measured_fraction(tmp_path):
    body = SIMPLE.replace('read = 1e9', 'read = 1e9\n    shape = "gather"\n    beats = 4')
    _, r = _one(_plan(tmp_path, body))
    assert r["token_seconds"] == pytest.approx(0.25e9 / (HBM256 * 0.69))


# ---- the two examples against the hand-made plan ---------------------------------------

def _table(path: Path) -> dict[tuple, dict]:
    _, res = run(path)
    return {tuple(r["values"].values()): r for r in res}


# (wbits, ctx, attn, w_width) -> tok/s in the hand-made plan's tables, where the planner
# agrees with it to 0.1 tok/s (the planner adds the embedding row, about 1 us a token)
AGREES_8B = {
    (4, 4096, "dense", 256): 47.2, (4, 4096, "sparse", 256): 54.5,
    (4, 16384, "dense", 256): 30.5, (4, 16384, "sparse", 256): 50.5,
    (4, 65536, "sparse", 256): 39.1,
    (4, 4096, "sparse", 512): 72.4, (4, 16384, "sparse", 512): 65.6,
    (4, 65536, "sparse", 512): 47.6,
}
# where they differ, the planner's value and why (docs/memplan.md, "Against the plan it
# replaces")
DIFFERS_8B = {
    # the DDR rows moved with the measured DDR rate (18.0 GB/s a bank, probe32, 2026-11-24;
    # 16.32 GB/s assumed before: 6.7, 16.2, 6.2)
    (4, 65536, "dense", 256): (7.32, 6.3),  # headers stay in HBM; only planes read from DDR
    (4, 4096, "dense", 512): (60.1, 63.9),  # the report's dense column has 512-bit KV masters
    (4, 16384, "dense", 512): (35.4, 41.4),
    (8, 4096, "dense", 256): (27.4, 26.6),  # KV fits on the 4 PCs left; report used DDR
    (8, 4096, "sparse", 256): (32.4, 33.5),  # 4 engines, two waves, not 8 on 4 PCs
    (8, 16384, "sparse", 256): (29.6, 32.0),
    (8, 65536, "sparse", 256): (22.1, 27.0),
    (8, 16384, "dense", 256): (17.05, 15.6),
    (8, 65536, "dense", 256): (6.75, 5.9),
}


def test_example_8b_reproduces_the_hand_made_tables():
    t = _table(EX8)
    assert len(t) == 24 and all(r["ok"] for r in t.values())
    for key, want in AGREES_8B.items():
        assert t[key]["tok_s"] == pytest.approx(want, abs=0.06), key
    for key, (planner, _report) in DIFFERS_8B.items():
        assert t[key]["tok_s"] == pytest.approx(planner, abs=0.06), key
    # the placement of the recommended configuration (int4): 24 weight PCs of 161 MB,
    # 8 KV PCs, the planes moved to DDR only at 64k
    r = t[(4, 16384, "sparse", 256)]
    used = {m["memory"]: m for m in r["capacity"]["memories"]}
    assert used["HBM[0]"]["used"] == pytest.approx(161.2e6, rel=1e-3)
    assert used["HBM[24]"]["used"] == pytest.approx(148e6, rel=0.01)
    assert {g["memory"] for g in r["regions"] if g["resident"] == "kv_planes"} == {
        f"HBM[{i}]" for i in range(24, 32)}
    r = t[(4, 65536, "sparse", 256)]
    assert {g["memory"] for g in r["regions"] if g["resident"] == "kv_planes"} == {
        "DDR[0]", "DDR[1]"}
    assert r["read_per_token_by_kind"]["DDR"] == pytest.approx(152.6e6, rel=1e-3)
    assert r["capacity"]["kinds"]["DDR"]["used"] > 4.29e9 + 1.05e9
    # int8: 28 weight PCs nearly full, 4 engines
    r = t[(8, 4096, "sparse", 256)]
    assert sum(1 for m in r["masters"] if m["unit"] == "wmat") == 28
    fullest = max(m["used"] for m in r["capacity"]["memories"] if m["memory"].startswith("HBM"))
    assert 0 < 256 * MiB - fullest < 0.5e6


def test_example_1b_reproduces_the_hand_made_tables():
    t = _table(EX1)
    assert len(t) == 24 and all(r["ok"] for r in t.values())
    # 24 int4 weight masters at 9.3 GB/s, sparse engines: 322 / 289 / 204
    for ctx, want in ((4096, 322.0), (16384, 288.5), (65536, 203.6)):
        assert t[(4, ctx, "sparse", 256)]["tok_s"] == pytest.approx(want, abs=0.15)
    for r in t.values():  # everything in HBM but the embedding table
        assert {g["memory"].split("[")[0] for g in r["regions"]
                if g["resident"] != "embedding"} == {"HBM"}
    assert any("hd = 64 engine" in a for a in t[(4, 4096, "sparse", 256)]["assumptions"])


# ---- link lines ------------------------------------------------------------------------

def test_link_lines_bind_every_master_to_its_memory():
    plan, r = _one(EX8, wbits=4, ctx=65536, attn="sparse", w_width=256)
    text = connectivity(plan, r["_placement"])
    lines = text.splitlines()
    assert lines[0] == "[connectivity]"
    assert "sp=llm_krnl_1.w0_mem:HBM[0]" in lines and "sp=llm_krnl_1.e7_mem:HBM[31]" in lines
    assert "sp=llm_krnl_1.d1_mem:DDR[1]" in lines and "sp=llm_krnl_1.emb_mem:DDR[0]" in lines
    assert len(lines) == 1 + 24 + 8 + 8 + 1
    assert engine_options(plan, r["_point"], r["_placement"]) == []  # not the operator shell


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


def test_operator_shell_plan_gives_the_engine_options(tmp_path):
    pytest.importorskip("numpy")
    plan, r = _one(_plan(tmp_path, OPERATOR.format(n=4, planes="1e6")))
    pcs = [m["memory"] for m in r["masters"]]
    assert pcs == ["HBM[8]", "HBM[9]", "HBM[10]", "HBM[11]"]  # HBM[0:7] are the shell's
    assert engine_options(plan, r["_point"], r["_placement"]) == [
        "--engines op_spa=4 --engine-pcs 8,9,10,11"]
    assert "sp=op_krnl_1.e0_mem:HBM[8]" in connectivity(plan, r["_placement"])
    # planes too large for the PC go to DDR: a master the shell has no port for
    plan, r = _one(_plan(tmp_path, OPERATOR.format(n=4, planes="300e6")))
    opts = engine_options(plan, r["_point"], r["_placement"])
    assert opts[0].startswith("--engines op_spa=4") and opts[1].startswith("# gap: 4 master")
    # the shell's argument names
    plan, r = _one(_plan(tmp_path, OPERATOR.format(n=4, planes="1e6").replace(
        'HBM = "e{k}_mem"', 'HBM = "x{k}"')))
    with pytest.raises(PlanError, match="e0_mem"):
        engine_options(plan, r["_point"], r["_placement"])
    # the engine array's own rule: a power of two
    plan, r = _one(_plan(tmp_path, OPERATOR.format(n=3, planes="1e6")))
    with pytest.raises(ValueError, match="power of two"):
        engine_options(plan, r["_point"], r["_placement"])


# ---- the command -----------------------------------------------------------------------

def test_cli_exit_codes_and_json(tmp_path, capsys):
    assert cli.main(["memplan", str(EX1), "--set", "wbits=4", "--set", "ctx=4096",
                     "--set", "attn=sparse", "--set", "w_width=256", "--link"]) == 0
    out = capsys.readouterr().out
    assert "ceiling 321.9 tokens/s" in out and "sp=llm_krnl_1.w23_mem:HBM[23]" in out
    assert "masters: 24 x 256-bit at 300 MHz on HBM (wmat); 8 x 256-bit" in out
    out_json = tmp_path / "r.json"
    assert cli.main(["memplan", str(EX8), "--set", "attn=sparse", "--json",
                     str(out_json)]) == 0
    data = json.loads(out_json.read_text())
    assert len(data) == 12 and all("tok_s" in d for d in data)
    assert "binding" in capsys.readouterr().out
    assert cli.main(["memplan", str(EX8), "--set", "wbits=8", "--set", "n_w=24"]) == 1
    capsys.readouterr()
    assert cli.main(["memplan", str(tmp_path / "missing.toml")]) == 2
    bad = _plan(tmp_path, SIMPLE.replace('read = 1e9', 'read = "nope * 2"'), "bad.toml")
    assert cli.main(["memplan", str(bad)]) == 2
    assert cli.main(["memplan", str(EX8), "--link"]) == 2  # many points


def test_plan_shape_errors(tmp_path):
    with pytest.raises(PlanError, match="unknown keys"):
        run(_plan(tmp_path, SIMPLE + "\nbogus = 1\n"))
    with pytest.raises(PlanError, match="neither a sweep axis nor a parameter"):
        run(EX8, {"wbit": 4})
    with pytest.raises(PlanError, match="multiple of the instance count"):
        run(_plan(tmp_path, SIMPLE.replace('read = 1e9', 'read = 1e9\n    shards = 6')))


def test_a_region_after_a_gather_stays_clear_of_its_whole_window(tmp_path):
    """A 4-beat gather owns a 4 KiB bank window (four 1 KiB pages, card file: bank_page
    1024, bank_period 16384); a stream placed after it must start outside the whole window,
    not only off the gather's first page (the window overlap, not equal residues)."""
    body = """
    [[unit]]
    name = "e"
    count = 1
    phase = "a"
    [[resident]]
    name = "g"
    unit = "e"
    bytes = 1000
    memory = ["HBM"]
    share = "kv"
    read = 0
    shape = "gather"
    beats = 4
    [[resident]]
    name = "s"
    unit = "e"
    bytes = 1000
    memory = ["HBM"]
    share = "kv"
    read = 0
    """
    _, r = _one(_plan(tmp_path, body))
    g, s = (next(x for x in r["regions"] if x["resident"] == n) for n in ("g", "s"))
    assert g["memory"] == s["memory"] and not r["warnings"]
    assert g["base"] % 16384 == 0
    # the residues 1, 2 and 3 KiB are inside the gather's window: the first free one is 4 KiB
    assert s["base"] % 16384 == 4096


def test_a_wide_window_shares_with_fewest_regions_when_banks_run_out(tmp_path):
    """The other direction: a later wide window over earlier narrow ones that do not start
    where it starts. Two streams take residues 0 and 1 KiB; a 2-beat gather takes an 8 KiB
    window (eight 1 KiB pages), clear at 8 KiB; a second one finds no clear 8 KiB window and
    must share: residue 0 overlaps both streams, residue 8 KiB only the first gather, so it
    shares 8 KiB (and warns)."""
    res = "".join(f"""
    [[resident]]
    name = "{n}"
    unit = "e"
    bytes = 1000
    memory = ["HBM"]
    share = "kv"
    read = 0
    """ + ('shape = "gather"\n    beats = 2\n' if n.startswith("g") else "")
                  for n in ("s0", "s1", "g0", "g1"))
    body = '\n    [[unit]]\n    name = "e"\n    count = 1\n    phase = "a"\n' + res
    _, r = _one(_plan(tmp_path, body))
    at = {x["resident"]: x["base"] % 16384 for x in r["regions"]}
    assert at == {"s0": 0, "s1": 1024, "g0": 8192, "g1": 8192}
    assert r["warnings"] and "share a bank window" in r["warnings"][0]


# ---- ranges on a shared master, input holes, wrapping windows -------

ONE = """
    title = "probe"
    [[unit]]
    name = "u"
    count = 1
    phase = "p"
"""


def _res(name: str, memory: str, read: str | int = 1000, extra: str = "") -> str:
    return f"""
    [[resident]]
    name = "{name}"
    unit = "u"
    bytes = 1000000
    memory = "{memory}"
    read = {read if isinstance(read, int) else repr(read)}
    {extra}
    """


def test_a_shared_master_stays_inside_every_residents_range(tmp_path):
    """``a`` (any HBM) and ``b`` (HBM[24:31]) share a master; ``b`` landed on HBM[0] with
    an sp= line there, exit 0. The master must sit where both may go."""
    body = ONE + _res("a", "HBM", extra='share = "s"') + _res("b", "HBM[24:31]",
                                                               extra='share = "s"')
    plan, r = _one(_plan(tmp_path, body))
    assert r["ok"] and {g["memory"] for g in r["regions"]} == {"HBM[24]"}
    assert connectivity(plan, r["_placement"]).splitlines()[1] == "sp=krnl_1.u0_hbm:HBM[24]"
    # ranges that do not meet cannot share one master: refused, saying why
    body = ONE + _res("a", "HBM[0:3]", extra='share = "s"') + _res("b", "HBM[24:31]",
                                                                    extra='share = "s"')
    _, r = _one(_plan(tmp_path, body, "q.toml"))
    assert not r["ok"] and "ranges that do not meet" in r["refusals"][0]


@pytest.mark.parametrize("extra_top, res, message", [
    ("", _res("a", "HBM[0]", 1000000, 'share = "s"') + _res("b", "HBM[0]", "-0.9 * 1000000",
                                                            'share = "s"'),
     "b.read: -900000.0; bytes read a token cannot be negative"),
    ("", _res("a", "HBM[0]", -1000000), "a.read: -1000000; bytes read a token cannot"),
    ("", _res("a", "HBM[0]", "-0.5"), "a.read: -0.5; bytes read a token cannot"),
    ("", _res("a", "HBM[0]", "1e308 * 10"), "a.read: inf, a finite number"),
    ("", _res("a", "HBM[0]", 1000000, 'per = "frame"\n    frames = -3'),
     "a.frames: -3; frames a token cannot be negative"),
    ("clock_mhz = 0\n", _res("a", "HBM[0]"), "clock_mhz: 0, a clock above 0 MHz"),
    ('reserve = ["HBM[40]"]\n', _res("a", "HBM[0]"),
     "'HBM[40]': the card has HBM[0:31] (32 memories), not HBM[40]"),
    ("", _res("a", "HBM[40]"), "resident a: 'HBM[40]': the card has HBM[0:31]"),
    ("", _res("a", "DDR[2:3]"), "the card has DDR[0:1] (2 memories), not DDR[2]"),
])
def test_inputs_that_inflate_the_ceiling_or_crash_are_refused(tmp_path, capsys, extra_top,
                                                              res, message):
    """A negative read gave ten times the ceiling with exit 0; a single negative
    read or frames, clock 0 and HBM[40] ended in tracebacks. Each is a plain refusal."""
    path = _plan(tmp_path, extra_top + ONE + res)
    with pytest.raises(PlanError, match=re.escape(message)):
        run(path)
    assert cli.main(["memplan", str(path)]) == 2
    assert message in capsys.readouterr().err


def test_a_unit_clock_of_zero_and_negative_cycles_are_refused(tmp_path):
    body = (ONE + _res("a", "HBM[0]")).replace('phase = "p"', 'phase = "p"\n    clock_mhz = 0')
    with pytest.raises(PlanError, match="unit u.clock_mhz: 0, a clock above 0 MHz"):
        run(_plan(tmp_path, body))
    body = (ONE + _res("a", "HBM[0]")).replace('phase = "p"',
                                               'phase = "p"\n    cycles_per_token = -5')
    with pytest.raises(PlanError, match="cycles_per_token: -5; a count cannot be negative"):
        run(_plan(tmp_path, body, "c.toml"))


def test_a_plan_with_nothing_to_bound_a_token_prints_no_ceiling(tmp_path, capsys):
    """A plan whose residents all read 0 bytes (no cycles_per_token): the ceiling is None;
    the text report formatted it as a number (TypeError traceback; JSON worked)."""
    assert cli.main(["memplan", str(_plan(tmp_path, ONE + _res("a", "HBM[0]", 0)))]) == 0
    assert "ceiling: none (nothing in the plan reads or computes a token" in \
        capsys.readouterr().out
    swept = _plan(tmp_path, ONE + _res("a", "HBM[0]", "0 * n") + "\n[sweep]\nn = [1, 2]\n",
                  "s.toml")
    assert cli.main(["memplan", str(swept)]) == 0  # the table of points
    assert "(one point in full" in capsys.readouterr().out


def test_a_bank_window_past_the_period_wraps_onto_its_first_banks(tmp_path):
    """Three 3-beat gathers take 6 KiB windows (six 1 KiB pages, card file) at
    residues 0, 6 and 12 KiB; the third runs to 18 KiB, past the 16 KiB period, so it
    covers banks 0 and 1 of the first: that region shares a window, and says so."""
    g = 'share = "s"\n    shape = "gather"\n    beats = 3'
    body = ONE + "".join(_res(n, "HBM[0]", 1000, g) for n in ("a", "b", "c"))
    _, r = _one(_plan(tmp_path, body))
    at = {x["resident"]: x["base"] % 16384 for x in r["regions"]}
    assert at["a"] == 0 and at["b"] == 6144
    assert r["ok"] and len(r["warnings"]) == 1 and "c share a bank window" in r["warnings"][0]


def test_the_docs_state_the_engine_arrays_limits_the_code_enforces():
    """docs/memplan.md said "a power of two up to 16" while
    engines.py takes 1..32 (least-loaded 1..16). The numbers come from the code."""
    from agentsparse.harness.operator.engines import MAX_ENGINES, EngineSpec

    text = " ".join((ROOT / "docs" / "memplan.md").read_text().split())
    assert f"a power of two 1..{MAX_ENGINES}, least-loaded dispatch 1..16" in text
    with pytest.raises(ValueError, match=f"a power of two 1..{MAX_ENGINES}"):
        EngineSpec(unit="u", n=MAX_ENGINES * 2, slot=1)


def test_a_refused_plan_has_no_link_lines_and_shards_round_up(tmp_path):
    """Mutants P13 (sp= lines printed for a refused plan) and P12 (shard bytes floored:
    the last byte of a resident not placed)."""
    body = ONE + _res("a", "HBM[0]").replace("bytes = 1000000", "bytes = 1e12")
    plan, r = _one(_plan(tmp_path, body))
    assert not r["ok"]
    with pytest.raises(PlanError, match="the plan was refused"):
        connectivity(plan, r["_placement"])
    body = ONE.replace("count = 1", "count = 3") + _res("a", "HBM").replace(
        "bytes = 1000000", "bytes = 1000")
    _, r = _one(_plan(tmp_path, body, "s.toml"))
    assert [g["bytes"] for g in r["regions"]] == [334, 334, 334]  # ceil(1000 / 3)


def test_a_master_width_that_is_not_a_power_of_two_is_refused(tmp_path):
    body = ONE.replace('phase = "p"', 'phase = "p"\n    width = 384') + _res("a", "HBM[0]")
    with pytest.raises(PlanError, match="width 384, a power of two"):
        run(_plan(tmp_path, body))


def test_a_window_past_the_period_meets_one_at_its_start(tmp_path):
    """Mutant MP8 (only the +period shift): the other direction of the wrap, an EXISTING
    window that runs past 16 KiB onto the start of the next period. Thirteen stream shards
    take residues 0..12 KiB (1 KiB each); a 3-beat gather (6 KiB window) then has the
    fewest clashes at 12 KiB (3: 12 KiB, and 0 and 1 KiB through the wrap; 6 at 0 and at
    6 KiB) and wraps onto 0..2 KiB; one more stream finds 0 and 1 KiB taken twice (a
    stream and the gather's wrap), 2 KiB once: it starts at 2 KiB."""
    body = ONE + _res("x", "HBM[0]", 0, 'share = "s"\n    shards = 13').replace(
        "bytes = 1000000", "bytes = 53248") + _res(
        "g", "HBM[0]", 0, 'share = "s"\n    shape = "gather"\n    beats = 3').replace(
        "bytes = 1000000", "bytes = 1000") + _res("y", "HBM[0]", 0, 'share = "s"').replace(
        "bytes = 1000000", "bytes = 1000")
    _, r = _one(_plan(tmp_path, body))
    at = {(x["resident"], x["shard"]): x["base"] % 16384 for x in r["regions"]}
    assert [at[("x", k)] for k in range(13)] == [1024 * k for k in range(13)]
    assert at[("g", 0)] == 12288 and at[("y", 0)] == 2048


BESIDE = """
    [[unit]]
    name = "e"
    count = 2
    phase = "a"
    [[resident]]
    name = "x"
    unit = "e"
    bytes = 1e6
    memory = ["HBM[3:4]"]
    read = 0
    [[resident]]
    name = "y"
    unit = "e"
    bytes = 1e6
    memory = ["HBM[3:4]"]
    read = 0
    beside = "{beside}"
    {assume}
"""
ASSUME = 'assume = "y is read once a token, 1 KiB, behind the bursts of x: +64 cycles"'


def test_a_declared_resident_shares_a_pseudo_channel_beside_another(tmp_path):
    """beside = "<resident>" with its stated latency assumption: its own master on the
    memory of that resident's master, past one master a pseudo-channel (2026-11-27: six
    small tables of a kernel beside weight streams were bound by hand after asp memplan
    refused "no memory left for a new master")."""
    from agentsparse.memplan import link
    from agentsparse.memplan.spec import PlanError

    plan, r = _one(_plan(tmp_path, BESIDE.format(beside="x", assume=ASSUME)))
    assert r["ok"], r["refusals"]
    on = {}
    for m in r["masters"]:
        on.setdefault(m["memory"], []).append(m["residents"][0])
    assert on == {"HBM[3]": ["x", "y"], "HBM[4]": ["x", "y"]}  # instance by instance
    ys = [m for m in r["masters"] if m["residents"] == ["y"]]
    assert ys and all("+64 cycles" in a for m in ys for a in m["assumed"])
    assert any("2 masters by declaration" in w for w in r["warnings"])
    ini = link.connectivity(plan, r["_placement"])
    assert ini.count(":HBM[3]") == 2 and "shares HBM[3] by declaration" in ini
    # without the declaration: one master a pseudo-channel, as before
    plain = BESIDE.format(beside="x", assume="").replace('    beside = "x"\n', "")
    _, r = _one(_plan(tmp_path, plain, "plain.toml"))
    assert not r["ok"] and "no memory left for a new master" in r["refusals"][0]
    with pytest.raises(PlanError, match="needs assume"):
        _one(_plan(tmp_path, BESIDE.format(beside="x", assume=""), "a.toml"))
    _, r = _one(_plan(tmp_path, BESIDE.format(beside="z", assume=ASSUME), "b.toml"))
    assert not r["ok"] and "beside 'z'" in r["refusals"][0]


def test_the_kernel_takes_at_most_32_hbm_masters(tmp_path):
    """The HBM subsystem has 33 ports and port 0 is the platform's: 32 kernel masters
    (2026-11-27: memplan never counted them, beside made 38 easy to reach, and v++ was the
    first to say so, minutes into a link)."""
    c = card_mod.load("u280")
    assert c.memory("HBM").kernel_ports == 32 and "port 0" in c.memory("HBM").src[
        "kernel_ports"]
    body = BESIDE.format(beside="x", assume=ASSUME).replace("count = 2", "count = 17").replace(
        'memory = ["HBM[3:4]"]', 'memory = ["HBM"]')
    _, r = _one(_plan(tmp_path, body))  # 17 instances x 2 residents: 34 masters
    assert not r["ok"] and any("34 kernel masters, the platform takes 32" in x
                               for x in r["refusals"])
    _, r = _one(_plan(tmp_path, body.replace("count = 17", "count = 16"), "ok.toml"))
    assert r["ok"], r["refusals"]
