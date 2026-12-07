"""asp floorplan apply on the synthetic TAPA-shaped top of tests/data/floorplan (gen.py:
six tasks over three SLRs, FIFO crossings of one and two SLRs up and down, an intra-SLR
FIFO, a FIFO array element, an instance name ending another's, a 64-bit scalar, an
async_mmap adapter, a crossbar, a custom-RTL task). One or more tests per rule of
docs/floorplan.md that apply carries (3, 4, 5), each reading the rewritten top and the
pre-place Tcl; the Tcl itself run in tclsh against stubbed Vivado commands (a missing
cell stops it); the floorplan checked against its inputs; nothing written on a failure;
each option of the command. Expected values come from gen.py's floorplan and the rules'
own arithmetic, written out here. The rewritten top elaborates with the helper modules
(Verilator, the stubs of gen.py)."""

import importlib.util
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from agentsparse.floorplan import FloorplanError
from agentsparse.floorplan import apply as ap
from agentsparse.floorplan import calibrate as cal
from agentsparse.floorplan import platform as pm
from agentsparse.hwtools.site import tool_path

DATA = Path(__file__).parent / "data" / "floorplan"
WORK = DATA / "tapa_work"
CONN = DATA / "link.ini"
_spec = importlib.util.spec_from_file_location("floorplan_gen", DATA / "gen.py")
gen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gen)
FP = gen.FLOORPLAN
FLOORPLAN = json.loads((DATA / "floorplan.json").read_text())
CONTROL = 0
CELL = "level0_i/ulp/toy_kernel/inst"
TCLSH = shutil.which("tclsh")


def _apply(out, fp=None, **kw):
    kw.setdefault("connectivity", CONN)
    kw.setdefault("ctrl_hs", tuple(gen.CUSTOM))
    kw.setdefault("n_slrs", gen.SLRS)
    return ap.apply(WORK, fp or FLOORPLAN, out, **kw)


@pytest.fixture(scope="module")
def applied(tmp_path_factory):
    out = tmp_path_factory.mktemp("apply") / "work"
    rep = _apply(out)
    top = (out / "hdl" / "toy_kernel.v").read_text()
    tcl = (out / "asp_floorplan" / "preplace.tcl").read_text()
    return {"out": out, "rep": rep, "top": top, "tcl": tcl}


def ports(top: str, inst: str) -> dict[str, str]:
    m = re.search(r"\n" + re.escape(inst) + r"\s*\(\n?((?:[ \t]*\.[^\n]+\n?)+?)[ \t]*\);", top)
    if m is None:  # a one-line helper instance
        m = re.search(r"\b" + re.escape(inst) + r" \((.*?)\);", top)
    assert m, inst
    return dict(re.findall(r"\.(\w+)\(([^()]*(?:\([^()]*\))?[^()]*)\)", m.group(1)))


def attr_before(top: str, inst: str) -> str:
    """The text before instance ``inst`` (its module line and attribute)."""
    i = re.search(r"(?m)^(?:.*\s)?" + re.escape(inst) + r"\s*\(", top).start()
    return top[max(0, i - 120):i]


def pins(tcl: str) -> dict[str, list[str]]:
    """Per pblock, the patterns the Tcl pins (asp_fp_pin's second argument)."""
    out: dict[str, list[str]] = {}
    cur = None
    for ln in tcl.splitlines():
        m = re.match(r"set pb \[get_pblocks -quiet (\S+)\]", ln)
        if m:
            cur = m.group(1)
            out[cur] = []
        m = re.match(r"asp_fp_pin \$pb (\S+)", ln)
        if m:
            out[cur].append(m.group(1))
    return out


def dist(p, c):
    return abs(FP[p] - FP[c])


W = gen.W


# ── rule 3: kept hierarchy, control in the control SLR, pipelined control and scalars ───


def test_rule_3_kept_hierarchy(applied):
    top = applied["top"]
    for inst in ("control_s_axi_U", "__tapa_fsm_unit", "tbl__m_axi", *gen.TASKS):
        assert 'keep_hierarchy = "yes"' in attr_before(top, inst), inst
        assert ap.has_keep(top, inst), inst
    for f, (p, c, _w) in gen.FIFOS.items():
        if dist(p, c):
            assert 'keep_hierarchy = "yes" *)\nrelay_station' in attr_before(top, W(f)), f
    # x_store_0 is instantiated before store_0, whose name ends it
    assert top.index("\nx_store_0\n(") < top.index("\nstore_0\n(")


def test_rule_3_control_block_fsm_and_crossbars_in_the_control_slr(applied):
    cells = pins(applied["tcl"])
    ctrl = cells[f"pblock_dynamic_SLR{CONTROL}"]
    for c in ("control_s_axi_U", "__tapa_fsm_unit", "axi_crossbar_2x1__src"):
        assert c in ctrl and all(c not in v for k, v in cells.items() if v is not ctrl)
    for pb, cs in cells.items():
        for i, s in FP.items():
            assert (i in cs) == (pb == f"pblock_dynamic_SLR{s}"), (i, pb)


def test_rule_3_tasks_outside_the_control_slr_go_through_local_control(applied):
    top, cells = applied["top"], pins(applied["tcl"])
    for inst, s in FP.items():
        p = ports(top, inst)
        if s == CONTROL:
            assert p["ap_start"] == f"{inst}__ap_start", inst  # the FSM's own wire
            continue
        hops = list(range(CONTROL + 1, s + 1))
        for k in ("start", "ready", "done", "idle"):
            assert p[f"ap_{k}"] == f"asp_fp_{inst}__loc_{k}", (inst, k)
        ctl = ports(top, f"asp_fp_ctl_{inst}")
        assert ctl["task_start"] == f"asp_fp_{inst}__loc_start"
        assert ctl["task_accept"] == f"asp_fp_{inst}__loc_ready"
        assert ctl["task_done"] == f"asp_fp_{inst}__loc_done"
        assert ctl["rst_n"] == f"asp_fp_rst_n_slr{s}"
        assert f"asp_fp_ctl_{inst}" in cells[f"pblock_dynamic_SLR{s}"]
        prev = f"{inst}__ap_start"
        for k, where in enumerate(hops, 1):
            st = ports(top, f"asp_fp_s{k}_{inst}")
            assert st["d"] == prev
            prev = st["q"]
            assert f"asp_fp_s{k}_{inst}" in cells[f"pblock_dynamic_SLR{where}"]
        assert ctl["fsm_start"] == prev
        assert f"asp_fp_s{len(hops) + 1}_{inst}" not in top
        prev = ctl["done_pulse"]
        for k in range(len(hops), 0, -1):
            st = ports(top, f"asp_fp_d{k}_{inst}")
            assert st["d"] == prev
            prev = st["q"]
            assert f"asp_fp_d{k}_{inst}" in cells[f"pblock_dynamic_SLR{hops[k - 1]}"]
        assert f"assign {inst}__ap_ready = {prev};" in top
        assert f"assign {inst}__ap_done = {prev};" in top
        assert f"assign {inst}__ap_idle = ~{prev};" in top
        for name, width in gen.SCALARS.get(inst, []):  # every scalar, of its own width
            wire = f"{inst}___{name}__q0"
            prev = wire
            for k, where in enumerate(hops, 1):
                st = ports(top, f"asp_fp_sc{k}_{wire}")
                assert st["d"] == prev
                prev = st["q"]
                assert f"asp_fp_reg_stage #(.WIDTH({width})) asp_fp_sc{k}_{wire}" in top
                assert f"asp_fp_sc{k}_{wire}" in cells[f"pblock_dynamic_SLR{where}"]
            assert p[name] == prev
    assert sorted(applied["rep"]["ctrl_pipelined"]) == sorted(i for i, s in FP.items()
                                                              if s != CONTROL)


def test_helper_instances_carry_their_floorplan_attributes(applied):
    top = applied["top"]
    n = 0
    for line in top.splitlines():
        if re.search(r"\basp_fp_(reg_stage #\(|rst_stage asp_fp_)", line):
            assert line.startswith('(* keep_hierarchy = "yes", dont_touch = "true" *)'), line
            n += 1
        if re.search(r"\basp_fp_ctrl_local asp_fp_", line):
            assert line.startswith('(* keep_hierarchy = "yes" *)'), line
            n += 1
    assert n == sum(len(v) for v in applied["rep"]["helper_pins"].values())
    hdl = applied["out"] / "hdl"
    assert sorted(p.name for p in hdl.glob("asp_fp_*.sv")) == [
        "asp_fp_ctrl_local.sv", "asp_fp_reg_stage.sv", "asp_fp_rst_stage.sv"]


def test_an_attribute_that_does_not_land_is_an_error(monkeypatch):
    src = (WORK / "hdl" / "toy_kernel.v").read_text()
    graph = json.loads((WORK / "graph.json").read_text())
    real = ap.add_keep
    monkeypatch.setattr(ap, "add_keep", lambda s, i, *a: s if i == "scale_1" else real(s, i, *a))
    with pytest.raises(FloorplanError, match="keep_hierarchy did not land before scale_1"):
        ap.rewrite_top(src, graph, FP, n_slrs=gen.SLRS, custom=frozenset(gen.CUSTOM),
                       ctrl_hs=tuple(gen.CUSTOM))


def test_a_detached_task_outside_the_control_slr_is_named(tmp_path):
    src = (WORK / "hdl" / "toy_kernel.v").read_text().replace(
        "  .ap_ready(scale_0__ap_ready),\n", "")
    graph = json.loads((WORK / "graph.json").read_text())
    with pytest.raises(FloorplanError, match="scale_0.*not TAPA's detached form"):
        ap.rewrite_top(src, graph, FP, n_slrs=gen.SLRS, custom=frozenset(gen.CUSTOM),
                       ctrl_hs=tuple(gen.CUSTOM))


# ── rule 4: the per-SLR reset tree, wired to every task and every FIFO ─────────────────


def relay_reset(p: int, c: int) -> int:
    lo, hi = min(p, c), max(p, c)
    return min(hi, max(lo, CONTROL + 1))  # the control SLR is the lowest here


def test_rule_4_one_reset_stage_per_slr(applied):
    top, cells = applied["top"], pins(applied["tcl"])
    for s in range(gen.SLRS):
        st = ports(top, f"asp_fp_rst_stage_slr{s}")
        feed = "ap_rst_n" if abs(s - CONTROL) <= 1 else f"asp_fp_rst_n_slr{s - 1}"
        assert st == {"clk": "ap_clk", "rst_n": feed, "stage_rst_n": f"asp_fp_rst_n_slr{s}"}
        assert f"asp_fp_rst_stage_slr{s}" in cells[f"pblock_dynamic_SLR{s}"]


def test_rule_4_task_tree_every_task_resets_from_its_own_register(applied_task):
    """--reset-tree task (on a link: one reset flop per SLR fed every task's reset
    pins, fan-out up to 39,905; 256 of 449 failing endpoints of a link on reset/set pins):
    each task has its own reset register, fed from its SLR's stage and pinned with the
    task, kept as a cell of its own but not dont_touch (phys_opt may replicate it)."""
    top, cells = applied_task["top"], pins(applied_task["tcl"])
    for inst, s in FP.items():
        assert ports(top, inst)["ap_rst_n"] == f"asp_fp_rst_n_{inst}", inst
        st = ports(top, f"asp_fp_rst_{inst}")
        assert st == {"clk": "ap_clk", "rst_n": f"asp_fp_rst_n_slr{s}",
                      "stage_rst_n": f"asp_fp_rst_n_{inst}"}, inst
        assert f"asp_fp_rst_{inst}" in cells[f"pblock_dynamic_SLR{s}"]
        assert ('\n(* keep_hierarchy = "yes" *) asp_fp_rst_stage '
                f"asp_fp_rst_{inst} (") in top
    # the SLR stage drives the task registers, the FIFOs, relays and local control only
    for s in range(gen.SLRS):
        users = re.findall(r"\.(?:rst_n|reset|rst)\(~?asp_fp_rst_n_slr" + str(s) + r"\)", top)
        tasks_here = [i for i, w in FP.items() if w == s]
        assert len(users) >= len(tasks_here)
    assert not re.search(r"\.ap_rst_n\(asp_fp_rst_n_slr", top)
    assert ports(top, "tbl__m_axi")["rst"] == "~asp_fp_rst_n_mix_0"  # its task's register
    assert set(applied_task["rep"]["raw_reset_kept"]) == {"axi_crossbar_2x1__src",
                                                          "control_s_axi_U"}


def test_rule_4_every_task_fifo_relay_and_adapter_resets_from_its_slr(applied):
    """The default tree (the linked recipe): tasks, FIFOs, relays and adapters all reset
    from their SLR's register; the kernel FSM stays on the raw reset."""
    top = applied["top"]
    for inst, s in FP.items():
        assert ports(top, inst)["ap_rst_n"] == f"asp_fp_rst_n_slr{s}", inst
    assert "asp_fp_rst_load_0" not in top and "asp_fp_rst_fsm" not in top
    for f, (p, c, _w) in gen.FIFOS.items():
        r = FP[p] if not dist(p, c) else relay_reset(FP[p], FP[c])
        assert ports(top, W(f))["reset"] == f"~asp_fp_rst_n_slr{r}", f
    assert ports(top, "tbl__m_axi")["rst"] == f"~asp_fp_rst_n_slr{FP['mix_0']}"
    assert set(applied["rep"]["raw_reset_kept"]) == {"axi_crossbar_2x1__src",
                                                     "control_s_axi_U", "__tapa_fsm_unit"}


def test_rule_4_task_tree_the_fsm_leaves_reset_with_the_control_slrs_tasks(applied_task):
    """A task in reset shows ap_ready (idle and start) without taking the job: the FSM,
    released before a task's own reset register, lost the job and hung after a second
    reset (tests/test_floorplan_function.py). It is reset through as many registers as a
    control-SLR task: its SLR's stage and one of its own."""
    top, cells = applied_task["top"], pins(applied_task["tcl"])
    assert ports(top, "__tapa_fsm_unit")["ap_rst_n"] == "asp_fp_rst_n_fsm"
    assert ports(top, "asp_fp_rst_fsm")["rst_n"] == f"asp_fp_rst_n_slr{CONTROL}"
    assert "asp_fp_rst_fsm" in cells[f"pblock_dynamic_SLR{CONTROL}"]


def test_rule_4_intra_slr_fifos_and_adapters_are_pinned(applied):
    cells = pins(applied["tcl"])
    for f, (p, c, _w) in gen.FIFOS.items():
        for pb, cs in cells.items():
            want = not dist(p, c) and pb == f"pblock_dynamic_SLR{FP[p]}"
            assert (W(f) in cs) == want, (f, pb)
    assert "tbl__m_axi" in cells[f"pblock_dynamic_SLR{FP['mix_0']}"]


@pytest.mark.parametrize("net", ["ap_rst_n", "ap_rst_n_inv"])
def test_rule_4_an_unknown_instance_on_the_raw_reset_is_refused(net):
    src = (WORK / "hdl" / "toy_kernel.v").read_text()
    planted = src.replace("\nendmodule", f"\nmystery_block\nu_mystery\n(\n  .clk(ap_clk),\n"
                          f"  .rst_n({net})\n);\nendmodule")
    graph = json.loads((WORK / "graph.json").read_text())
    kw = {"n_slrs": gen.SLRS, "custom": frozenset(gen.CUSTOM), "ctrl_hs": tuple(gen.CUSTOM)}
    with pytest.raises(FloorplanError, match="rule 4: still on the raw ap_rst_n.*u_mystery"):
        ap.rewrite_top(planted, graph, FP, **kw)
    _new, plan = ap.rewrite_top(planted, graph, FP, allow_raw_reset=("u_mystery",), **kw)
    assert "u_mystery" in plan["raw_reset_kept"]


# ── rule 5: relay stations and their stage pins ──────────────────────────────────────────


def test_rule_5_relay_levels_and_stage_pins(applied):
    top, cells = applied["top"], pins(applied["tcl"])
    for f, (p, c, _w) in gen.FIFOS.items():
        d, name = dist(p, c), W(f)
        if not d:
            assert "relay_station" not in attr_before(top, name)
            continue
        level = 1 + 2 * d
        m = re.search(r"relay_station\n#\(\n((?:  \.[A-Z_]+\([^\n]*\),?\n)+)\)\n" + name
                      + r"\n", top)
        assert m and f".LEVEL({level})" in m.group(1), f
        want = {0: FP[p], level - 1: FP[c]}
        step = 1 if FP[c] > FP[p] else -1
        for k in range(1, d):
            want[2 * k] = FP[p] + step * k  # the stage in each SLR crossed in between
        for idx in range(level):
            pat = f"{name}/inst?{idx}?.unit"
            for pb, cs in cells.items():
                assert (pat in cs) == (idx in want and pb == f"pblock_dynamic_SLR{want[idx]}"), \
                    (f, idx, pb)
    assert len(applied["rep"]["relays"]) == sum(1 for p, c, _w in gen.FIFOS.values()
                                                 if dist(p, c))


# ── the Tcl, run ─────────────────────────────────────────────────────────────────────────


def _run_tcl(tcl: str, cells: set[str], tmp_path: Path, pblocks=None, prims=()) -> \
        subprocess.CompletedProcess:
    """The pre-place Tcl in tclsh: get_cells answers from ``cells`` (glob, Tcl's string
    match), ``prims`` for the hierarchical primitive fallback; add_cells_to_pblock and
    get_pblocks stubbed."""
    pbs = pblocks if pblocks is not None else [f"pblock_dynamic_SLR{s}" for s in range(3)]
    stub = """
set CELLS {%CELLS%}
set PRIMS {%PRIMS%}
set PBS {%PBS%}
proc get_cells {args} {
    global CELLS PRIMS
    if {[lsearch $args -hierarchical] >= 0} {
        set f [lindex $args end]
        regexp {NAME =~ (\\S+)} $f -> pat
        set out {}
        foreach c $PRIMS { if {[string match $pat $c]} { lappend out $c } }
        return $out
    }
    set pat [lindex $args end]
    set out {}
    foreach c $CELLS { if {[string match $pat $c]} { lappend out $c } }
    return $out
}
proc get_pblocks {args} {
    global PBS
    set n [lindex $args end]
    if {[lsearch $PBS $n] >= 0} { return $n }
    return {}
}
proc add_cells_to_pblock {pb cs} {}
""".replace("%CELLS%", " ".join(sorted(cells))).replace("%PRIMS%", " ".join(prims)).replace(
        "%PBS%", " ".join(pbs))
    f = tmp_path / "run.tcl"
    f.write_text(stub + tcl)
    return subprocess.run([TCLSH, str(f)], capture_output=True, text=True, timeout=60)


def _all_cells(applied) -> set[str]:
    """Every cell the Tcl asks for, as Vivado would name it."""
    out = set()
    for pats in pins(applied["tcl"]).values():
        for p in pats:
            out.add(f"{CELL}/" + re.sub(r"inst\?(\d+)\?", r"inst[\1]", p))
    return out


@pytest.mark.skipif(TCLSH is None, reason="tclsh not found")
def test_the_tcl_pins_every_cell_and_says_so(applied, tmp_path):
    r = _run_tcl(applied["tcl"], _all_cells(applied), tmp_path)
    want = applied["rep"]["pins_wanted"]
    assert r.returncode == 0, r.stderr
    assert f"ASP_FLOORPLAN_DONE {want} of {want} patterns, {want} cells" in r.stdout


@pytest.mark.skipif(TCLSH is None, reason="tclsh not found")
def test_the_tcl_stops_on_any_cell_or_pblock_missing(applied, tmp_path):
    """A missing helper or relay stage was a warning and the script
    ended normally; now every kind of miss is an error."""
    cells = _all_cells(applied)
    stage = next(c for c in cells if "inst[2].unit" in c)
    for drop in (stage, f"{CELL}/asp_fp_rst_stage_slr2", f"{CELL}/{W('d')}",
                 f"{CELL}/scale_0", f"{CELL}/__tapa_fsm_unit", f"{CELL}/axi_crossbar_2x1__src"):
        r = _run_tcl(applied["tcl"], cells - {drop}, tmp_path)
        assert r.returncode != 0 and "matched no cell" in r.stderr, drop
    r = _run_tcl(applied["tcl"], cells, tmp_path, pblocks=["pblock_dynamic_SLR0",
                                                           "pblock_dynamic_SLR1"])
    assert r.returncode != 0 and "pblock pblock_dynamic_SLR2 not found" in r.stderr
    r = _run_tcl(applied["tcl"], cells | {f"{CELL}/scale_0_dup"} | {f"{CELL}/scale_0"},
                 tmp_path)
    assert r.returncode == 0  # an exact name matches one cell
    # a relay stage flattened into primitives is pinned through them
    prims = [f"{stage}/q_reg[0]", f"{stage}/q_reg[1]"]
    r = _run_tcl(applied["tcl"], cells - {stage}, tmp_path, prims=prims)
    assert r.returncode == 0, r.stderr
    assert "cells" in r.stdout.splitlines()[-1]


# ── the floorplan's identity, the cell, and nothing half written ─────────────────────────


def test_apply_refuses_a_floorplan_of_another_design_or_inputs(tmp_path):
    other = {**FLOORPLAN, "top": "other_kernel"}
    with pytest.raises(FloorplanError, match="of kernel 'other_kernel'"):
        _apply(tmp_path / "a", other)
    bad = json.loads(json.dumps(FLOORPLAN))
    bad["inputs"]["graph"]["sha256"] = "0" * 64
    with pytest.raises(FloorplanError, match="another graph"):
        _apply(tmp_path / "b", bad)
    changed = tmp_path / "link.ini"
    changed.write_text(CONN.read_text() + "sp=toy_kernel.extra:HBM[9]\n")
    with pytest.raises(FloorplanError, match="another connectivity"):
        _apply(tmp_path / "c", connectivity=changed)
    model = tmp_path / "platform.json"
    pm.save(cal.read(DATA / "cal")["platform"], model, merge_into=False)
    with pytest.raises(FloorplanError, match="records no platform"):
        _apply(tmp_path / "d", platform=model)
    with_plat = json.loads(json.dumps(FLOORPLAN))
    with_plat["inputs"]["platform"] = {"path": str(model), "sha256": ap.sha256(model)}
    rep = _apply(tmp_path / "e", with_plat, platform=model)
    assert any("platform: the one it was solved with" in n for n in rep["checked"])
    model.write_text(model.read_text().replace('"LUT": 8000', '"LUT": 7000', 1))
    with pytest.raises(FloorplanError, match="another platform"):
        _apply(tmp_path / "f", with_plat, platform=model)
    with pytest.raises(FloorplanError, match="not a floorplan of asp floorplan solve"):
        _apply(tmp_path / "g", {"slr": FP})
    for p in "abcdfg":
        assert not (tmp_path / p).exists()


def test_the_recorded_connectivity_is_checked_when_none_is_given(tmp_path):
    """Without --connectivity apply reads the cell from the connectivity the
    floorplan records, and refuses when that file changed since the solve."""
    ini = tmp_path / "link.ini"
    ini.write_text(CONN.read_text())
    fp = json.loads(json.dumps(FLOORPLAN))
    fp["inputs"]["connectivity"] = {"path": str(ini), "sha256": ap.sha256(ini)}
    rep = _apply(tmp_path / "a", fp, connectivity=None)
    assert rep["cell"] == CELL and str(ini) in rep["cell_from"]
    ini.write_text(CONN.read_text().replace("nk=toy_kernel:1:toy_kernel", "nk=toy_kernel:1:cu"))
    with pytest.raises(FloorplanError, match="changed since the solve"):
        _apply(tmp_path / "b", fp, connectivity=None)
    assert not (tmp_path / "b").exists()


def test_a_merge_into_the_platform_file_after_the_solve_is_no_change(tmp_path):
    """Apply compares what it and solve read of the platform model, so a later
    asp fit link --write-region (prohibited sites) into the same file does not refuse;
    other capacities do."""
    model = tmp_path / "platform.json"
    pm.save(cal.read(DATA / "cal")["platform"], model, merge_into=False)
    fp = json.loads(json.dumps(FLOORPLAN))
    fp["inputs"]["platform"] = {"path": str(model), "sha256": ap.sha256(model),
                                "capacity_sha256": ap.capacity_sha256(model)}
    m = pm.load(model)
    m["regions"]["SLR1"]["prohibit"] = ["SLICE_X1Y1"]
    pm.save(m, model, merge_into=False)
    assert ap.sha256(model) != fp["inputs"]["platform"]["sha256"]
    _apply(tmp_path / "a", fp, platform=model)
    m["clock_regions"]["X0Y0"]["sites"]["LUT"] -= 8
    pm.save(m, model, merge_into=False)
    with pytest.raises(FloorplanError, match="other capacities"):
        _apply(tmp_path / "b", fp, platform=model)


def test_out_inside_the_work_directory_is_refused(tmp_path):
    work = tmp_path / "work"
    shutil.copytree(WORK, work)
    with pytest.raises(FloorplanError, match="inside the work directory"):
        ap.apply(work, FLOORPLAN, work / "fp", connectivity=CONN, ctrl_hs=("mix",))
    assert sorted(p.name for p in work.iterdir()) == sorted(p.name for p in WORK.iterdir())


def test_a_hand_written_floorplan_is_said_and_recorded(tmp_path, capsys):
    fp = {"format": "agentsparse-floorplan/1", "top": "toy_kernel", "hand_written": True,
          "slr": FP}
    f = tmp_path / "fp.json"
    f.write_text(json.dumps(fp))
    from agentsparse.cli import main

    assert main(["floorplan", "apply", str(WORK), "--floorplan", str(f), "--out",
                 str(tmp_path / "w"), "--connectivity", str(CONN), "--ctrl-hs", "mix"]) == 0
    assert "  WARNING: a hand-written floorplan" in capsys.readouterr().out
    rep = json.loads((tmp_path / "w" / "asp_floorplan" / "report.json").read_text())
    assert rep["hand_written"] is True


def test_the_cell_comes_from_the_nk_line(tmp_path):
    assert ap.cu_cell(CONN, "toy_kernel") == CELL
    f = tmp_path / "x.ini"
    f.write_text("[connectivity]\nnk=toy_kernel:1\n")
    assert ap.cu_cell(f, "toy_kernel") == "level0_i/ulp/toy_kernel_1/inst"
    f.write_text("[connectivity]\nnk=toy_kernel:1:cu_a\n")
    assert ap.cu_cell(f, "toy_kernel") == "level0_i/ulp/cu_a/inst"
    f.write_text("[connectivity]\nsp=toy_kernel.src:HBM[0]\n")
    assert ap.cu_cell(f, "toy_kernel") == "level0_i/ulp/toy_kernel_1/inst"
    f.write_text("nk=toy_kernel:2:a.b\n")
    with pytest.raises(FloorplanError, match="2 compute units"):
        ap.cu_cell(f, "toy_kernel")
    with pytest.raises(FloorplanError, match="no kernel cell: give --connectivity"):
        _apply(tmp_path / "w", connectivity=None)


def test_nothing_is_left_when_apply_fails_midway(tmp_path, monkeypatch):
    """A failure after the copy left a rewritten directory without its
    Tcl. The pblocks are checked before anything is written, and the copy is built in a
    temporary directory moved into place only when complete."""
    with pytest.raises(FloorplanError, match="no pblock for SLR 1"):
        _apply(tmp_path / "a", pblocks={0: "pb0", 2: "pb2"})
    assert not (tmp_path / "a").exists()

    def boom(*a, **k):
        raise OSError("disk full")
    monkeypatch.setattr(ap.shutil, "copyfile", boom)
    with pytest.raises(OSError):
        _apply(tmp_path / "b")
    assert sorted(p.name for p in tmp_path.iterdir()) == []


def test_a_custom_rtl_task_outside_the_control_slr_needs_its_handshake_declared(tmp_path):
    with pytest.raises(FloorplanError, match="custom-RTL task module.*mix.*--ctrl-hs mix"):
        _apply(tmp_path / "w", ctrl_hs=())


def test_apply_keeps_the_original_top(applied):
    assert (applied["out"] / "asp_floorplan" / "toy_kernel.orig.v").read_text() == gen.top_v()
    assert (WORK / "hdl" / "toy_kernel.v").read_text() == gen.top_v()  # source untouched


def test_apply_refuses_a_second_rewrite_and_a_non_tapa_design(applied, tmp_path):
    with pytest.raises(FloorplanError, match="already rewritten"):
        ap.rewrite_top((applied["out"] / "hdl" / "toy_kernel.v").read_text(),
                       json.loads((WORK / "graph.json").read_text()), FP, n_slrs=3)
    (tmp_path / "rtl_design").mkdir()
    with pytest.raises(FloorplanError, match="TAPA work directories only.*Without TAPA"):
        ap.apply(tmp_path / "rtl_design", FLOORPLAN, tmp_path / "x")
    with pytest.raises(FloorplanError, match="exists"):
        _apply(applied["out"])


# ── the command's options ────────────────────────────────────────────────────────────────


def _cli(out, *extra):
    from agentsparse.cli import main

    return main(["floorplan", "apply", str(WORK), "--floorplan", str(DATA / "floorplan.json"),
                 "--out", str(out), *extra])


def test_the_cli_prints_the_next_commands_and_the_checklist(tmp_path, capsys):
    out = tmp_path / "w"
    assert _cli(out, "--connectivity", str(CONN), "--ctrl-hs", "mix") == 0
    text = capsys.readouterr().out
    relays = sum(1 for p, c, _w in gen.FIFOS.values() if dist(p, c))
    assert f"relay stations: {relays}" in text and "pack -o" in text and "--custom-rtl" in text
    assert "asp slots run --kind synth --" in text
    assert f"STEPS.PLACE_DESIGN.TCL.PRE={out.resolve() / 'asp_floorplan' / 'preplace.tcl'}" \
        in text
    assert "Before the link" in text and "Functional check" in text
    assert f"kernel cell {CELL} (the nk= line of {CONN})" in text
    assert f"set k {CELL}\n" in (out / "asp_floorplan" / "preplace.tcl").read_text()


def test_the_cli_options_reach_the_files(tmp_path, capsys):
    # --ctrl-hs is needed (mix is custom RTL in SLR2)
    assert _cli(tmp_path / "a", "--connectivity", str(CONN)) == 2
    # --cell replaces the nk= line's
    assert _cli(tmp_path / "b", "--cell", "level0_i/ulp/cu_x/inst", "--ctrl-hs", "mix") == 0
    assert "set k level0_i/ulp/cu_x/inst\n" in (tmp_path / "b" / "asp_floorplan" /
                                                 "preplace.tcl").read_text()
    # --platform: its pblock names reach the Tcl (and it is checked against the floorplan:
    # this floorplan records none, so a platform given is refused)
    model = tmp_path / "platform.json"
    m = cal.read(DATA / "cal")["platform"]
    for n, r in m["regions"].items():
        r["pblock"] = f"pb_custom_{n}"
    pm.save(m, model, merge_into=False)
    assert _cli(tmp_path / "c", "--connectivity", str(CONN), "--ctrl-hs", "mix",
                "--platform", str(model)) == 2
    fp = json.loads(json.dumps(FLOORPLAN))
    fp["inputs"]["platform"] = {"path": str(model), "sha256": ap.sha256(model)}
    fpf = tmp_path / "fp.json"
    fpf.write_text(json.dumps(fp))
    from agentsparse.cli import main

    assert main(["floorplan", "apply", str(WORK), "--floorplan", str(fpf), "--out",
                 str(tmp_path / "d"), "--connectivity", str(CONN), "--ctrl-hs", "mix",
                 "--platform", str(model)]) == 0
    tcl = (tmp_path / "d" / "asp_floorplan" / "preplace.tcl").read_text()
    assert "get_pblocks -quiet pb_custom_SLR2" in tcl and "pblock_dynamic" not in tcl
    # --allow-raw-reset reaches the rewrite
    work = tmp_path / "work"
    shutil.copytree(WORK, work)
    top = work / "hdl" / "toy_kernel.v"
    top.write_text(top.read_text().replace("\nendmodule", "\nmystery_block\nu_mystery\n(\n"
                                           "  .rst_n(ap_rst_n)\n);\nendmodule"))
    assert main(["floorplan", "apply", str(work), "--floorplan", str(DATA / "floorplan.json"),
                 "--out", str(tmp_path / "e"), "--connectivity", str(CONN), "--ctrl-hs",
                 "mix"]) == 2
    assert main(["floorplan", "apply", str(work), "--floorplan", str(DATA / "floorplan.json"),
                 "--out", str(tmp_path / "f"), "--connectivity", str(CONN), "--ctrl-hs",
                 "mix", "--allow-raw-reset", "u_mystery"]) == 0
    capsys.readouterr()


VERILATOR = tool_path("verilator")


@pytest.mark.skipif(VERILATOR is None, reason="verilator not installed")
def test_the_rewritten_top_elaborates_with_the_helpers(applied):
    """Port names of the helper instances the rewrite writes match the helper modules
    (Verilator elaborates the top over gen.py's stubs; an unknown port is an error)."""
    hdl = applied["out"] / "hdl"
    r = subprocess.run([VERILATOR, "--lint-only", "-Wno-fatal", "-Wno-WIDTH", "-Wno-MULTIDRIVEN",
                        "--top-module", "toy_kernel", str(DATA / "stubs.v"),
                        str(hdl / "toy_kernel.v"), *map(str, sorted(hdl.glob("asp_fp_*.sv")))],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0 and "%Error" not in r.stderr, r.stderr[-3000:]


# ── after tapa pack: the .xo holds the rewrite ──────────────────────────────────────────


def _xo(path: Path, files: dict[str, bytes]) -> Path:
    import zipfile

    with zipfile.ZipFile(path, "w") as z:
        for name, data in files.items():
            z.writestr(name, data)
    return path


def test_check_finds_the_rewritten_top_and_the_helpers_in_the_xo(applied, tmp_path, capsys):
    """``asp floorplan check <apply's directory> <.xo>`` finds the rewritten top and helpers."""
    from agentsparse.cli import main

    hdl = applied["out"] / "hdl"
    src = "toy_kernel/src/"
    good = {f"{src}toy_kernel.v": (hdl / "toy_kernel.v").read_bytes(),
            **{f"{src}{n}.sv": (hdl / f"{n}.sv").read_bytes()
               for n in ("asp_fp_reg_stage", "asp_fp_rst_stage", "asp_fp_ctrl_local")},
            "toy_kernel/component.xml": b"<x/>"}
    out = applied["out"]
    assert main(["floorplan", "check", str(out), str(_xo(tmp_path / "a.xo", good))]) == 0
    orig = {**good, f"{src}toy_kernel.v": gen.top_v().encode()}
    assert main(["floorplan", "check", str(out), str(_xo(tmp_path / "b.xo", orig))]) == 2
    assert "the original top, not the rewritten one" in capsys.readouterr().out
    regen = {**good, f"{src}toy_kernel.v": b"module toy_kernel(); endmodule\n"}
    assert main(["floorplan", "check", str(out), str(_xo(tmp_path / "c.xo", regen))]) == 2
    assert "a tapa synth after apply" in capsys.readouterr().out
    missing = {k: v for k, v in good.items() if "rst_stage" not in k}
    assert main(["floorplan", "check", str(out), str(_xo(tmp_path / "d.xo", missing))]) == 2
    assert "asp_fp_rst_stage.sv: not in the .xo" in capsys.readouterr().out
    # the top twice, one copy stale: every copy is compared
    twice = {**good, "other/src/toy_kernel.v": gen.top_v().encode()}
    assert main(["floorplan", "check", str(out), str(_xo(tmp_path / "f.xo", twice))]) == 2
    assert "other/src/toy_kernel.v: the original top" in capsys.readouterr().out
    # a helper present with other content: compared by content, not presence
    edited = {**good, f"{src}asp_fp_ctrl_local.sv": b"module asp_fp_ctrl_local(); endmodule\n"}
    assert main(["floorplan", "check", str(out), str(_xo(tmp_path / "g.xo", edited))]) == 2
    assert f"{src}asp_fp_ctrl_local.sv: not the file apply wrote" in capsys.readouterr().out
    (tmp_path / "e.xo").write_text("not a zip")
    assert main(["floorplan", "check", str(out), str(tmp_path / "e.xo")]) == 2
    assert main(["floorplan", "check", str(WORK), str(tmp_path / "a.xo")]) == 2


# ── the reset tree: the default is the linked recipe, byte for byte ──────────────────────

GOLDEN = DATA / "golden_slr"  # apply's output on this fixture for the linked recipe


def test_the_default_reset_tree_is_step_as_byte_for_byte(applied):
    """The next link uses the default: it must be the recipe linked and run on the card
    (one reset register per SLR for every task, the kernel FSM on the raw reset), exactly
    as `asp floorplan apply` wrote it for that link (tests/data/floorplan/golden_slr: its
    output on this fixture, with --connectivity link.ini --ctrl-hs mix)."""
    assert applied["rep"]["reset_tree"] == "slr"
    assert applied["top"] == (GOLDEN / "toy_kernel.v").read_text()
    assert applied["tcl"] == (GOLDEN / "preplace.tcl").read_text()
    assert applied["rep"]["pins_wanted"] == 52
    assert applied["rep"]["raw_reset_kept"] == ["control_s_axi_U", "axi_crossbar_2x1__src",
                                                "__tapa_fsm_unit"]
    rep = json.loads((applied["out"] / "asp_floorplan" / "report.json").read_text())
    assert rep["reset_tree"] == "slr"


@pytest.fixture(scope="module")
def applied_task(tmp_path_factory):
    out = tmp_path_factory.mktemp("apply_task") / "work"
    rep = _apply(out, reset_tree="task")
    return {"out": out, "rep": rep, "top": (out / "hdl" / "toy_kernel.v").read_text(),
            "tcl": (out / "asp_floorplan" / "preplace.tcl").read_text()}


def test_an_unknown_reset_tree_is_refused(tmp_path):
    with pytest.raises(FloorplanError, match="reset tree 'chain'"):
        _apply(tmp_path / "w", reset_tree="chain")


def test_the_cli_takes_and_prints_the_reset_tree(tmp_path, capsys):
    assert _cli(tmp_path / "a", "--connectivity", str(CONN), "--ctrl-hs", "mix") == 0
    out = capsys.readouterr().out
    loads = ap.reset_loads(json.loads((tmp_path / "a" / "asp_floorplan" / "report.json")
                                      .read_text()))
    assert "reset tree: slr (one register per SLR; instances it drives: " + ", ".join(
        f"SLR{s} {n}" for s, n in sorted(loads.items())) + ")" in out
    assert "WARNING" not in out.split("reset tree:")[1]  # a toy: far under the bound
    assert _cli(tmp_path / "b", "--connectivity", str(CONN), "--ctrl-hs", "mix",
                "--reset-tree", "task") == 0
    assert "reset tree: task" in capsys.readouterr().out
    rep = json.loads((tmp_path / "b" / "asp_floorplan" / "report.json").read_text())
    assert rep["reset_tree"] == "task" and "asp_fp_rst_load_0" in rep["helper_pins"]["0"]


@pytest.mark.skipif(VERILATOR is None, reason="verilator not installed")
def test_a_scalar_that_feeds_two_ports_is_staged_once(tmp_path):
    """An async_mmap argument's offset reaches two ports of its task (TAPA:
    <arg>_read_addr_offset and <arg>_write_addr_offset). 2026-11-27: apply staged it per
    connection, so a memory task outside the control SLR got two stage chains of one name
    and the rewritten top did not elaborate (a link without a DDR[1] master followed)."""
    work = tmp_path / "work"
    shutil.copytree(WORK, work)
    top = work / "hdl" / "toy_kernel.v"
    text = top.read_text()
    assert ".base(mix_0___base__q0)," in text
    top.write_text(text.replace(".base(mix_0___base__q0),",
                                ".base(mix_0___base__q0),\n  .base2(mix_0___base__q0),", 1))
    stubs = tmp_path / "stubs.v"
    stubs.write_text((DATA / "stubs.v").read_text().replace(
        "input [127:0] base, output [127:0] tbl", "input [127:0] base, input [127:0] base2, "
        "output [127:0] tbl"))
    out = tmp_path / "fp"
    ap.apply(work, FLOORPLAN, out, connectivity=CONN, ctrl_hs=tuple(gen.CUSTOM),
             n_slrs=gen.SLRS)
    new = (out / "hdl" / "toy_kernel.v").read_text()
    wire = "mix_0___base__q0"
    hops = list(range(CONTROL + 1, FP["mix_0"] + 1))
    for k in range(1, len(hops) + 1):
        assert new.count(f" asp_fp_sc{k}_{wire} (") == 1, k
        assert new.count(f"wire [63:0] asp_fp_{wire}_s{k};") == 1, k
    p = ports(new, "mix_0")
    assert p["base"] == p["base2"] == f"asp_fp_{wire}_s{len(hops)}"
    hdl = out / "hdl"
    r = subprocess.run([VERILATOR, "--lint-only", "-Wno-fatal", "-Wno-WIDTH", "-Wno-MULTIDRIVEN",
                        "--top-module", "toy_kernel", str(stubs), str(hdl / "toy_kernel.v"),
                        *map(str, sorted(hdl.glob("asp_fp_*.sv")))],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0 and "%Error" not in r.stderr, r.stderr[-3000:]



def test_an_slr_reset_register_of_wide_fanout_is_warned_of():
    """The skeleton of 2026-11-27: 72 tasks (and their FIFOs) on SLR0's one reset register,
    the kernel clock's worst paths starting there; --reset-tree task is offered, with its
    measured cost, not made the default."""
    plan = {"n_slrs": 2, "reset_tree": "slr", "tasks": {f"t{i}": 0 for i in range(60)}
            | {"u": 1}, "intra_fifos": {"0": ["f1", "f2"], "1": []},
            "async_mmap": {"0": ["a"], "1": []},
            "relays": [{"reset_slr": 0}, {"reset_slr": 0}, {"reset_slr": 1}]}
    assert ap.reset_loads(plan) == {0: 65, 1: 2}
    assert ap.reset_loads({**plan, "ctrl_pipelined": ["u"]}) == {0: 65, 1: 3}
    (w,) = ap.reset_warnings(plan)
    assert "SLR0's one reset register drives 65 instances" in w and "--reset-tree task" in w
    assert ap.reset_warnings({**plan, "reset_tree": "task"}) == []
    assert ap.reset_warnings(plan, limit=65) == []



@pytest.mark.skipif(VERILATOR is None, reason="verilator not installed")
def test_a_detached_task_outside_the_control_slr_has_its_start_pipelined(tmp_path):
    """TAPA's detached form (ap_done, ap_ready, ap_idle unconnected; ap_start a level the
    FSM holds from the first start): its start goes through the stages to its SLR with no
    local control block, its scalars as any task's (2026-11-27: refused before; the
    kernel's detached tasks had to stay in the control SLR)."""
    work = tmp_path / "work"
    shutil.copytree(WORK, work)
    top = work / "hdl" / "toy_kernel.v"
    text = top.read_text()
    for k in ("done", "idle", "ready"):
        assert f"  .ap_{k}(scale_0__ap_{k}),\n" in text
        text = text.replace(f"  .ap_{k}(scale_0__ap_{k}),\n", f"  .ap_{k}(),\n", 1)
    top.write_text(text)
    out = tmp_path / "fp"
    rep = ap.apply(work, FLOORPLAN, out, connectivity=CONN, ctrl_hs=tuple(gen.CUSTOM),
                   n_slrs=gen.SLRS)
    assert rep["detached_pipelined"] == ["scale_0"] and "scale_0" not in rep["ctrl_pipelined"]
    new = (out / "hdl" / "toy_kernel.v").read_text()
    hops = list(range(CONTROL + 1, FP["scale_0"] + 1))
    prev = "scale_0__ap_start"
    for k in range(1, len(hops) + 1):
        st = ports(new, f"asp_fp_s{k}_scale_0")
        assert st["d"] == prev
        prev = st["q"]
    p = ports(new, "scale_0")
    assert p["ap_start"] == prev and p["ap_done"] == "" and p["n"].startswith("asp_fp_")
    assert "asp_fp_ctl_scale_0" not in new
    hdl = out / "hdl"
    r = subprocess.run([VERILATOR, "--lint-only", "-Wno-fatal", "-Wno-WIDTH", "-Wno-MULTIDRIVEN",
                        "--top-module", "toy_kernel", str(DATA / "stubs.v"),
                        str(hdl / "toy_kernel.v"), *map(str, sorted(hdl.glob("asp_fp_*.sv")))],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0 and "%Error" not in r.stderr, r.stderr[-3000:]
