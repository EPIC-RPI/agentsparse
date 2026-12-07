"""Half-SLR slots in asp floorplan solve and apply (2026-11-28), on the synthetic platform
and six-task kernel of tests/data/floorplan (gen.py: 2 clock-region columns, so each SLR's
left half is column X0 and its right half X1).

Why: a routed link held SLR0 at 73 % of its slices on average, its right half (beside the
HBM and the platform's logic) at 90 % and its left at 57 %; whole-SLR slots cannot see that.
Here: the slot arithmetic, AutoBridge's input and result with halves, the per-slot
occupancy calibration from a link's clock regions, caps on one half, the balance search
lowering the worst slot, and apply's relay stations and pins over halves with the Tcl
that makes each half's pblock (run in tclsh against stubbed Vivado commands; the Tcl was
also run in Vivado on a routed checkpoint of the U280 shell, see docs/floorplan.md)."""

from __future__ import annotations

import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from agentsparse.floorplan import FloorplanError, solve
from agentsparse.floorplan import apply as ap
from agentsparse.floorplan import calibrate as cal
from agentsparse.floorplan import graph as gm
from agentsparse.floorplan import platform as pm

DATA = Path(__file__).parent / "data" / "floorplan"
_spec = importlib.util.spec_from_file_location("floorplan_gen", DATA / "gen.py")
gen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gen)
PER = gen.ROWS // gen.SLRS
# the apply tests' floorplan, with halves: a left-right crossing inside SLR2 (d), crossings
# of one, two and three slots
HALVES = {"load_0": "SLR0L", "scale_0": "SLR1L", "scale_1": "SLR2L", "mix_0": "SLR2R",
          "x_store_0": "SLR0L", "store_0": "SLR1R"}


def _model(part=None):
    m = cal.read(DATA / "cal", memory=pm.parse_memory(gen.MEMORY))["platform"]
    if part:
        m["part"] = part
    return m


def _graph():
    areas = pm.parse_tasks((DATA / "cal" / "floorplan_tasks.rpt").read_text())
    return gm.from_tapa(DATA / "tapa_work", areas)


def _conn():
    return gm.parse_connectivity((DATA / "link.ini").read_text())


def _region(slot: str) -> str:
    slr, half = pm.parse_slot(slot)
    x0, x1 = (0, gen.COLS - 1) if half is None else (half, half)
    return f"CR_X{x0}Y{slr * PER}_To_CR_X{x1}Y{slr * PER + PER - 1}"


def _result(slots: dict[str, str]) -> dict:
    verts = {f"TASK_VERTEX_{i}": {"category": "TASK_VERTEX", "instance": i,
                                  "floorplan_region": _region(s)} for i, s in slots.items()}
    edges = {f"FIFO_EDGE_{gen.W(f)}": {"category": "FIFO_EDGE", "instance": gen.W(f),
                                       "path": ["s"]} for f in gen.FIFOS}
    return {"floorplan_status": "SUCCEED", "floorplan_strategy": solve.HALF_LEVEL,
            "vertices": verts, "edges": edges}


# ── slots ────────────────────────────────────────────────────────────────────────────────


def test_slots_split_each_slr_at_the_middle_column():
    m = _model()
    assert pm.slot_names(m, "half") == ["SLR0L", "SLR0R", "SLR1L", "SLR1R", "SLR2L", "SLR2R"]
    halves, whole = pm.slot_totals(m, "half", "sites"), pm.slr_sites(m)
    for s in range(gen.SLRS):
        for k in pm.RESOURCES:
            assert halves[f"SLR{s}L"][k] + halves[f"SLR{s}R"][k] == whole[s][k]
    g = pm.grid(m)
    assert pm.slot_range(g, "SLR1R") == f"CLOCKREGION_X1Y{PER}:CLOCKREGION_X1Y{2 * PER - 1}"
    assert pm.slot_range(g, "SLR1") == f"CLOCKREGION_X0Y{PER}:CLOCKREGION_X1Y{2 * PER - 1}"
    assert pm.slot_distance("SLR2R", "SLR0L") == 3 and pm.slot_distance("SLR1L", "SLR1R") == 1
    assert pm.slot_path("SLR2R", "SLR0L") == ["SLR1R", "SLR0R", "SLR0L"]
    with pytest.raises(FloorplanError, match="SLR<n>L"):
        pm.parse_slot("SLR1X")


def test_autobridge_gets_the_eight_way_partition_and_hbm_halves_on_a_u280():
    cfg = solve.autobridge_config(_graph(), _model(), _conn(), slots="half")
    assert cfg["floorplan_strategy"] == "HALF_SLR_LEVEL_FLOORPLANNING"
    g = pm.grid(_model())
    pre = cfg["floorplan_pre_assignments"]
    # another part: an HBM port's task keeps its whole SLR (the solver picks the half)
    assert "TASK_VERTEX_load_0" in pre[pm.slot_range(g, "SLR0")]
    u280 = solve.autobridge_config(_graph(), _model("xcu280-fsvh2892-2L-e"), _conn(),
                                   slots="half")["floorplan_pre_assignments"]
    # HBM[0] and HBM[1]: ports 0-15 sit under SLR0's left half
    assert "TASK_VERTEX_load_0" in u280[pm.slot_range(g, "SLR0L")]
    assert "PORT_VERTEX_src_external_controller" in u280[pm.slot_range(g, "SLR0L")]
    assert "TASK_VERTEX_store_0" in u280[pm.slot_range(g, "SLR1")]  # DDR: the whole SLR


def test_the_result_gives_each_task_its_slot_and_each_fifo_its_hops():
    fp = solve.read_result(_result(HALVES), _graph(), _model(), slots="half")
    assert fp["slot"] == HALVES and fp["slots"] == "half"
    assert fp["slr"] == {i: pm.parse_slot(s)[0] for i, s in HALVES.items()}
    assert fp["grid"] == pm.grid(_model())
    assert fp["fifos"][gen.W("d")]["dist"] == 0 and fp["fifos"][gen.W("d")]["hops"] == 1
    assert fp["fifos"][gen.W("f[0]")]["hops"] == 3
    su = fp["slot_use"]
    assert set(su) == set(pm.slot_names(_model(), "half"))
    assert su["SLR2R"]["tasks"] == 1 and su["SLR0R"]["tasks"] == 0
    assert su["SLR2R"]["area"]["LUT"] == gen.TASKS["mix_0"][1]
    # FIFO wires per SLR boundary and half: a crosses 0-1 in SLR0's left half, b 0-1 and
    # 1-2 there, e (mix_0 SLR2R -> store_0 SLR1R) 1-2 in the right, f[0] and e_tail ...
    w = {f: gen.FIFOS[f][2] + 1 for f in gen.FIFOS}
    assert fp["half_boundary_wires"] == {
        "0-1L": w["a"] + w["b"], "1-2L": w["b"] + w["c"],
        "0-1R": w["f[0]"] + w["e_tail"], "1-2R": w["e"] + w["f[0]"]}
    assert fp["half_boundary_capacity"]["0-1L"] == (gen.COLS // 2) * solve.LAGUNA_WIRES_PER_CR
    assert solve.sll_warnings(fp) == []
    narrow = {**fp, "half_boundary_capacity": {k: 100 for k in fp["half_boundary_capacity"]}}
    assert any("SLR boundary 1-2, right half" in x for x in solve.sll_warnings(narrow))
    bad = _result(HALVES)
    bad["vertices"]["TASK_VERTEX_mix_0"]["floorplan_region"] = _region("SLR2")
    with pytest.raises(FloorplanError, match="fell back to SLR level"):
        solve.read_result(bad, _graph(), _model(), slots="half")


LINK4 = DATA / "link4_halves.tsv"
LINK4_PRED = {0: 57984, 1: 66744, 2: 83840}  # the kernel LUTs its floorplan predicted per SLR
LINK4_OCC = {"SLR0L": 0.567, "SLR0R": 0.904, "SLR1L": 0.361, "SLR1R": 0.494,
             "SLR2L": 0.299, "SLR2R": 0.532}  # its measured slice occupancy per half


def _slr_floorplan(pred: dict[int, int]) -> dict:
    """A whole-SLR calibration floorplan predicting ``pred`` kernel LUTs per SLR."""
    return {"use": {str(s): {"area": {"LUT": n}} for s, n in pred.items()}}


def test_the_per_half_model_is_link_4s_measured_platform_and_kernel_ratio():
    """The calibration of halves: per half, the slices the link used that hold no kernel cell
    (the static region, the HBM subsystem, the platform's logic; nothing of the kernel, so
    nothing of one design is reused for another) and the kernel's slices per LUT site. With
    the kernel LUT sites the link placed there it gives the link's own occupancy (an
    identity: the out-of-sample check is the toy link's, docs/floorplan.md). History
    (2026-11-28, reviews): a ratio on the platform model's LUT share, a multiplier on LUT
    cells, and a floor of link 4's whole non-task logic reused for every design."""
    model = _model()
    c = solve.occupancy_calibration(LINK4, _slr_floorplan(LINK4_PRED), model, "half")
    _f, acc = solve._measured(LINK4, "half")
    assert c["unit"] == "LUT sites" and c["model"] == "platform"
    for slot, occ in LINK4_OCC.items():
        k = acc[slot]["kernel_lut_sites"]
        assert abs(solve.half_occupancy(c, slot, k) - occ) < 0.001, slot
        m = c["per_slot"][slot]
        assert m["floor"] == acc[slot]["used"] - acc[slot]["kernel_slices"]  # no kernel
    # SLR1R's floor: the static region and the platform (link 4: 69k not-kernel LUT), not
    # the platform model's 405 LUT
    assert c["per_slot"]["SLR1R"]["floor"] / c["per_slot"]["SLR1R"]["sites"] > 0.3
    assert solve.half_occupancy(c, "SLR1R", 40000) > solve.half_occupancy(c, "SLR1L", 40000)
    b = solve.half_budget(c, "SLR0R", 0.95)
    assert abs(solve.half_occupancy(c, "SLR0R", b) - 0.95) < 1e-3
    assert solve.half_occupancy(c, "SLR0L", 10 ** 6) > 1.0  # not clipped: over-full shows
    with pytest.raises(FloorplanError, match="needs the platform model"):
        solve.occupancy_calibration(LINK4, _slr_floorplan(LINK4_PRED), None, "half")


def test_a_sparse_half_takes_the_pooled_ratios(tmp_path):
    """A half the link held fewer than MIN_KERNEL_LUT kernel LUT sites in takes the pooled
    slices per LUT."""
    text = LINK4.read_text().replace("X7Y8\tSLR2\tscope\tlut_bels\t42545",
                                     "X7Y8\tSLR2\tscope\tlut_bels\t100")
    f = tmp_path / "phys_regions.tsv"
    f.write_text(text)
    c = solve.occupancy_calibration(f, _slr_floorplan({0: 57984, 1: 66744, 2: 0}), _model(),
                                    "half")
    assert c["per_slot"]["SLR2R"]["slices_per_lut"] == c["slices_per_lut"]
    assert "pooled" in c["per_slot"]["SLR2R"]["how"]


def test_a_cap_on_one_half_lowers_only_its_clock_regions():
    model = _model()
    dev = solve.device_model(model)
    capped = solve.capped_device(dev, model, {"SLR1R": 0.5}, None, solve.MAX_AREA, "half")
    for k, v in dev["cr_area"].items():
        x, y = map(int, k.split(","))
        same = capped["cr_area"][k]["LUT"] == v["LUT"]
        assert same != (x == 1 and PER <= y < 2 * PER), k
    # an SLR number caps both of its halves
    both = solve.capped_device(dev, model, {1: 0.5}, None, solve.MAX_AREA, "half")
    assert both["cr_area"][f"0,{PER}"]["LUT"] < dev["cr_area"][f"0,{PER}"]["LUT"]
    with pytest.raises(FloorplanError, match="no such slot"):
        solve.capped_device(dev, model, {"SLR7L": 0.5}, None, solve.MAX_AREA, "half")
    # a cap under the platform's own share: refused, or (the balance search) no task there
    with pytest.raises(FloorplanError, match="the platform alone puts SLR1R"):
        solve.capped_device(dev, model, {"SLR1R": 0.001}, None, solve.MAX_AREA, "half")
    zero = solve.capped_device(dev, model, {"SLR1R": 0.001}, None, solve.MAX_AREA, "half",
                               floor_ok=True)
    assert zero["cr_area"][f"1,{PER}"]["LUT"] == 0


def _first_fit(model, graph, slots="half"):
    """A stand-in for AutoBridge, which packs tasks together to save wires: each task, in
    order, into the first slot (from SLR0R on) with room left in the device it is given;
    fails when one fits nowhere."""
    order = pm.slot_names(model, slots)
    order = order[1:] + order[:1]

    def run(dev):
        left = dict.fromkeys(order, 0.0)
        for cr in model["clock_regions"]:
            x, y = pm.cr_xy(cr)
            left[pm.slot_of_cr(model, cr, slots)] += dev["cr_area"][f"{x},{y}"]["LUT"]
        left = {n: v * solve.MAX_AREA for n, v in left.items()}
        where = {}
        for inst, t in sorted(graph["tasks"].items()):
            n = next((n for n in order if left[n] >= t["area"]["LUT"]), None)
            if n is None:
                raise FloorplanError("AutoBridge found no floorplan")
            left[n] -= t["area"]["LUT"]
            where[inst] = n
        return solve.read_result(_result(where), graph, model, slots=slots)
    return run


def test_the_balance_search_lowers_the_worst_slot(monkeypatch):
    """A first floorplan with a slot over the hard occupancy line is replaced by one under
    it (the synthetic platform's slots are small: the line is lowered to show it)."""
    monkeypatch.setattr(solve, "OCC_HARD", 0.6)
    model, graph = _model(), _graph()
    dev = solve.device_model(model)
    run = _first_fit(model, graph)
    calls = []

    def counted(d):
        calls.append(d)
        return run(d)

    w0 = solve.worst_slot(run(dev))
    best, runs = solve.balanced_solve(counted, dev, model, None, solve.MAX_AREA, "half")
    w = solve.worst_slot(best)
    assert runs[0]["cap"] is None and len(runs) >= 3 and len(calls) == len(runs)
    assert w[1] < w0[1] - 0.05, (w0, w, runs)  # the worst slot clearly lower
    assert {r["status"] for r in runs} <= {"SUCCEED", "FAILED"}
    assert sum(u["tasks"] > 0 for u in best["slot_use"].values()) > sum(
        u["tasks"] > 0 for u in run(dev)["slot_use"].values())  # spread over more slots


# ── the command ──────────────────────────────────────────────────────────────────────────

FAKE = '''
import json, os, sys
if "-c" in sys.argv:
    sys.exit(0)
dev, cfg, res = sys.argv[-3:]
crash = os.environ.get("FAKE_AB_CRASH_ONCE")
if crash and not os.path.exists(crash):
    open(crash, "w").close()
    sys.exit(1)  # no result: AutoBridge crashed
c = json.load(open(cfg))
json.dump(c, open(os.environ["FAKE_AB_SEEN"], "w"))
slots = json.loads(os.environ["FAKE_AB_SLOTS"])
per = json.load(open(dev))["rows_per_slr"]
for v in c["vertices"].values():
    if v["category"] == "TASK_VERTEX":
        s = slots[v["instance"]]
        slr, half = int(s[3]), "LR".index(s[4])
        v["floorplan_region"] = f"CR_X{half}Y{slr * per}_To_CR_X{half}Y{slr * per + per - 1}"
for e in c["edges"].values():
    e["path"] = ["slot"]
c["floorplan_status"] = "SUCCEED"
json.dump(c, open(res, "w"))
detail = os.path.join(os.path.dirname(res), "autobridge-detail.log")
print("Running details logged to " + detail)
with open(detail, "w") as f:
    if os.environ.get("FAKE_AB_RAISE") == "raise":
        f.write("The specified max_area_limit is less than the actual usage of the design: "
                "0.64. Adjust max_area_limit to 0.74\\n")
    if os.environ.get("FAKE_AB_RAISE") == "fallback":
        f.write("[INFO:__init__:147] Use four-way partition because eight-way partition "
                "failed or there are too many vertices (112)\\n")
'''


def test_solve_with_halves_reports_every_slot_and_balances(tmp_path, monkeypatch, capsys):
    from agentsparse.cli import main

    script = tmp_path / "fake_ab.py"
    script.write_text(FAKE)
    exe = tmp_path / "fake_python"
    exe.write_text(f"#!/bin/sh\nexec {sys.executable} {script} \"$@\"\n")
    exe.chmod(0o755)
    monkeypatch.setenv("FAKE_AB_SEEN", str(tmp_path / "seen.json"))
    monkeypatch.setenv("FAKE_AB_SLOTS", json.dumps(HALVES))
    model = tmp_path / "platform.json"
    cal.write(cal.read(DATA / "cal", memory=pm.parse_memory(gen.MEMORY)), tmp_path, model)
    out = tmp_path / "fp"
    rc = main(["floorplan", "solve", "--platform", str(model), "--tapa",
               str(DATA / "tapa_work"), "--areas", str(tmp_path / "tasks.json"),
               "--connectivity", str(DATA / "link.ini"), "--out", str(out), "--autobridge",
               str(exe), "--slots", "half"])
    text = capsys.readouterr().out
    assert rc == 0, text
    fp = json.loads((out / "floorplan.json").read_text())
    assert fp["slot"] == HALVES and fp["balance"][0]["cap"] is None
    seen = json.loads((tmp_path / "seen.json").read_text())
    assert seen["floorplan_strategy"] == "HALF_SLR_LEVEL_FLOORPLANNING"
    assert seen["min_area_limit"] == seen["max_area_limit"]  # one ILP a balance step
    for n in pm.slot_names(pm.load(model), "half"):
        assert re.search(rf"^  {n}\s+\d+ tasks", text, re.M), n
    # each balance run in its own work directory (AutoBridge's detailed log is per minute)
    assert seen["work_dir"] == str((out / "runs" / str(len(fp["balance"]))).resolve())
    assert "worst slot: " in text and "between slots: " in text
    assert (out / "autobridge-result.json").is_file()
    rc = main(["floorplan", "solve", "--platform", str(model), "--tapa",
               str(DATA / "tapa_work"), "--areas", str(tmp_path / "tasks.json"),
               "--connectivity", str(DATA / "link.ini"), "--out", str(tmp_path / "nb"),
               "--autobridge", str(exe), "--slots", "half", "--no-balance",
               "--max-occupancy", "SLR2R=0.9"])
    assert rc == 0
    nb = json.loads((tmp_path / "nb" / "floorplan.json").read_text())
    assert "balance" not in nb and nb["max_occupancy"] == {"SLR2R": 0.9}
    # capped: the area limit is in the device (capacities x --max-area) and AutoBridge runs
    # at 1.0, so it cannot raise its limit past a cap; when it must, the solve fails
    seen = json.loads((tmp_path / "seen.json").read_text())
    assert seen["max_area_limit"] == 1.0
    assert abs(seen["min_area_limit"] - solve.MIN_AREA / solve.MAX_AREA) < 1e-9
    dev = json.loads((tmp_path / "nb" / "autobridge-device.json").read_text())
    full = solve.device_model(pm.load(model))
    assert dev["cr_area"]["0,0"]["FF"] == int(full["cr_area"]["0,0"]["FF"] * solve.MAX_AREA)
    # what breaks a cap is in AutoBridge's detailed log: a raised limit, or (halves) the
    # eight-way partition's fallback
    for how, why in (("raise", "had to raise its area limit"),
                     ("fallback", "eight-way partition failed")):
        monkeypatch.setenv("FAKE_AB_RAISE", how)
        capsys.readouterr()
        rc = main(["floorplan", "solve", "--platform", str(model), "--tapa",
                   str(DATA / "tapa_work"), "--areas", str(tmp_path / "tasks.json"),
                   "--connectivity", str(DATA / "link.ini"), "--out", str(tmp_path / how),
                   "--autobridge", str(exe), "--slots", "half", "--no-balance",
                   "--max-occupancy", "SLR2R=0.9"])
        text = capsys.readouterr().out
        assert rc == 2 and "do not fit under the caps" in text and why in text, text
        assert not (tmp_path / how / "floorplan.json").exists()
    assert solve.cap_breaches("x eight-way partition failed y", "slr") is None
    # uncapped, a fallback is no failure but a warning
    monkeypatch.setenv("FAKE_AB_RAISE", "fallback")
    capsys.readouterr()
    rc = main(["floorplan", "solve", "--platform", str(model), "--tapa",
               str(DATA / "tapa_work"), "--areas", str(tmp_path / "tasks.json"),
               "--connectivity", str(DATA / "link.ini"), "--out", str(tmp_path / "free"),
               "--autobridge", str(exe), "--slots", "half", "--no-balance"])
    text = capsys.readouterr().out
    assert rc == 0 and "WARNING AutoBridge's eight-way partition failed" in text, text
    monkeypatch.delenv("FAKE_AB_RAISE")
    # a run that crashes with no result keeps its own directory: the next is runs/2
    monkeypatch.setenv("FAKE_AB_CRASH_ONCE", str(tmp_path / "crashed"))
    rc = main(["floorplan", "solve", "--platform", str(model), "--tapa",
               str(DATA / "tapa_work"), "--areas", str(tmp_path / "tasks.json"),
               "--connectivity", str(DATA / "link.ini"), "--out", str(tmp_path / "crash"),
               "--autobridge", str(exe), "--slots", "half"])
    assert rc == 0, capsys.readouterr().out
    assert not (tmp_path / "crash" / "runs" / "1" / "autobridge-result.json").exists()
    assert (tmp_path / "crash" / "runs" / "2" / "autobridge-result.json").is_file()
    monkeypatch.delenv("FAKE_AB_CRASH_ONCE")
    # with a calibration of halves (link 4's, on a whole-SLR floorplan): every half and
    # every SLR has a predicted occupancy
    calfp = tmp_path / "calfp.json"
    calfp.write_text(json.dumps(_slr_floorplan(LINK4_PRED)))
    rc = main(["floorplan", "solve", "--platform", str(model), "--tapa",
               str(DATA / "tapa_work"), "--areas", str(tmp_path / "tasks.json"),
               "--connectivity", str(DATA / "link.ini"), "--out", str(tmp_path / "cal"),
               "--autobridge", str(exe), "--slots", "half", "--occupancy-from", str(LINK4),
               "--calibration-floorplan", str(calfp)])
    assert rc == 0, capsys.readouterr().out
    cf = json.loads((tmp_path / "cal" / "floorplan.json").read_text())
    assert all(u["occupancy"] is not None for u in cf["slot_use"].values())
    assert all(u["occupancy"] is not None for u in cf["use"].values())
    assert cf["occupancy_calibration"]["model"] == "platform"


# ── apply ────────────────────────────────────────────────────────────────────────────────


def _half_fp():
    fp = json.loads((DATA / "floorplan.json").read_text())
    fp.update(slots="half", slot=dict(HALVES), grid=pm.grid(_model()))
    return fp


@pytest.fixture(scope="module")
def applied(tmp_path_factory):
    out = tmp_path_factory.mktemp("apply") / "work"
    rep = ap.apply(DATA / "tapa_work", _half_fp(), out, connectivity=DATA / "link.ini",
                   ctrl_hs=tuple(gen.CUSTOM), n_slrs=gen.SLRS)
    return {"rep": rep, "tcl": (out / "asp_floorplan" / "preplace.tcl").read_text(),
            "top": (out / "hdl" / "toy_kernel.v").read_text()}


def test_a_left_right_crossing_is_a_relay_station_and_stages_pin_by_slot(applied):
    relays = {r["fifo"]: r for r in applied["rep"]["relays"]}
    d = relays[gen.W("d")]  # scale_1 (SLR2L) -> mix_0 (SLR2R): one slot, inside SLR2
    assert d["dist"] == 1 and d["level"] == 3
    assert [tuple(p) for p in d["pins"]] == [(0, "SLR2L"), (2, "SLR2R")]
    assert d["reset_slr"] == 2
    f = relays[gen.W("f[0]")]  # mix_0 (SLR2R) -> x_store_0 (SLR0L): three slots
    assert f["level"] == 7
    assert [tuple(p) for p in f["pins"]] == [(0, "SLR2R"), (2, "SLR1R"), (4, "SLR0R"),
                                             (6, "SLR0L")]
    assert "relay_station" in applied["top"] and ".LEVEL(3)" in applied["top"]
    assert applied["rep"]["slots"] == "half"
    assert applied["rep"]["task_slot"] == HALVES


def test_the_tcl_makes_each_used_half_and_pins_into_it(applied):
    tcl = applied["tcl"]
    assert "proc asp_fp_slot" in tcl
    made = re.findall(r"^asp_fp_slot (\S+) (\S+) (\d+) (\d+) (\d+) (\d+)$", tcl, re.M)
    assert ("asp_fp_SLR2R", "pblock_dynamic_SLR2", "1", "1", str(2 * PER),
            str(3 * PER - 1)) in made
    assert ("asp_fp_SLR0L", "pblock_dynamic_SLR0", "0", "0", "0", str(PER - 1)) in made
    blocks: dict[str, list[str]] = {}
    cur = None
    for ln in tcl.splitlines():
        m = re.match(r"set pb \[get_pblocks -quiet (\S+)\]", ln)
        if m:
            cur = m.group(1)
            blocks[cur] = []
        m = re.match(r"asp_fp_pin \$pb (\S+)", ln)
        if m:
            blocks[cur].append(m.group(1))
    assert "mix_0" in blocks["asp_fp_SLR2R"] and "scale_1" in blocks["asp_fp_SLR2L"]
    assert "asp_fp_rst_stage_slr2" in blocks["pblock_dynamic_SLR2"]  # helpers: the SLR
    assert "control_s_axi_U" in blocks["pblock_dynamic_SLR0"]
    assert f"{gen.W('d')}/inst?2?.unit" in blocks["asp_fp_SLR2R"]
    # a task's own local control goes with it to its half; the SLR's stages stay
    assert "asp_fp_ctl_mix_0" in blocks["asp_fp_SLR2R"]
    assert "asp_fp_ctl_store_0" in blocks["asp_fp_SLR1R"]
    assert not any(p.startswith("asp_fp_ctl_") for p in blocks["pblock_dynamic_SLR2"])


TCLSH = shutil.which("tclsh")


@pytest.mark.skipif(TCLSH is None, reason="tclsh not found")
def test_the_slot_proc_takes_only_the_parents_sites_in_the_half(tmp_path):
    """asp_fp_slot against stubbed Vivado commands: the child gets exactly the parent's own
    sites (get_sites -of_objects) in the half's clock regions, as one range per site type,
    column and run of rows; a site type with underscores keeps its name; a range Vivado
    refuses is left out, said; no site of the parent there is an error. 2026-11-28 in
    Vivado on a routed U280 checkpoint: a clock-region range took every site of its regions,
    420 to 960 slices a half more than the parent (the dynamic region) holds."""
    stub = r"""
set ADDED {}
proc get_pblocks {args} { return [lindex $args end] }
proc create_pblock {n} { return $n }
proc set_property {args} {}
proc get_property {p pb} { return {CLOCKREGION_X5Y0:CLOCKREGION_X5Y3 LAGUNA_X16Y0:LAGUNA_X19Y119} }
proc get_sites {args} {
  set f [lindex $args [expr {[lsearch $args -filter] + 1}]]
  if {[string match "SITE_TYPE == LAGUNA*" $f]} {
    # the Laguna of a clock region the parent covers by a CLOCKREGION range
    if {[string match "*X5Y3" $f]} { return {LAGUNA_X20Y116 LAGUNA_X20Y117} }
    return {}
  }
  if {[lsearch $args -range] >= 0} {
    if {[string match "*X4Y0*" $f]} { return {LAGUNA_X16Y0 LAGUNA_X16Y1 LAGUNA_X17Y0} }
    return {}
  }
  if {[string match "*X4Y0*" $f]} {
    return {SLICE_X120Y0 SLICE_X120Y1 SLICE_X120Y2 SLICE_X120Y5 SLICE_X121Y0
            BUFG_GT_SYNC_X1Y0 BUFG_GT_SYNC_X1Y1 CONFIG_SITE_X0Y2 RAMB36_X8Y3}
  }
  return {}
}
proc resize_pblock {pb a r} {
  global ADDED
  if {[string match CONFIG* $r]} { error "pblock resize has invalid range $r" }
  lappend ADDED $r
}
"""
    tcl = stub + ap.SLOT_PROC + """
asp_fp_slot asp_fp_SLR0R pblock_dynamic_SLR0 4 7 0 3
puts "ADDED $ADDED"
if {[catch {asp_fp_slot asp_fp_SLR5R pblock_dynamic_SLR5 4 7 20 23} e]} { puts "ERR $e" }
"""
    f = tmp_path / "slot.tcl"
    f.write_text(tcl)
    r = subprocess.run([TCLSH, str(f)], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    added = r.stdout.split("ADDED ", 1)[1].splitlines()[0].split()
    assert sorted(added) == sorted([
        "BUFG_GT_SYNC_X1Y0:BUFG_GT_SYNC_X1Y1", "RAMB36_X8Y3:RAMB36_X8Y3",
        "SLICE_X120Y0:SLICE_X120Y2", "SLICE_X120Y5:SLICE_X120Y5", "SLICE_X121Y0:SLICE_X121Y0",
        # the parent's LAGUNA ranges, which get_sites -of_objects does not return, and the
        # Laguna of a clock region it covers by a CLOCKREGION range (X5Y3 here)
        "LAGUNA_X16Y0:LAGUNA_X16Y1", "LAGUNA_X17Y0:LAGUNA_X17Y0",
        "LAGUNA_X20Y116:LAGUNA_X20Y117"])
    assert not any(a.startswith("CLOCKREGION") for a in added)  # never a whole region
    assert "range CONFIG_SITE_X0Y2:CONFIG_SITE_X0Y2 of pblock_dynamic_SLR0 left out" in r.stdout
    assert "ASP_FLOORPLAN_SLOT asp_fp_SLR0R: 8 ranges, 14 sites of pblock_dynamic_SLR0" in r.stdout
    assert "ERR asp floorplan: slot asp_fp_SLR5R holds none of pblock_dynamic_SLR5's sites" \
        in r.stdout


def test_apply_refuses_slots_that_disagree_with_the_slrs(tmp_path):
    fp = _half_fp()
    fp["slot"]["mix_0"] = "SLR1R"
    with pytest.raises(FloorplanError, match="slots and SLRs disagree for mix_0"):
        ap.apply(DATA / "tapa_work", fp, tmp_path / "w", connectivity=DATA / "link.ini",
                 ctrl_hs=tuple(gen.CUSTOM), n_slrs=gen.SLRS)
    fp = _half_fp()
    del fp["grid"]
    with pytest.raises(FloorplanError, match="without its grid"):
        ap.apply(DATA / "tapa_work", fp, tmp_path / "w2", connectivity=DATA / "link.ini",
                 ctrl_hs=tuple(gen.CUSTOM), n_slrs=gen.SLRS)


def test_occupancy_outranks_crossings_and_crossings_then_decide():
    """2026-11-28: a crossing target set in nominal units (35 %) drove the balance to keep
    floorplans with SLR0 at 97-99 % to save wires. Now a slot over OCC_HARD loses to any
    without one; among those, the lower worst crossing share wins, then the lower worst
    slot."""
    def fp(occ, wires):
        return {"slot_use": {"SLR0L": {"occupancy": occ}},
                "half_boundary_wires": {"0-1R": wires}, "half_boundary_capacity": {"0-1R": 1000}}
    assert solve._better(fp(0.80, 1150), fp(0.90, 300))  # occupancy first
    assert solve._better(fp(0.80, 400), fp(0.60, 700))   # then crossings
    assert solve._better(fp(0.60, 400), fp(0.80, 400))   # then the worst slot

def test_each_task_vertex_carries_its_own_area_to_autobridge():
    """AutoBridge keys a vertex's area by its "module" (main.get_area_section: module ->
    area), so every instance of a module took the last one's area: lanes zeroed in an
    edited copy of the areas made all 22 free to the solver, which packed them into a half
    then reported at 100 %. Each vertex's module is now its instance."""
    g = _graph()
    g["tasks"]["scale_1"]["area"]["LUT"] = 1
    cfg = solve.autobridge_config(g, _model(), _conn(), slots="half")
    tv = {k: v for k, v in cfg["vertices"].items() if v["category"] == "TASK_VERTEX"}
    by_module = {v["module"]: v["area"] for v in tv.values()}  # what AutoBridge reads
    assert len(by_module) == len(tv)
    for v in tv.values():
        assert by_module[v["module"]] == g["tasks"][v["instance"]]["area"]
    assert tv["TASK_VERTEX_scale_1"]["task_module"] == "scale"


def test_the_balance_never_keeps_an_over_full_half_for_its_crossings():
    """Row d of the table (2026-11-28): the kept floorplan had SLR0L at 104 % (the
    clip made it 100 %) and crossings at 80 %, over a capped one at 78 % with crossings at
    104 %. A slot over 100 % now loses to any that fits; between two that fit, the score
    weighs both targets."""
    def fp(occ, sll):
        return {"slot_use": {"SLR0L": {"occupancy": occ}},
                "half_boundary_wires": {"0-1R": int(sll * 1000)},
                "half_boundary_capacity": {"0-1R": 1000}}
    over, capped = fp(1.04, 0.80), fp(0.78, 1.04)
    assert solve.over_full(over) and not solve.over_full(capped)
    assert solve._better(capped, over) and not solve._better(over, capped)
    assert solve.balance_score(fp(0.80, 0.30)) == (0, 0.3, 0.8)
    assert solve.balance_score(fp(0.90, 0.30))[0] == 1  # over OCC_HARD


def test_a_failed_first_solve_does_not_end_the_balance():
    """Row b: AutoBridge's eight-way partition failed on the first, uncapped solve, which
    ended the whole balance with no floorplan; the search now goes on from 1.0."""
    model, graph = _model(), _graph()
    run = _first_fit(model, graph)
    calls = []

    def first_fails(dev):
        calls.append(dev)
        if len(calls) == 1:
            raise FloorplanError("the tasks do not fit under the caps: eight-way failed")
        return run(dev)

    best, runs = solve.balanced_solve(first_fails, solve.device_model(model), model, None,
                                      solve.MAX_AREA, "half")
    assert runs[0]["status"] == "FAILED" and any(r["status"] == "SUCCEED" for r in runs)
    assert best["slot_use"]
    with pytest.raises(FloorplanError, match="failed at every cap"):
        solve.balanced_solve(lambda d: (_ for _ in ()).throw(FloorplanError("no")),
                             solve.device_model(model), model, None, solve.MAX_AREA, "half")


# ── one quantity for caps and report; whole-SLR caps; determinism; pins (2026-11-28) ─────


def _charging(model, cfg, slots="half"):
    """A stand-in for AutoBridge that charges each vertex its config area (tasks and, in
    half mode, the design's own FIFOs and adapters) against the device it is given, as
    AutoBridge does: first fit, from SLR0R on."""
    order = pm.slot_names(model, slots)
    order = order[1:] + order[:1]
    areas = {v["instance"]: v["area"]["LUT"] for v in cfg["vertices"].values()
             if v["category"] == "TASK_VERTEX"}

    def run(dev):
        left = dict.fromkeys(order, 0.0)
        for cr in model["clock_regions"]:
            x, y = pm.cr_xy(cr)
            left[pm.slot_of_cr(model, cr, slots)] += dev["cr_area"][f"{x},{y}"]["LUT"]
        where = {}
        for inst, lut in sorted(areas.items()):
            n = next((n for n in order if left[n] >= lut), None)
            if n is None:
                raise FloorplanError("AutoBridge found no floorplan")
            left[n] -= lut
            where[inst] = n
        return where
    return run


def test_a_cap_and_the_reported_occupancy_are_one_quantity():
    """AutoBridge charged each FIFO's area to its consumer while the report counted tasks
    on a floor that already held link 4's FIFOs (2026-11-28): caps charged twice,
    the report missing the design's own FIFOs. In half mode the FIFOs go to AutoBridge at
    depth 0 and the design's non-task logic rides in its consumer's vertex area, so what a
    cap admits is what the report counts."""
    model, g = _model(), _graph()
    non = solve.nontask_lut(g)
    assert non["mix_0"] == sum(solve.fifo_lut(w + 1, 2) for _f, (p, c, w) in gen.FIFOS.items()
                               if c == "mix_0") + solve.ADAPTER_LUT["ro"]
    cfg = solve.autobridge_config(g, model, _conn(), slots="half", nontask=non)
    assert all(e["depth"] == 0 for e in cfg["edges"].values() if e["category"] == "FIFO_EDGE")
    for v in cfg["vertices"].values():
        if v["category"] == "TASK_VERTEX":
            assert v["area"]["LUT"] == g["tasks"][v["instance"]]["area"]["LUT"] + non[v["instance"]]
    c = solve.occupancy_calibration(LINK4, _slr_floorplan(LINK4_PRED), model, "half")
    cap = 0.55
    dev = solve.capped_device(solve.scaled_device(solve.device_model(model), 1.0), model,
                              {n: cap for n in pm.slot_names(model, "half")}, c, 1.0, "half",
                              floor_ok=True)
    where = _charging(model, cfg)(dev)
    for n in pm.slot_names(model, "half"):
        k = sum(g["tasks"][i]["area"]["LUT"] + non[i] for i, s in where.items() if s == n)
        if k:
            assert solve.half_occupancy(c, n, k) <= cap + 1e-3, n
    # the solver's own config (whole-SLR mode) keeps AutoBridge's FIFO areas: unchanged
    slr = solve.autobridge_config(g, model, _conn())
    assert any(e["depth"] for e in slr["edges"].values() if e["category"] == "FIFO_EDGE")


def test_an_slr_cap_holds_in_every_balance_solve():
    """--max-occupancy 0=0.3 was keyed by the number 0, which the balance's per-slot caps
    missed: only its first solve held it (2026-11-28)."""
    model, graph = _model(), _graph()
    seen = []
    run = _first_fit(model, graph)

    def rec(dev):
        seen.append(dev)
        return run(dev)

    dev = solve.device_model(model)
    solve.balanced_solve(rec, dev, model, None, solve.MAX_AREA, "half", caps={0: 0.3})
    want = solve.capped_device(dev, model, {0: 0.3}, None, solve.MAX_AREA, "half",
                               floor_ok=True)
    slr0 = [k for k in dev["cr_area"] if int(k.split(",")[1]) < PER]
    assert len(seen) > 1
    for d in seen:
        assert all(d["cr_area"][k]["LUT"] <= want["cr_area"][k]["LUT"] for k in slr0)


def test_the_balance_gives_the_same_floorplan_twice():
    model, graph = _model(), _graph()
    dev = solve.device_model(model)
    a = solve.balanced_solve(_first_fit(model, graph), dev, model, None, solve.MAX_AREA,
                             "half")
    b = solve.balanced_solve(_first_fit(model, graph), dev, model, None, solve.MAX_AREA,
                             "half")
    assert a[0]["slot"] == b[0]["slot"] and a[1] == b[1]


def test_pins_parse_and_refuse():
    model, g = _model(), _graph()
    pins = solve.parse_pins(["pair:scale_*=SLR1|SLR2", "x_store_0=SLR2L"], g, model, "half")
    assert pins == [{"name": "pair", "tasks": ["scale_0", "scale_1"], "slots": ["SLR1", "SLR2"]},
                    {"name": "x_store_0", "tasks": ["x_store_0"], "slots": ["SLR2L"]}]
    for bad, why in ((["nope_*=SLR1"], "matches no task"), (["scale_0=SLR9"], "is not one of"),
                     (["scale_0=SLR1", "scale_0=SLR2"], "pinned by"), (["scale_0"], "TASKS=SLOTS")):
        with pytest.raises(FloorplanError, match=why):
            solve.parse_pins(bad, g, model, "half")
    with pytest.raises(FloorplanError, match="halves need --slots half"):
        solve.parse_pins(["scale_0=SLR1L"], g, model, "slr")
    # a half of a --whole-slr SLR, alone or in a set: refused for that reason (until
    # 2026-11-28: alone it was refused as "0 LUT", in a set silently widened to the SLR)
    for bad in ("scale_0=SLR0L", "scale_0=SLR0L|SLR1"):
        with pytest.raises(FloorplanError, match="--whole-slr 0 keeps one slot"):
            solve.parse_pins([bad], g, model, "half", {0})
    assert solve.parse_pins(["scale_0=SLR0|SLR1L"], g, model, "half", {0})[0]["slots"] == [
        "SLR0", "SLR1L"]
    # a task with a memory port is fixed by rule 2
    with pytest.raises(FloorplanError, match="has a memory port"):
        solve.autobridge_config(g, model, _conn(), slots="half",
                                pins=solve.parse_pins(["load_0=SLR2"], g, model, "half"))
    # the fixed set alone overfills its slot: refused by name
    with pytest.raises(FloorplanError, match="the tasks fixed to SLR2L alone need"):
        solve.check_pins(solve.parse_pins(["all:scale_*,x_store_0=SLR2L"], g, model,
                                          "half"), g, model, _conn(), "half", {"SLR2L": 0.01},
                         solve.occupancy_calibration(LINK4, _slr_floorplan(LINK4_PRED), model,
                                                     "half"), solve.MAX_AREA, solve.nontask_lut(g))
    cfg = solve.autobridge_config(g, model, _conn(), slots="half", pins=pins)
    grid = pm.grid(model)
    assert "TASK_VERTEX_x_store_0" in cfg["floorplan_pre_assignments"][
        pm.slot_range(grid, "SLR2L")]
    assert cfg["asp_allowed_slots"]["TASK_VERTEX_scale_0"] == [[1, -1], [2, -1]]


AB = solve.autobridge_python()
AB_OK = bool(AB) and Path(AB).is_file() and subprocess.run(
    [AB, "-I", "-c", "import autobridge.main, mip"], capture_output=True).returncode == 0


@pytest.mark.skipif(not AB_OK, reason="AutoBridge environment not found (the site's "
                    "autobridge_python or $ASP_AUTOBRIDGE_PYTHON): the solve is not run")
def test_a_real_half_solve_keeps_pins_and_sets_and_repeats(tmp_path):
    """With AutoBridge and CBC: a task pinned to a half lands there, tasks pinned to a set
    of SLRs land in one of them (our driver's constraint), and the same solve twice gives
    the same floorplan."""
    model_file = tmp_path / "platform.json"
    files = cal.write(cal.read(DATA / "cal", memory=pm.parse_memory(gen.MEMORY)), tmp_path,
                      model_file)
    got = []
    for k in range(2):
        out = tmp_path / f"s{k}"
        cmd = [sys.executable, "-m", "agentsparse.cli", "floorplan", "solve", "--platform",
               str(model_file), "--tapa", str(DATA / "tapa_work"), "--areas",
               str(files["tasks"]), "--connectivity", str(DATA / "link.ini"), "--out",
               str(out), "--search-s", "60", "--slots", "half", "--no-balance",
               # the synthetic halves are small for the design's own adapters and FIFOs
               "--max-area", "0.95", "--min-area", "0.9",
               "--pin", "pair:scale_0=SLR1|SLR2", "--pin", "x_store_0=SLR2R",
               # a set with no symmetry: swapping the SLR bits (SLR = 2 y1 + y2) or the
               # halves maps it onto {SLR1L, SLR2R}, disjoint (until 2026-11-28: the set
               # SLR1|SLR2 maps onto itself)
               "--pin", "odd:scale_1=SLR2L|SLR1R"]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=900,
                           env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve()
                                                                .parents[1])})
        assert r.returncode == 0, r.stdout + r.stderr
        fp = json.loads((out / "floorplan.json").read_text())
        assert fp["slot"]["x_store_0"] == "SLR2R"
        assert fp["slr"]["scale_0"] in (1, 2)
        assert fp["slot"]["scale_1"] in ("SLR2L", "SLR1R")
        assert [p["name"] for p in fp["pins"]] == ["pair", "x_store_0", "odd"]
        got.append(fp["slot"])
    assert got[0] == got[1]


def test_the_widest_crossing_at_one_task_is_reported_and_warned_of():
    """An aggregate share did not separate link 4 (met, 29 % of SLR0|1 in FIFO wires) from the
    toy link (failed, 30 %); the bundle at one task end did (462 against 772 to 1,321). Each
    crossing FIFO counts at both its ends; with halves, in its producer's half."""
    g = _graph()
    fp = solve.read_result(_result(HALVES), g, _model(), slots="half")
    w = {f: gen.FIFOS[f][2] + 1 for f in gen.FIFOS}
    b = dict((t, n) for t, n in fp["bundles"]["1-2R"])
    # mix_0 (SLR2R) sends e to store_0 (SLR1R) and f[0] to x_store_0 (SLR0L), both in SLR2R
    assert b["mix_0"] == w["e"] + w["f[0]"] and b["store_0"] == w["e"]
    assert solve.bundle_warnings(fp) == []  # 64-bit streams
    wide = {**fp, "bundles": {"1-2R": [["mix_0", 900], ["store_0", 300]]}}
    (msg,) = solve.bundle_warnings(wide)
    assert "mix_0 900" in msg and "provisional limit 600" in msg
    pin = {"name": "grp", "tasks": ["mix_0", "store_0"], "slots": ["SLR2R"]}
    narrow = {**fp, "bundles": {"1-2R": [["mix_0", 1500], ["store_0", 900]]}}
    assert any("--pin grp: 2,400 FIFO wires" in m for m in solve.bundle_warnings(narrow, [pin]))
    # on a U280 a half offers the Laguna columns the kernel can use (links A and B): 6 under a
    # left half, 3 under a right one, 1,440 wires each
    u280 = solve.half_boundary_capacity({"part": "xcu280-fsvh2892-2L-e"},
                                        {"cols": 8, "rows": 12, "slrs": 3, "rows_per_slr": 4})
    assert u280 == {"0-1L": 8640, "0-1R": 4320, "1-2L": 8640, "1-2R": 4320,
                    "0-1": 12960, "1-2": 12960}  # a whole boundary: both halves


# ── --whole-slr: one SLR a single slot, halves elsewhere (2026-11-28) ────────────────────


def test_a_whole_slr_is_one_slot_with_its_crossings_over_both_halves():
    """SLR0 as one slot (the configuration a whole-SLR link met timing with: Vivado free in
    it), halves above. Its tasks' halves (AutoBridge's internal split) are dropped; its
    occupancy is the SLR-level form of the half model; a FIFO it produces crosses where
    Vivado puts it, so it counts against the whole boundary's capacity."""
    model, g = _model(), _graph()
    c = solve.occupancy_calibration(LINK4, _slr_floorplan(LINK4_PRED), model, "half")
    fp = solve.read_result(_result(HALVES), g, model, c, slots="half", whole={0})
    assert fp["slot"]["load_0"] == "SLR0" and fp["slot"]["x_store_0"] == "SLR0"
    assert fp["slot"]["mix_0"] == "SLR2R" and fp["whole_slrs"] == [0]
    assert set(fp["slot_use"]) == {"SLR0", "SLR1L", "SLR1R", "SLR2L", "SLR2R"}
    k = fp["slot_use"]["SLR0"]["area"]["LUT"] + fp["slot_use"]["SLR0"]["nontask_lut"]
    assert fp["slot_use"]["SLR0"]["occupancy"] == solve.slr_occupancy(c, 0, k)
    assert fp["use"]["0"]["occupancy"] == fp["slot_use"]["SLR0"]["occupancy"]
    w = {f: gen.FIFOS[f][2] + 1 for f in gen.FIFOS}
    # a (load_0 -> scale_0, SLR1L) and b (load_0 -> scale_1, SLR2L) leave SLR0. The relay's
    # last stage is pinned in the consumer's half, so the boundary next to the consumer
    # counts there (until 2026-11-28: it counted under the whole boundary only, and 16
    # weight streams ending in one half showed in neither half's share); b's 0|1 crossing,
    # with its middle stage free in SLR1, stays under the whole boundary
    assert fp["half_boundary_wires"]["0-1"] == w["b"]
    assert fp["half_boundary_wires"]["0-1L"] == w["a"]
    assert fp["half_boundary_wires"]["1-2L"] == w["b"] + w["c"]
    assert fp["whole_arrivals"] == {"0-1L": w["a"], "1-2L": w["b"]}
    assert solve.crossing_keys("SLR0", "SLR2L") == ["0-1", "1-2L"]
    assert solve.crossing_keys("SLR2", "SLR0R") == ["0-1R", "1-2"]
    assert solve.crossing_keys("SLR1R", "SLR0") == ["0-1R"]  # a half producer: its half
    # as apply pins the stages: the last in the consumer's half, the middle in SLR1
    assert ap.slot_relay_pins("SLR0", "SLR2L", 5) == [(0, "SLR0"), (2, "SLR1"), (4, "SLR2L")]
    # bundles: the consumer's end in its half; a task of the whole slot under the boundary,
    # where its streams into both upper SLRs all leave from it
    assert dict(fp["bundles"]["0-1L"]) == {"scale_0": w["a"]}
    assert dict(fp["bundles"]["0-1"])["load_0"] == w["a"] + w["b"]
    narrow = {**fp, "half_boundary_capacity": {k_: 100 for k_ in fp["half_boundary_capacity"]}}
    assert any(m.startswith("SLR boundary 0-1, left half (") and "from a whole-SLR slot" in m
               for m in solve.sll_warnings(narrow))
    cap = fp["half_boundary_capacity"]
    assert cap["0-1"] == cap["0-1L"] + cap["0-1R"]
    tot = sum(fp["half_boundary_wires"].get(k_, 0) for k_ in ("0-1", "0-1L", "0-1R"))
    assert solve.sll_share(fp) >= tot / cap["0-1"]
    # an HBM port's task goes to the whole SLR, not its half
    assert solve.port_slot(_model("xcu280-fsvh2892-2L-e"), "HBM", 3, "half", {0}) == "SLR0"
    # a cap on the whole slot lowers both halves' clock regions; its budget, both halves'
    dev = solve.device_model(model)
    # (link 4's floor on the small synthetic SLR0: a cap just above it binds)
    capped = solve.capped_device(dev, model, {"SLR0": 0.37}, c, solve.MAX_AREA, "half",
                                 whole={0})
    for k_, v in dev["cr_area"].items():
        assert (capped["cr_area"][k_]["LUT"] < v["LUT"]) == (int(k_.split(",")[1]) < PER), k_
    b = solve.slot_budget(c, "SLR0", 0.9)
    assert abs(solve.slot_occupancy(c, "SLR0", b) - 0.9) < 1e-3


def test_apply_pins_a_whole_slr_slot_to_its_slr_pblock(tmp_path):
    fp = _half_fp()
    fp["slot"] = {**HALVES, "load_0": "SLR0", "x_store_0": "SLR0"}
    rep = ap.apply(DATA / "tapa_work", fp, tmp_path / "w", connectivity=DATA / "link.ini",
                   ctrl_hs=tuple(gen.CUSTOM), n_slrs=gen.SLRS)
    tcl = (tmp_path / "w" / "asp_floorplan" / "preplace.tcl").read_text()
    blocks: dict[str, list[str]] = {}
    cur = None
    for ln in tcl.splitlines():
        m = re.match(r"set pb \[get_pblocks -quiet (\S+)\]", ln)
        if m:
            cur = m.group(1)
            blocks[cur] = []
        m = re.match(r"asp_fp_pin \$pb (\S+)", ln)
        if m:
            blocks[cur].append(m.group(1))
    slr0 = blocks["pblock_dynamic_SLR0"]
    assert "load_0" in slr0 and "x_store_0" in slr0
    assert "asp_fp_SLR0L" not in tcl and "asp_fp_SLR0R" not in tcl  # no half pblocks made there
    assert "mix_0" in blocks["asp_fp_SLR2R"]
    # f[0] (mix_0 SLR2R -> x_store_0 SLR0): stages along SLR1R, the last in SLR0's pblock
    f0 = next(r for r in rep["relays"] if r["fifo"] == gen.W("f[0]"))
    assert f0["pins"][-1][1] == "SLR0"
    assert f"{gen.W('f[0]')}/inst?{f0['level'] - 1}?.unit" in slr0


def test_autobridges_split_of_a_whole_slr_is_watched():
    """AutoBridge still splits a whole SLR into halves inside its ILP: a half it filled to
    its capacity there is named (the split, not the SLR, may have bound the floorplan)."""
    model, g = _model(), _graph()
    dev = solve.device_model(model)
    res = _result({**HALVES, "load_0": "SLR0L", "x_store_0": "SLR0L"})
    left = sum(v["LUT"] for k, v in dev["cr_area"].items()
               if int(k.split(",")[0]) == 0 and int(k.split(",")[1]) < PER)
    tight = {**dev, "cr_area": {k: ({**v, "LUT": int(v["LUT"] * 5000 / left)}
                                    if int(k.split(",")[0]) == 0 and int(k.split(",")[1]) < PER
                                    else v) for k, v in dev["cr_area"].items()}}
    (msg,) = solve.whole_split_check(res, g, tight, model, {0}, None)
    assert msg.startswith("SLR0L: AutoBridge's internal split of whole SLR0")
    assert solve.whole_split_check(res, g, dev, model, {0}, None) == []
    assert solve.whole_split_check(res, g, tight, model, set(), None) == []


# ── round 3 of the review (2026-11-28): over-full in every mode, the floor, the masters ──


def test_a_slot_over_85_is_warned_and_over_100_refused_in_every_mode(tmp_path, monkeypatch,
                                                                       capsys):
    """Only the balance looked at over-full slots, and a link's solve is --no-balance with
    caps on some slots: an uncapped slot was held by AutoBridge's area limit alone. Now any
    slot over OCC_HARD is warned of, and over 100 % the solve writes no floorplan.json
    unless --allow-over-full."""
    def fp(occ):
        return {"slot_use": {"SLR0": {"occupancy": 0.7}, "SLR1L": {"occupancy": occ}}}
    assert solve.occupancy_warnings(fp(0.84)) == []
    (w,) = solve.occupancy_warnings(fp(0.9))
    assert w.startswith("SLR1L: predicted at 90 %") and "+-10 points" in w
    (w,) = solve.occupancy_warnings(fp(1.05))
    assert "over 100 %" in w and solve.over_full(fp(1.05))
    # whole-SLR mode's ratio model is no longer clipped at 100 %, so it is seen there too
    assert solve.occupancy(0.8, {"factor": 1.5, "per_slr": {}}, 0) == 1.2
    from agentsparse.cli import main

    script = tmp_path / "fake_ab.py"
    script.write_text(FAKE)
    exe = tmp_path / "fake_python"
    exe.write_text(f"#!/bin/sh\nexec {sys.executable} {script} \"$@\"\n")
    exe.chmod(0o755)
    monkeypatch.setenv("FAKE_AB_SEEN", str(tmp_path / "seen.json"))
    monkeypatch.setenv("FAKE_AB_SLOTS", json.dumps(HALVES))
    model = tmp_path / "platform.json"
    cal.write(cal.read(DATA / "cal", memory=pm.parse_memory(gen.MEMORY)), tmp_path, model)
    real = solve.slot_occupancy
    monkeypatch.setattr(solve, "slot_occupancy", lambda c, n, k: 1.1 if n == "SLR2R"
                        else real(c, n, k))
    base = ["floorplan", "solve", "--platform", str(model), "--tapa", str(DATA / "tapa_work"),
            "--areas", str(tmp_path / "tasks.json"), "--connectivity", str(DATA / "link.ini"),
            "--autobridge", str(exe), "--slots", "half", "--no-balance"]
    assert main([*base, "--out", str(tmp_path / "over")]) == 2
    text = capsys.readouterr().out
    assert "SLR2R is predicted at 110 %" in text and "--allow-over-full" in text, text
    assert not (tmp_path / "over" / "floorplan.json").exists()
    assert (tmp_path / "over" / "floorplan-over-full.json").is_file()
    assert main([*base, "--out", str(tmp_path / "kept"), "--allow-over-full"]) == 0
    text = capsys.readouterr().out
    assert "WARNING SLR2R: predicted at 110 %" in text, text
    kept = json.loads((tmp_path / "kept" / "floorplan.json").read_text())
    assert kept["allow_over_full"] is True and kept["over_full_slot"] == "SLR2R"


def test_the_floor_names_what_slices_shared_with_the_platform_can_do():
    """floor = used - kernel_slices leaves out slices holding kernel and platform cells both
    (link 4: SLR0R 4,006, 14.6 % of the half): exact at link 4's kernel size, too low below
    it. Recorded per half and named when it passes FLOOR_WARN."""
    model = _model()
    c = solve.occupancy_calibration(LINK4, _slr_floorplan(LINK4_PRED), model, "half")
    r = c["per_slot"]["SLR0R"]
    assert r["shared_slices"] == 4006
    at_link = {"slot_use": {"SLR0R": {"area": {"LUT": r["kernel_lut"]}, "nontask_lut": 0}}}
    assert solve.floor_warnings(at_link, c) == []
    (w,) = solve.floor_warnings({"slot_use": {"SLR0R": {"area": {"LUT": 0}}}}, c)
    assert "4,006 slices" in w and "about 15 points too low" in w
    # SLR0 as one slot: both halves' shared slices over the SLR (5,943 of 54,960)
    k0 = sum(c["per_slot"][h]["kernel_lut"] for h in ("SLR0L", "SLR0R"))
    near = {"slot_use": {"SLR0": {"area": {"LUT": round(0.96 * k0)}, "nontask_lut": 0}}}
    assert solve.floor_warnings(near, c) == []  # 0.4 points: q1's SLR0 against link 4's


def test_the_floor_follows_the_designs_hbm_masters():
    """The HBM subsystem in the floor scales with the masters (1.8k LUT a master, link A):
    with another count the HBM SLR's floor moves, applied and said (until 2026-11-28
    it was only warned of)."""
    model = _model()
    c = solve.occupancy_calibration(LINK4, _slr_floorplan(LINK4_PRED), model, "half")
    c["hbm_masters"] = 32
    same = {f"p{i}": ("HBM", i) for i in range(32)}
    assert solve.master_correction(c, same, model) is c
    fewer = {f"p{i}": ("HBM", i) for i in range(12)}  # the toy link's count
    m = solve.master_correction(c, fewer, model)
    halves = ("SLR0L", "SLR0R")
    spl = (sum(c["per_slot"][h]["kernel_slices"] for h in halves)
           / sum(c["per_slot"][h]["kernel_lut"] for h in halves))
    moved = sum(m["per_slot"][h]["floor"] - c["per_slot"][h]["floor"] for h in halves)
    assert abs(moved - (-20 * solve.HBM_MASTER_LUT * spl)) <= 2  # about -7.1k slices
    assert m["per_slot"]["SLR1L"] == c["per_slot"]["SLR1L"]
    assert m["master_correction"]["design_masters"] == 12
    (note,) = solve.master_check(m, fewer)
    assert "32 HBM masters, this design 12" in note and "floor moved" in note
    assert solve.slot_occupancy(m, "SLR0", 50000) < solve.slot_occupancy(c, "SLR0", 50000)


def test_a_relay_through_a_whole_slr_pins_its_middle_stage_to_that_slr(tmp_path):
    """--whole-slr 1: a relay crossing SLR1 had its middle stage held to one half of SLR1 (a
    half pblock made for it), although solve treats SLR1 as one slot (until
    2026-11-28). The middle stage now goes to SLR1's own pblock."""
    assert ap.slot_relay_pins("SLR2R", "SLR0L", 7, {1}) == [
        (0, "SLR2R"), (2, "SLR1"), (4, "SLR0R"), (6, "SLR0L")]
    fp = _half_fp()
    fp["slot"] = {**HALVES, "scale_0": "SLR1", "store_0": "SLR1"}
    fp["whole_slrs"] = [1]
    rep = ap.apply(DATA / "tapa_work", fp, tmp_path / "w", connectivity=DATA / "link.ini",
                   ctrl_hs=tuple(gen.CUSTOM), n_slrs=gen.SLRS)
    tcl = (tmp_path / "w" / "asp_floorplan" / "preplace.tcl").read_text()
    assert "asp_fp_SLR1L" not in tcl and "asp_fp_SLR1R" not in tcl
    # f[0]: mix_0 (SLR2R) -> x_store_0 (SLR0L) through SLR1; b: load_0 (SLR0L) -> scale_1
    for name in ("f[0]", "b"):
        r = next(r for r in rep["relays"] if r["fifo"] == gen.W(name))
        assert (2, "SLR1") in [tuple(p) for p in r["pins"]], r["pins"]
