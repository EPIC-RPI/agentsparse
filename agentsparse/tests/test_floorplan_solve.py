"""asp floorplan solve on the synthetic platform and six-task kernel of tests/data/floorplan
(gen.py): the AutoBridge input it writes (rules 1 and 2 of docs/floorplan.md as behaviour),
the reading of AutoBridge's result, the command around it (each option reaching
AutoBridge's input, the floorplan tied to its inputs by digests, no earlier floorplan left
after a failed solve, the shell checked), run against a stand-in for AutoBridge's
interpreter, and one real solve when AutoBridge's environment is found (the site's
autobridge_python or $ASP_AUTOBRIDGE_PYTHON), skipped otherwise."""

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from agentsparse.floorplan import FloorplanError, solve
from agentsparse.floorplan import calibrate as cal
from agentsparse.floorplan import graph as gm
from agentsparse.floorplan import platform as pm

DATA = Path(__file__).parent / "data" / "floorplan"
_spec = importlib.util.spec_from_file_location("floorplan_gen", DATA / "gen.py")
gen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gen)
PKG = Path(__file__).resolve().parents[1]
FPL = gen.FLOORPLAN


def _model():
    return cal.read(DATA / "cal", memory=pm.parse_memory(gen.MEMORY))["platform"]


def _graph(routed=True):
    areas = pm.parse_tasks((DATA / "cal" / "floorplan_tasks.rpt").read_text()) if routed else {}
    return gm.from_tapa(DATA / "tapa_work", areas)


def _conn():
    return gm.parse_connectivity((DATA / "link.ini").read_text())


def _slr_range():
    per = gen.ROWS // gen.SLRS
    return {s: f"CLOCKREGION_X0Y{s * per}:CLOCKREGION_X{gen.COLS - 1}Y{s * per + per - 1}"
            for s in range(gen.SLRS)}


def test_the_task_graph_of_a_tapa_work_directory():
    g = _graph()
    assert set(g["tasks"]) == set(gen.TASKS)
    assert set(g["fifos"]) == {gen.W(f) for f in gen.FIFOS}  # f[0] -> f_0; host_in: none
    for f, (p, c, w) in gen.FIFOS.items():
        assert g["fifos"][gen.W(f)] == {"from": p, "to": c, "width": w + 1, "depth": 2}
    for inst, (_m, lut, ff, b18, ur, dsp) in gen.TASKS.items():
        t = g["tasks"][inst]
        assert t["area_from"] == "routed"
        assert t["area"] == {"LUT": lut, "FF": ff, "BRAM": b18, "URAM": ur, "DSP": dsp}
    assert g["tasks"]["mix_0"]["ports"] == [{"name": "tbl", "width": 64, "async": True}]


def test_without_routed_areas_hls_estimates_per_instance():
    mix = {"mix_0": dict(zip(pm.RESOURCES, gen.TASKS["mix_0"][1:], strict=True))}
    g = gm.from_tapa(DATA / "tapa_work", mix)
    lut = gen.TASKS["scale_0"][1]
    assert g["tasks"]["scale_1"]["area_from"] == "hls"
    assert g["tasks"]["scale_1"]["area"]["LUT"] == (2 * int(lut * gen.HLS_SCALE)) // 2
    assert g["tasks"]["mix_0"]["area_from"] == "routed" and g["tasks"]["mix_0"]["custom_rtl"]


def test_a_custom_rtl_task_without_a_measured_area_is_refused():
    """HLS's estimate of a custom-RTL task is its stub's (gen.CUSTOM: 64 LUT)."""
    with pytest.raises(FloorplanError, match=r"mix_0 \(custom RTL.*--areas"):
        _graph(routed=False)


def test_a_stub_sized_hls_estimate_is_refused_per_task(tmp_path):
    """A task with no routed area and a stub-sized
    HLS estimate (custom RTL substituted at pack without a templates_info.json entry) is
    named, task by task, and refused until an area is given for it."""
    import shutil

    work = tmp_path / "work"
    shutil.copytree(DATA / "tapa_work", work)
    rep = json.loads((work / "report.json").read_text())
    rep["area"]["breakdown"]["x_store"]["area"]["total"].update(LUT=64, FF=3)
    (work / "report.json").write_text(json.dumps(rep))
    areas = pm.parse_tasks((DATA / "cal" / "floorplan_tasks.rpt").read_text())
    some = {k: v for k, v in areas.items() if k not in ("x_store_0", "mix_0")}
    with pytest.raises(FloorplanError, match=r"x_store_0 \(HLS estimate 64 LUT, 3 FF.*"
                       r"mix_0 \(custom RTL|mix_0 \(custom RTL.*x_store_0 \(HLS estimate"):
        gm.from_tapa(work, some)
    g = gm.from_tapa(work, {**some, "x_store_0": areas["x_store_0"], "mix_0": areas["mix_0"]})
    assert g["tasks"]["x_store_0"]["area_from"] == "routed"
    assert not gm.stub_sized(g["tasks"]["scale_0"]["area"])
    # a small HLS module accepted as estimated, per module (both scale instances at once)
    rep["area"]["breakdown"]["scale"]["area"]["total"].update(LUT=100, FF=100, BRAM_18K=0,
                                                              DSP=0, URAM=0)
    (work / "report.json").write_text(json.dumps(rep))
    rest = {k: v for k, v in some.items() if k not in ("scale_0", "scale_1")}
    with pytest.raises(FloorplanError, match=r"scale_0 .*scale_1 .*--hls-area <module>"):
        gm.from_tapa(work, {**rest, "mix_0": areas["mix_0"]}, hls_ok={"x_store"})
    g = gm.from_tapa(work, {**rest, "mix_0": areas["mix_0"]}, hls_ok={"x_store", "scale"})
    assert g["tasks"]["scale_1"]["area_from"] == "hls"
    assert g["tasks"]["x_store_0"]["area"]["LUT"] == 64
    w = " | ".join(solve.area_warnings(g, None))  # named without --areas too
    assert "HLS's estimate (no routed area given): scale_0, scale_1, x_store_0" in w


@pytest.mark.parametrize(("area", "stub"), [
    ({"LUT": 64, "FF": 3, "BRAM": 0, "URAM": 0, "DSP": 0}, True),
    ({"LUT": 255, "FF": 255, "BRAM": 0, "URAM": 0, "DSP": 0}, True),
    ({"LUT": 256, "FF": 3, "BRAM": 0, "URAM": 0, "DSP": 0}, False),   # LUT and FF both small
    ({"LUT": 3, "FF": 256, "BRAM": 0, "URAM": 0, "DSP": 0}, False),
    ({"LUT": 64, "FF": 3, "BRAM": 2, "URAM": 0, "DSP": 0}, False),    # a RAM: no stub
    ({"LUT": 64, "FF": 3, "BRAM": 0, "URAM": 1, "DSP": 0}, False),
    ({"LUT": 64, "FF": 3, "BRAM": 0, "URAM": 0, "DSP": 1}, False)])   # a DSP: no stub
def test_the_stub_threshold(area, stub):
    assert gm.stub_sized(area) is stub


def test_the_task_report_keeps_the_shallowest_row_of_a_name():
    """A deeper report (asp fit link's is depth 6) can hold a child named like a later
    task: the task's own row, shallower, is the one kept."""
    head = "| Instance | Module | Total LUTs | FFs | RAMB36 | RAMB18 | URAM | DSP Blocks |"

    def row(name, depth, lut):
        return f"| {' ' * (2 * depth)}{name} | m | {lut} | 1 | 0 | 0 | 0 | 0 |"
    text = "\n".join([head, row("inst", 0, 999), row("inst", 1, 999), row("a_0", 2, 50),
                      row("b_0", 3, 7), row("b_0", 2, 60), row("c_0", 2, 70)])
    got = pm.parse_tasks(text)
    assert {k: v["LUT"] for k, v in got.items()} == {"a_0": 50, "b_0": 60, "c_0": 70}


def test_rule_2_slr_level_and_memory_tasks_pinned_to_their_memory():
    cfg = solve.autobridge_config(_graph(), _model(), _conn())
    assert cfg["floorplan_strategy"] == "SLR_LEVEL_FLOORPLANNING"
    slr = _slr_range()
    pre = cfg["floorplan_pre_assignments"]
    for inst, (arg, _cat, mem, _w) in gen.PORTS.items():
        s = 1 if mem.startswith("DDR[1]") else 0
        assert f"TASK_VERTEX_{inst}" in pre[slr[s]], (inst, mem)
        assert f"PORT_VERTEX_{arg}_external_controller" in pre[slr[s]]
    pinned = {v for vs in pre.values() for v in vs if v.startswith("TASK_VERTEX_")}
    assert pinned == {f"TASK_VERTEX_{i}" for i in gen.PORTS}
    v = cfg["vertices"]["PORT_VERTEX_src_external_controller"]
    assert v["area"] == dict.fromkeys(pm.RESOURCES, 0)  # the platform's share is out already
    e = cfg["edges"]["AXI_EDGE_axi_edge_from_src_to_load_0"]
    assert e["width"] == 2 * 64 + 2 * 64 + 2 + 50
    assert cfg["max_area_limit"] == 0.55 and cfg["min_area_limit"] == 0.40


def test_an_unbound_port_and_a_task_across_two_memories_are_refused():
    conn = _conn()
    del conn["dst"]
    with pytest.raises(FloorplanError, match="port dst of task store_0: no sp= line"):
        solve.autobridge_config(_graph(), _model(), conn)
    g = _graph()
    g["tasks"]["store_0"]["ports"].append({"name": "src", "width": 64})
    with pytest.raises(FloorplanError, match="memory ports in two SLRs"):
        solve.autobridge_config(g, _model(), _conn())


def test_groups_round_trips_and_autobridge_notes():
    cfg = solve.autobridge_config(_graph(), _model(), _conn(), groups=[["scale_0", "store_0"]])
    assert cfg["grouping_constraints"] == [["TASK_VERTEX_scale_0", "TASK_VERTEX_store_0"]]
    with pytest.raises(FloorplanError, match="no task nope"):
        solve.autobridge_config(_graph(), _model(), _conn(), groups=[["scale_0", "nope"]])
    g = _graph()
    g["fifos"]["back"] = {"from": "scale_1", "to": "load_0", "width": 8, "depth": 2}
    rt = solve.round_trips(g, gen.FLOORPLAN)
    assert rt == [{"tasks": ["load_0", "scale_1"], "fifos": ["b", "back"],
                   "boundaries": 2 * abs(gen.FLOORPLAN["scale_1"] - gen.FLOORPLAN["load_0"])}]
    assert solve.round_trips(_graph(), gen.FLOORPLAN) == []
    assert solve.log_warnings("x\nFailed to balance reconvergent paths at loop level.\n")
    assert solve.log_warnings("Floorplan finishes") == []


def test_the_device_has_a_power_of_two_slr_count_and_the_free_capacity():
    dev = solve.device_model(_model())
    assert (dev["cols"], dev["rows"], dev["rows_per_slr"], dev["slrs"]) == (2, 6, 2, 3)
    assert dev["autobridge_slr_num"] == 4
    lut0 = gen.PLATFORM[0][0]
    assert dev["cr_area"]["1,1"]["LUT"] == 8 * gen.SLICES - lut0


def test_free_capacity_is_never_negative():
    model = {"clock_regions": {"X0Y0": {"slr": 0, "sites": dict.fromkeys(pm.RESOURCES, 10),
                                        "platform": dict.fromkeys(pm.RESOURCES, 99)}}}
    assert pm.cr_free(model)["X0Y0"] == dict.fromkeys(pm.RESOURCES, 0)


def _result(slr: dict) -> dict:
    """An AutoBridge result in the annotated configuration's shape."""
    per = gen.ROWS // gen.SLRS
    verts = {f"TASK_VERTEX_{i}": {"category": "TASK_VERTEX", "instance": i,
                                  "floorplan_region": f"CR_X0Y{s * per}_To_CR_X1Y{s * per + 1}"}
             for i, s in slr.items()}
    edges = {f"FIFO_EDGE_{gen.W(f)}": {"category": "FIFO_EDGE", "instance": gen.W(f),
                                       "path": ["s"] * (1 + abs(slr[p] - slr[c]))}
             for f, (p, c, _w) in gen.FIFOS.items()}
    return {"floorplan_status": "SUCCEED", "floorplan_strategy": "SLR_LEVEL_FLOORPLANNING",
            "vertices": verts, "edges": edges}


def test_reading_the_result_gives_slrs_distances_and_use():
    fp = solve.read_result(_result(gen.FLOORPLAN), _graph(), _model())
    assert fp["slr"] == gen.FLOORPLAN
    assert fp["fifos"]["b"]["dist"] == 2 and fp["fifos"]["d"]["dist"] == 0
    assert fp["fifos"]["f_0"]["dist"] == 2  # downward, two SLRs
    lut2 = sum(gen.TASKS[i][1] for i, s in gen.FLOORPLAN.items() if s == 2)
    free2 = gen.COLS * (gen.ROWS // gen.SLRS) * (8 * gen.SLICES - gen.PLATFORM[2][0])
    assert fp["use"]["2"]["area"]["LUT"] == lut2
    assert fp["use"]["2"]["of_free"]["LUT"] == round(lut2 / free2, 4)
    wires: dict[str, int] = {}
    for p, c, w in gen.FIFOS.values():
        lo, hi = sorted((FPL[p], FPL[c]))
        for s in range(lo, hi):
            wires[f"{s}-{s + 1}"] = wires.get(f"{s}-{s + 1}", 0) + w + 1
    assert fp["boundary_wires"] == wires
    with pytest.raises(FloorplanError, match="found no floorplan"):
        solve.read_result({"floorplan_status": "FAILED"}, _graph(), _model())


def test_rule_1_a_crowded_ddr_slr_is_named_with_the_platforms_share():
    """DDR[1]'s controller is in SLR1: the floorplan that fills SLR1 above 85 % of its LUT
    sites, kernel and platform together, is named; the same with the port on HBM, or SLR1
    under the bound, is not. The platform's share counts: tasks alone under the bound with
    the platform's logic over it are named."""
    model, g = _model(), _graph()
    sites1 = gen.COLS * (gen.ROWS // gen.SLRS) * 8 * gen.SLICES
    plat1 = gen.COLS * (gen.ROWS // gen.SLRS) * gen.PLATFORM[1][0]
    crowd = dict.fromkeys(gen.TASKS, 1)
    crowd["load_0"] = 0
    in_slr1 = [i for i, s in crowd.items() if s == 1]
    # tasks alone at 84 % of the sites; with the platform's 2.5 % over 85 %
    for i in in_slr1:
        g["tasks"][i]["area"]["LUT"] = int(0.84 * sites1 / len(in_slr1))
    assert sum(g["tasks"][i]["area"]["LUT"] for i in in_slr1) / sites1 < solve.DDR_CROWD
    assert (sum(g["tasks"][i]["area"]["LUT"] for i in in_slr1) + plat1) / sites1 > \
        solve.DDR_CROWD
    fp = solve.read_result(_result(crowd), g, model)
    warn = solve.ddr_check(fp, model, _conn())
    assert len(warn) == 1 and "DDR[1]" in warn[0] and "SLR1" in warn[0] and "HBM" in warn[0]
    assert "at least that share of its slices" in warn[0]  # uncalibrated: a lower bound
    conn = {**_conn(), "dst": ("HBM", 2)}
    assert solve.ddr_check(fp, model, conn) == []
    calm = solve.read_result(_result(gen.FLOORPLAN), _graph(), model)
    # under the bound and no calibration: rule 1's measure (slices) is said to be unknown
    (note,) = solve.ddr_check(calm, model, _conn())
    assert "slice occupancy, the measure of rule 1, is not known" in note


def test_areas_that_look_like_mistakes_are_named():
    g = _graph()
    areas = {i: g["tasks"][i]["area"] for i in g["tasks"] if i != "scale_1"}
    areas["scale_9"] = areas["scale_0"]
    areas["f_0"] = areas["scale_0"]  # a FIFO of the graph: calibrate's table holds them
    g["tasks"]["scale_1"]["area_from"] = "hls"
    g["tasks"]["load_0"]["area"] = dict.fromkeys(pm.RESOURCES, 0)
    w = " | ".join(solve.area_warnings(g, areas))
    assert "HLS's estimate (no routed area given): scale_1" in w
    assert "match none (misspelt?): scale_9" in w and "f_0" not in w
    assert "zero LUT and FF (a wrong area?): load_0" in w


def test_no_autobridge_names_what_to_install(monkeypatch):
    monkeypatch.delenv("ASP_AUTOBRIDGE_PYTHON", raising=False)
    from agentsparse.hwtools import site

    monkeypatch.setattr(site, "load_site", lambda: {})
    with pytest.raises(FloorplanError, match="AutoBridge not found: install it.*autobridge_python"):
        solve.find_autobridge()


# ── the command, against a stand-in for AutoBridge's interpreter ─────────────────────────

FAKE = '''
import json, os, re, sys
if "-c" in sys.argv:
    sys.exit(0)
dev, cfg, res = sys.argv[-3:]
c = json.load(open(cfg))
json.dump(c, open(os.environ["FAKE_AB_SEEN"], "w"))
json.dump(json.load(open(dev)), open(os.environ["FAKE_AB_SEEN"] + ".device", "w"))
if os.environ.get("FAKE_AB_STATUS") == "FAILED":
    json.dump({"floorplan_status": "FAILED"}, open(res, "w")); sys.exit(1)
slr = json.loads(os.environ["FAKE_AB_SLR"])
per = json.load(open(dev))["rows_per_slr"]
for v in c["vertices"].values():
    if v["category"] == "TASK_VERTEX":
        s = slr[v["instance"]]
        v["SLR"] = s
        v["floorplan_region"] = f"CR_X0Y{s * per}_To_CR_X1Y{s * per + per - 1}"
for e in c["edges"].values():
    e["path"] = ["slot"]
c["floorplan_status"] = "SUCCEED"
json.dump(c, open(res, "w"))
print("Failed to balance reconvergent paths at loop level.")
'''


@pytest.fixture
def fake_ab(tmp_path, monkeypatch):
    script = tmp_path / "fake_ab.py"
    script.write_text(FAKE)
    exe = tmp_path / "fake_python"
    exe.write_text(f"#!/bin/sh\nexec {sys.executable} {script} \"$@\"\n")
    exe.chmod(0o755)
    seen = tmp_path / "seen.json"
    monkeypatch.setenv("FAKE_AB_SEEN", str(seen))
    monkeypatch.setenv("FAKE_AB_SLR", json.dumps(gen.FLOORPLAN))
    monkeypatch.delenv("FAKE_AB_STATUS", raising=False)
    model = tmp_path / "platform.json"
    cal.write(cal.read(DATA / "cal", memory=pm.parse_memory(gen.MEMORY)), tmp_path, model)
    return {"exe": str(exe), "seen": seen, "platform": model, "areas": tmp_path / "tasks.json"}


def _solve(fake, out, *extra):
    from agentsparse.cli import main

    return main(["floorplan", "solve", "--platform", str(fake["platform"]), "--tapa",
                 str(DATA / "tapa_work"), "--areas", str(fake["areas"]), "--connectivity",
                 str(DATA / "link.ini"), "--out", str(out), "--autobridge", fake["exe"],
                 *extra])


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_the_options_reach_autobridge(fake_ab, tmp_path):
    assert _solve(fake_ab, tmp_path / "fp", "--max-area", "0.7", "--min-area", "0.3",
                  "--search-s", "17", "--group", "scale_0,store_0") == 0
    cfg = json.loads(fake_ab["seen"].read_text())
    assert (cfg["max_area_limit"], cfg["min_area_limit"], cfg["max_search_time"]) == (
        0.7, 0.3, 17)
    assert cfg["grouping_constraints"] == [["TASK_VERTEX_scale_0", "TASK_VERTEX_store_0"]]
    assert _solve(fake_ab, tmp_path / "fp2") == 0
    cfg = json.loads(fake_ab["seen"].read_text())
    assert (cfg["max_area_limit"], cfg["min_area_limit"], cfg["max_search_time"],
            cfg["grouping_constraints"]) == (0.55, 0.40, 300, [])


def test_the_floorplan_records_its_inputs_and_warnings(fake_ab, tmp_path):
    assert _solve(fake_ab, tmp_path / "fp") == 0
    fp = json.loads((tmp_path / "fp" / "floorplan.json").read_text())
    assert fp["slr"] == gen.FLOORPLAN and fp["top"] == "toy_kernel" and fp["shell"] == gen.SHELL
    files = {"graph": DATA / "tapa_work" / "graph.json", "platform": fake_ab["platform"],
             "connectivity": DATA / "link.ini", "areas": fake_ab["areas"]}
    from agentsparse.floorplan.apply import capacity_sha256

    for key, path in files.items():
        want = {"path": str(path.resolve()), "sha256": _sha(path)}
        if key == "platform":
            want["capacity_sha256"] = capacity_sha256(path)
        assert fp["inputs"][key] == want, key
    assert any("no latency balancing" in w for w in fp["warnings"])


def test_a_failed_solve_leaves_no_floorplan(fake_ab, tmp_path, monkeypatch):
    out = tmp_path / "fp"
    assert _solve(fake_ab, out) == 0 and (out / "floorplan.json").is_file()
    monkeypatch.setenv("FAKE_AB_STATUS", "FAILED")
    assert _solve(fake_ab, out) == 2
    assert not (out / "floorplan.json").exists()


def test_the_platform_model_must_be_of_the_links_shell(fake_ab, tmp_path):
    """The connectivity's platform= line names the shell (gen.SHELL); --shell overrides it;
    a model of another shell is refused."""
    assert _solve(fake_ab, tmp_path / "a", "--shell", "other_shell_1") == 2
    assert not (tmp_path / "a" / "floorplan.json").exists()
    assert _solve(fake_ab, tmp_path / "b", "--shell", gen.SHELL) == 0
    with pytest.raises(FloorplanError, match="give --shell"):
        solve.check_shell(_model(), gm.connectivity_platform("[connectivity]\n"))
    with pytest.raises(FloorplanError, match="names no shell"):
        solve.check_shell({}, gen.SHELL)


def test_hls_area_reaches_the_graph(fake_ab, tmp_path, monkeypatch):
    seen = {}
    real = gm.from_tapa

    def spy(work, areas=None, hls_ok=frozenset()):
        seen["hls_ok"] = hls_ok
        return real(work, areas, hls_ok)
    monkeypatch.setattr(gm, "from_tapa", spy)
    assert _solve(fake_ab, tmp_path / "fp", "--hls-area", "scale", "--hls-area", "store") == 0
    assert seen["hls_ok"] == frozenset({"scale", "store"})


def test_a_graph_file_takes_its_areas(fake_ab, tmp_path):
    g = _graph()
    for t in g["tasks"].values():
        t["area"] = dict.fromkeys(pm.RESOURCES, 1)
        t["area_from"] = "given"
    gfile = tmp_path / "graph.json"
    gfile.write_text(json.dumps(g))
    from agentsparse.cli import main

    assert main(["floorplan", "solve", "--platform", str(fake_ab["platform"]), "--graph",
                 str(gfile), "--areas", str(fake_ab["areas"]), "--connectivity",
                 str(DATA / "link.ini"), "--out", str(tmp_path / "fp"), "--autobridge",
                 fake_ab["exe"]]) == 0
    cfg = json.loads(fake_ab["seen"].read_text())
    assert cfg["vertices"]["TASK_VERTEX_scale_0"]["area"]["LUT"] == gen.TASKS["scale_0"][1]
    fp = json.loads((tmp_path / "fp" / "floorplan.json").read_text())
    assert fp["inputs"]["graph"]["sha256"] == _sha(gfile)


# ── the real solver ──────────────────────────────────────────────────────────────────────

AB = solve.autobridge_python()
AB_OK = bool(AB) and Path(AB).is_file() and subprocess.run(
    [AB, "-I", "-c", "import autobridge.main, mip"], capture_output=True).returncode == 0


@pytest.mark.skipif(not AB_OK, reason="AutoBridge environment not found (the site's "
                    "autobridge_python or $ASP_AUTOBRIDGE_PYTHON): the solve is not run")
def test_a_real_solve_respects_pins_and_capacity(tmp_path):
    """asp floorplan solve end to end with AutoBridge and CBC: every task placed, the
    memory tasks in their memory's SLR, no SLR above the area limit of what is free."""
    model_file = tmp_path / "platform.json"
    res = cal.read(DATA / "cal", memory=pm.parse_memory(gen.MEMORY))
    files = cal.write(res, tmp_path, model_file)
    out = tmp_path / "solve"
    cmd = [sys.executable, "-m", "agentsparse.cli", "floorplan", "solve", "--platform",
           str(model_file), "--tapa", str(DATA / "tapa_work"), "--areas", str(files["tasks"]),
           "--connectivity", str(DATA / "link.ini"), "--out", str(out), "--search-s", "60",
           "--group", "scale_0,store_0"]
    env = {**os.environ, "PYTHONPATH": str(PKG)}
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=600, env=env)
    assert r.returncode == 0, r.stdout + r.stderr
    fp = json.loads((out / "floorplan.json").read_text())
    assert set(fp["slr"]) == set(gen.TASKS)
    assert fp["slr"]["load_0"] == 0 and fp["slr"]["mix_0"] == 0 and fp["slr"]["store_0"] == 1
    for s, u in fp["use"].items():
        assert u["of_free"]["LUT"] is None or u["of_free"]["LUT"] <= 0.55 + 1e-9, (s, u)
    assert fp["area_from"] == {"routed": len(gen.TASKS), "hls": 0, "given": 0}
    assert f"(areas: {len(gen.TASKS)} routed, 0 HLS estimate, 0 from the graph file)" in r.stdout
    assert fp["slr"]["scale_0"] == fp["slr"]["store_0"]  # --group



# ── rule 1 on slice occupancy, calibrated from a routed link (2026-11-27) ───────────────


def _regions(tmp_path, slr_rows):
    """A phys_regions.tsv as asp fit link writes it: per SLR (slices, used, kernel LUT
    BELs, other LUT BELs) as one clock region."""
    lines = ["#region\tslr\twho\tclass\tcount"]
    for s, (slices, used, kern, other) in slr_rows.items():
        r = f"X0Y{s}"
        lines += [f"{r}\tSLR{s}\tsites\tSLICEL\t{slices // 2}",
                  f"{r}\tSLR{s}\tsites\tSLICEM\t{slices - slices // 2}",
                  f"{r}\tSLR{s}\tsites\tdynamic_slices\t{slices // 2}",
                  f"{r}\tSLR{s}\tsites\tslices_used\t{used}",
                  f"{r}\tSLR{s}\tscope\tlut_bels\t{kern}",
                  f"{r}\tSLR{s}\tother\tlut_bels\t{other}"]
    d = tmp_path / "fit_link"
    d.mkdir()
    (d / "phys_regions.tsv").write_text("\n".join(lines) + "\n")
    return d


def _crowded(model, share=0.65):
    """gen's graph with SLR1 (DDR[1]'s controller) filled to ``share`` of its LUT sites by
    the tasks alone, as a floorplan read on ``model``."""
    g = _graph()
    sites1 = gen.COLS * (gen.ROWS // gen.SLRS) * 8 * gen.SLICES
    crowd = dict.fromkeys(gen.TASKS, 1)
    crowd["load_0"] = 0
    in_slr1 = [i for i, s in crowd.items() if s == 1]
    for i in in_slr1:
        g["tasks"][i]["area"]["LUT"] = int(share * sites1 / len(in_slr1))
    return g, crowd


def test_the_calibration_reproduces_its_own_link(tmp_path):
    """The factor is the link's slice occupancy over the LUT share the floorplan it was
    built from predicted, per SLR, in the solver's units: so that floorplan predicts its
    link (2026-11-27, a review: the first version measured the share over every slice and
    every platform LUT of the link and applied it to the solver's dynamic-region share,
    and the floorplan of the link that failed rule 1 at 94.6 % came out at 66 %)."""
    model = _model()
    g, crowd = _crowded(model, 0.30)
    fp = solve.read_result(_result(crowd), g, model)
    share1 = fp["use"]["1"]["of_sites"]["LUT"]
    assert share1 < 0.5  # a calm prediction ...
    d = _regions(tmp_path, {0: (50000, 10000, 0, 0), 1: (50000, 47315, 0, 0),
                            2: (50000, 5000, 0, 0)})  # ... and a link at 94.6 % in SLR1
    cal_ = solve.occupancy_calibration(d, fp)
    assert cal_["per_slr"]["1"]["factor"] == round(0.9463 / share1, 4)
    again = solve.read_result(_result(crowd), g, model, cal_)
    assert abs(again["use"]["1"]["occupancy"] - 0.9463) < 0.001
    (warn,) = solve.ddr_check(again, model, _conn())
    assert "predicted 95 % of its slices" in warn and "DDR[1]" in warn
    # a cap of 0.8 admits clearly less in SLR1 than the floorplan whose link failed
    dev = solve.device_model(model)
    capped = solve.capped_device(dev, model, {1: 0.8}, cal_, solve.MAX_AREA)
    rows = gen.ROWS // gen.SLRS
    slr1 = [k for k in dev["cr_area"] if rows <= int(k.split(",")[1]) < 2 * rows]
    admitted = solve.MAX_AREA * sum(capped["cr_area"][k]["LUT"] for k in slr1)
    assert admitted < 0.9 * fp["use"]["1"]["area"]["LUT"]
    # without the floorplan it was built from, no calibration
    with pytest.raises(FloorplanError, match="needs --calibration-floorplan"):
        solve.occupancy_calibration(d, None)
    with pytest.raises(FloorplanError, match="no phys_regions.tsv"):
        solve.occupancy_calibration(tmp_path / "nowhere", fp)


def test_a_nearly_empty_slr_takes_the_pooled_factor(tmp_path):
    model = _model()
    g, crowd = _crowded(model, 0.30)
    fp = solve.read_result(_result(crowd), g, model)
    d = _regions(tmp_path, {0: (50000, 10000, 0, 0), 1: (50000, 47315, 0, 0),
                            2: (50000, 5000, 0, 0)})
    cal_ = solve.occupancy_calibration(d, fp)
    own2 = cal_["per_slr"]["2"]
    assert own2["predicted_share"] < solve.MIN_CAL_SHARE
    assert solve.factor(cal_, 2) == cal_["factor"] != own2["factor"]
    assert solve.factor(cal_, 1) == cal_["per_slr"]["1"]["factor"]


def test_rule_1_without_a_calibration_says_what_it_read():
    model = _model()
    g, crowd = _crowded(model, 0.65)
    fp = solve.read_result(_result(crowd), g, model)
    (note,) = solve.ddr_check(fp, model, _conn())
    assert "slice occupancy, the measure of rule 1, is not known" in note
    assert "--calibration-floorplan" in note


def test_a_cap_below_the_platforms_own_logic_is_named():
    """(2026-11-27) such a cap made the solver fail with "loosen --max-area"."""
    model = _model()
    dev = solve.device_model(model)
    cal_ = {"factor": 2.0, "per_slr": {}}
    sites, plat = pm.slr_sites(model)[1]["LUT"], pm.slr_platform(model)[1]["LUT"]
    cap = 0.5 * 2.0 * plat / sites  # half of what the platform alone predicts
    with pytest.raises(FloorplanError, match="the platform alone puts SLR1"):
        solve.capped_device(dev, model, {1: cap}, cal_, solve.MAX_AREA)
    with pytest.raises(FloorplanError, match="no such slot"):
        solve.capped_device(dev, model, {7: 0.5}, cal_, solve.MAX_AREA)


def test_solve_takes_the_calibration_and_the_caps(fake_ab, tmp_path, capsys):
    d = _regions(tmp_path, {0: (54960, 52010, 170306, 130743), 1: (50000, 27985, 100000, 58560)})
    assert _solve(fake_ab, tmp_path / "fp0") == 0
    dev0 = json.loads((fake_ab["seen"].parent / "seen.json.device").read_text())
    capsys.readouterr()
    assert _solve(fake_ab, tmp_path / "nofp", "--occupancy-from", str(d)) == 2  # needs both
    capsys.readouterr()
    assert _solve(fake_ab, tmp_path / "fp", "--occupancy-from", str(d),
                  "--calibration-floorplan", str(tmp_path / "fp0" / "floorplan.json"),
                  "--max-occupancy", "SLR1=0.5") == 0
    out = capsys.readouterr().out
    fp = json.loads((tmp_path / "fp" / "floorplan.json").read_text())
    assert fp["occupancy_calibration"]["from"] == str(d / "phys_regions.tsv")
    assert fp["max_occupancy"] == {"1": 0.5}
    assert all(u["occupancy"] is not None for u in fp["use"].values())
    assert "predicted slice occupancy" in out
    dev = json.loads((fake_ab["seen"].parent / "seen.json.device").read_text())
    rows = gen.ROWS // gen.SLRS
    slr1 = [k for k in dev["cr_area"] if rows <= int(k.split(",")[1]) < 2 * rows]
    assert all(dev["cr_area"][k]["LUT"] <= dev0["cr_area"][k]["LUT"] for k in slr1)
    assert _solve(fake_ab, tmp_path / "bad", "--max-occupancy", "1=1.5") == 2


def test_a_connectivity_past_the_platforms_hbm_ports_is_refused():
    """32 kernel HBM masters on a U280 (port 0 of the HBM subsystem is the platform's):
    before 2026-11-27 v++ was the first to refuse 38, minutes into a link."""
    conn = {f"p{i}": ("HBM", i % 32) for i in range(33)}
    (msg,) = gm.port_budget(conn, "xilinx_u280_gen3x16_xdma_1_202211_1")
    assert "binds 33 HBM masters, the platform takes 32" in msg
    assert gm.port_budget({f"p{i}": ("HBM", i) for i in range(32)}, "xilinx_u280_x") == []
    assert gm.port_budget(conn, "some_other_shell") == []  # no card file: not checked
