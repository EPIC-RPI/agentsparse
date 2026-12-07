import json
import os
import shutil
from pathlib import Path

import pytest

from agentsparse.hwtools import site as site_mod
from agentsparse.hwtools import synth, vivado

FIX = Path(__file__).parent / "fixtures" / "vivado"


def test_parse_timing_summary_synth_and_impl():
    s = vivado.parse_timing_summary((FIX / "synth_timing_summary.rpt").read_text())
    assert s["wns_ns"] == 1.685 and s["failing_endpoints"] == 0
    i = vivado.parse_timing_summary((FIX / "impl_timing_summary.rpt").read_text())
    assert i["wns_ns"] == 1.015 and i["whs_ns"] == 0.039 and i["total_endpoints"] == 1542


def test_parse_timing_summary_missing_table():
    assert vivado.parse_timing_summary("no table here")["wns_ns"] is None


def test_parse_utilization_synth_star_label_and_impl_rows():
    s = vivado.parse_utilization((FIX / "synth_utilization.rpt").read_text())
    assert s["lut"] == 922 and s["ff"] == 575 and s["carry8"] == 42
    assert s["bram_tiles"] == 0 and s["uram"] == 0 and s["dsp"] == 0
    assert s["available"]["lut"] == 1303680
    i = vivado.parse_utilization((FIX / "impl_utilization.rpt").read_text())
    assert i["lut"] == 905 and i["lut_as_logic"] == 865 and i["lut_as_memory"] == 40


def test_parse_critical_path():
    cp = vivado.parse_critical_path((FIX / "impl_critical_paths.rpt").read_text())
    assert cp["met"] is True and cp["slack_ns"] == 1.015
    assert cp["source"] == "reg_op1_reg[2]/C" and cp["destination"] == "alu_out_q_reg[0]/D"
    assert cp["data_path_ns"] == 2.301 and cp["logic_ns"] == 0.688 and cp["route_ns"] == 1.613
    assert cp["logic_levels"] == 6 and "CARRY8=2" in cp["logic_cells"]
    assert vivado.parse_critical_path("") is None


def test_parse_route_status_and_power():
    rs = vivado.parse_route_status((FIX / "impl_route_status.rpt").read_text())
    assert rs["route_ok"] is True and rs["routing_errors"] == 0 and rs["fully_routed_nets"] > 0
    assert vivado.parse_power((FIX / "impl_power.rpt").read_text())["dynamic_power_w"] == 0.017


def test_summarize_warnings_filters_ooc_noise():
    w = vivado.summarize_warnings((FIX / "vivado_warnings.log").read_text())
    assert w["filtered_benign"] > 0
    assert all("HD.PARTPIN_LOCS" not in t["message"] for t in w["top"])
    assert w["total"] == sum(t["count"] for t in w["top"]) or len(w["top"]) == 10


def _fake_vivado(tmp_path: Path, monkeypatch, *, fail: bool = False) -> Path:
    """A stand-in 'vivado' that writes the fixture reports into <outdir>."""
    script = tmp_path / "vivado"
    body = "#!/bin/sh\n"
    if fail:
        body += "echo 'ERROR: [Synth 8-439] module x not found'; exit 1\n"
    else:
        body += (
            "echo '# Vivado v2099.1 (64-bit)'\n"
            "# find outdir: first arg after -tclargs\n"
            'while [ $# -gt 0 ] && [ "$1" != "-tclargs" ]; do shift; done\n'
            '[ $# -eq 0 ] && exit 0; shift; out=$1; impl=$6\n'
            f"cp {FIX}/synth_*.rpt {FIX}/synth_seconds.txt \"$out\"/\n"
            "echo 'WARNING: The property HD.CLK_SRC of clock port \"clk\" is not set.'\n"
            "echo 'AGENTSPARSE_SYNTH_DONE 24'\n"
            f'if [ "$impl" = 1 ]; then cp {FIX}/impl_*.rpt {FIX}/impl_seconds.txt "$out"/; '
            "echo 'AGENTSPARSE_IMPL_DONE 93'; fi\n"
        )
    script.write_text(body)
    script.chmod(0o755)
    (tmp_path / "site.json").write_text(
        json.dumps({"tools": {"vivado": str(script)}, "part": "xcfake-part"})
    )
    monkeypatch.setenv("AGENTSPARSE_SITE", str(tmp_path / "site.json"))
    site_mod.load_site.cache_clear()
    return script


@pytest.fixture
def src(tmp_path):
    f = tmp_path / "unit.sv"
    f.write_text("module unit(input logic clk, output logic q); endmodule\n")
    return f


def test_ooc_synth_only_with_fake_vivado(tmp_path, monkeypatch, src):
    _fake_vivado(tmp_path, monkeypatch)
    try:
        r = vivado.ooc([src], "unit", "clk", 300, workdir=tmp_path / "wd")
    finally:
        site_mod.load_site.cache_clear()
    assert r["ok"] is True and r["part"] == "xcfake-part" and r["period_ns"] == 3.333
    assert r["vivado_version"] == "Vivado v2099.1 (64-bit)"
    assert r["synth"]["wns_ns"] == 1.685 and r["synth"]["utilization"]["lut"] == 922
    assert r["synth"]["seconds"] == 24 and r["impl"] is None
    assert r["timing_met"] is True
    assert r["warnings"]["filtered_benign"] == 1 and r["warnings"]["total"] == 0
    assert (tmp_path / "wd" / "synth_utilization.rpt").exists()
    json.dumps(r)


def test_ooc_with_impl_with_fake_vivado(tmp_path, monkeypatch, src):
    _fake_vivado(tmp_path, monkeypatch)
    try:
        r = synth.vivado_ooc([src], "unit", "clk", 300, impl=True, workdir=tmp_path / "wd")
    finally:
        site_mod.load_site.cache_clear()
    assert r["ok"] and r["impl"]["wns_ns"] == 1.015 and r["impl"]["route_ok"] is True
    assert r["impl"]["dynamic_power_w"] == 0.017 and r["impl"]["critical_path"]["logic_levels"] == 6
    assert r["timing_met"] is True


def test_ooc_reports_vivado_failure(tmp_path, monkeypatch, src):
    _fake_vivado(tmp_path, monkeypatch, fail=True)
    try:
        r = vivado.ooc([src], "unit", "clk", 300, workdir=tmp_path / "wd")
    finally:
        site_mod.load_site.cache_clear()
    assert r["ok"] is False and r["errors"] and "Synth 8-439" in r["errors"][0]


def test_ooc_precondition_errors(tmp_path, monkeypatch, src):
    assert "missing sources" in vivado.ooc(["/nope.sv"], "u", "clk", 100)["error"]
    monkeypatch.setattr(vivado, "tool_path", lambda name: None)
    assert "vivado not found" in vivado.ooc([src], "u", "clk", 100)["error"]
    monkeypatch.setattr(vivado, "tool_path", lambda name: "/bin/true")
    monkeypatch.setattr(vivado, "load_site", lambda: {})
    assert "no FPGA part" in vivado.ooc([src], "u", "clk", 100)["error"]


def test_find_fmax_binary_search(monkeypatch):
    # Pretend the unit passes up to 450 MHz.
    def fake_ooc(sources, top, clk_port, mhz, **kw):
        return {"ok": True, "timing_met": mhz <= 450, "synth": {"wns_ns": 1000 / mhz - 1000 / 450}}

    monkeypatch.setattr(vivado, "ooc", fake_ooc)
    r = vivado.find_fmax(["x.sv"], "u", "clk", 300, max_runs=8, tolerance_mhz=10)
    assert r["ok"] and 440 <= r["fmax_mhz"] <= 450 and len(r["runs"]) <= 8
    assert r["best"]["timing_met"] is True and r["bracketed"] is True
    r = vivado.find_fmax(["x.sv"], "u", "clk", 100, max_runs=2)  # budget exhausted, all pass
    assert r["ok"] and r["bracketed"] is False and r["bracket_mhz"][1] is None
    r = vivado.find_fmax(["x.sv"], "u", "clk", 600)
    assert r["ok"] is False and "does not pass" in r["error"]


@pytest.mark.hardware
@pytest.mark.skipif(
    shutil.which("vivado") is None or not os.environ.get("AGENTSPARSE_RUN_VIVADO"),
    reason="real Vivado run; set AGENTSPARSE_RUN_VIVADO=1",
)
def test_ooc_real_vivado_counter(tmp_path):
    src = tmp_path / "counter.sv"
    src.write_text(
        "module counter(input logic clk, input logic rst_n, output logic [7:0] q);\n"
        "  always_ff @(posedge clk or negedge rst_n) if (!rst_n) q <= '0; else q <= q + 1'b1;\n"
        "endmodule\n"
    )
    r = vivado.ooc([src], "counter", "clk", 300, workdir=tmp_path / "wd")
    assert r["ok"] and r["timing_met"] and r["synth"]["utilization"]["ff"] == 8


def test_ooc_relative_workdir_is_resolved(tmp_path, monkeypatch, src):
    # Vivado runs with cwd=outdir: an unresolved relative workdir put the reports in
    # workdir/workdir and a full run came back as a parse failure.
    _fake_vivado(tmp_path, monkeypatch)
    monkeypatch.chdir(tmp_path)
    try:
        r = vivado.ooc([src], "unit", "clk", 300, impl=True, workdir="rel/wd")
    finally:
        site_mod.load_site.cache_clear()
    assert r["ok"] is True, r.get("error")
    assert Path(r["workdir"]).is_absolute() and r["workdir"] == str(tmp_path / "rel" / "wd")
    assert (tmp_path / "rel" / "wd" / "impl_timing_summary.rpt").exists()


def test_log_version_accepts_both_banners():
    assert vivado._log_version("****** Vivado v2023.2.2 (64-bit)\n") == "Vivado v2023.2.2 (64-bit)"
    assert vivado._log_version("# Vivado v2023.2 (64-bit)\n") == "Vivado v2023.2 (64-bit)"
    assert vivado._log_version("nothing") is None


def test_find_fmax_wide_bracket_is_still_bracketed(monkeypatch):
    # The cold-start trace: 400 pass, 800 fail, 600 pass, 700 fail, 650 pass, budget spent.
    def fake_ooc(sources, top, clk_port, mhz, **kw):
        return {"ok": True, "timing_met": mhz <= 660, "synth": {"wns_ns": 0.0}}

    monkeypatch.setattr(vivado, "ooc", fake_ooc)
    r = vivado.find_fmax(["x.sv"], "u", "clk", 400, max_runs=5, tolerance_mhz=10)
    assert [x["clk_mhz"] for x in r["runs"]] == [400, 800, 600, 700, 650]
    assert r["fmax_mhz"] == 650 and r["bracket_mhz"] == [650, 700]
    assert r["bracketed"] is True and r["converged"] is False


# --- the timing verdict: one rule (integ6) ------------------------------------------------

NA_SUMMARY = """| Design Timing Summary
| ---------------------
------------------------------------------------------------------------------------------------

    WNS(ns)      TNS(ns)  TNS Failing Endpoints  TNS Total Endpoints      WHS(ns)      THS(ns)  THS Failing Endpoints  THS Total Endpoints     WPWS(ns)     TPWS(ns)  TPWS Failing Endpoints  TPWS Total Endpoints
    -------      -------  ---------------------  -------------------      -------      -------  ---------------------  -------------------     --------     --------  ----------------------  --------------------
         NA           NA                     NA                   NA           NA           NA                     NA                   NA           NA           NA                      NA                    NA


There are no user specified timing constraints.
"""  # noqa: E501 (verbatim from a Vivado 2023.2 report of a combinational top)


def test_timing_verdict_is_na_only_without_state():
    t = vivado.parse_timing_summary(NA_SUMMARY)
    assert t["wns_ns"] is None and t["timed"] is False
    assert vivado.parse_timing_summary("no table here")["timed"] is None
    comb = {**t, "utilization": {"lut": 113, "ff": 0, "bram_tiles": 0, "uram": 0}}
    assert vivado.timing_verdict(comb) == "n/a"
    assert "harness.md" in vivado.timing_note(comb)
    # registers but nothing timed: a misnamed clock, not a combinational design
    regs = {**t, "utilization": {"lut": 113, "ff": 8, "bram_tiles": 0, "uram": 0}}
    assert vivado.timing_verdict(regs) == "failed" and "clock port" in vivado.timing_note(regs)
    # a report that did not parse is never n/a
    assert vivado.timing_verdict({"wns_ns": None, "timed": None,
                                  "utilization": {"lut": 1, "ff": 0}}) == "failed"
    assert vivado.timing_verdict({"wns_ns": 0.0}) == "met"
    assert vivado.timing_verdict({"wns_ns": -0.1}) == "failed"


# --- the clock search: one directory per probe, a crash is not a bound ------------------


def _fake_ooc_writing(passes_up_to: float, crash_at: set[float] | None = None):
    """A stand-in ooc() that writes a report naming its clock into its workdir."""
    seen: list[Path] = []

    def fake(sources, top, clk_port, mhz, *, workdir=None, **kw):
        wd = Path(workdir)
        wd.mkdir(parents=True, exist_ok=True)
        seen.append(wd)
        if crash_at and mhz in crash_at:
            (wd / "vivado.log").write_text("Segmentation fault\n")
            return {"ok": False, "returncode": 139, "errors": ["ERROR: [Common 17-39] crash"],
                    "workdir": str(wd)}
        (wd / "synth_utilization.rpt").write_text(f"clock {mhz}\n")
        return {"ok": True, "timing_met": mhz <= passes_up_to, "clk_mhz": mhz,
                "synth": {"wns_ns": 1000 / mhz - 1000 / passes_up_to}, "workdir": str(wd)}

    return fake, seen


def test_find_fmax_probes_do_not_share_a_workdir(tmp_path, monkeypatch):
    # Before: every probe wrote into one workdir, so the failing 600 MHz probe's reports
    # replaced the best (450 MHz) run's, and the record's artifacts showed the failure.
    fake, seen = _fake_ooc_writing(450)
    monkeypatch.setattr(vivado, "ooc", fake)
    wd = tmp_path / "wd"
    wd.mkdir()
    (wd / "synth_utilization.rpt").write_text("stale from an older run\n")
    r = vivado.find_fmax(["x.sv"], "u", "clk", 300, max_runs=8, tolerance_mhz=10, workdir=wd)
    assert r["ok"] and len(set(seen)) == len(seen) == len(r["runs"])
    best = r["best"]["clk_mhz"]
    assert r["fmax_mhz"] == best
    # the reports in the search's own workdir are the best probe's, nothing else
    assert (wd / "synth_utilization.rpt").read_text() == f"clock {best}\n"
    assert r["best"]["workdir"] == str(wd.resolve())
    assert Path(r["best"]["probe_workdir"]).name == f"{float(best):g}MHz"


def test_find_fmax_crashed_probe_is_not_a_timing_bound(tmp_path, monkeypatch):
    # Before: a probe that crashed at 600 MHz read as "timing not met" and bracketed
    # fmax in [300, 600) although the unit passes up to 800.
    fake, _ = _fake_ooc_writing(800, crash_at={600})
    monkeypatch.setattr(vivado, "ooc", fake)
    r = vivado.find_fmax(["x.sv"], "u", "clk", 300, workdir=tmp_path / "wd")
    assert r["ok"] is False and r["crashed_mhz"] == 600
    assert "not a timing bound" in r["error"] and "fmax_mhz" not in r
    assert "best" not in r and r["last"]["ok"] is False and r["runs"][-1]["ok"] is False
    assert r["best_so_far"]["clk_mhz"] == 300
    assert (tmp_path / "wd" / "synth_utilization.rpt").read_text() == "clock 300\n"
    # a crash at the start clock is reported the same way, with no best run
    fake, _ = _fake_ooc_writing(800, crash_at={300})
    monkeypatch.setattr(vivado, "ooc", fake)
    r = vivado.find_fmax(["x.sv"], "u", "clk", 300, workdir=tmp_path / "wd2")
    assert r["ok"] is False and r["crashed_mhz"] == 300 and r["best_so_far"] is None
