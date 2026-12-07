"""Guardrails and truth fixes:
- Dossier and query truth fixes (and an unknown landing-spot period)
- Site-level authorization modes (autonomous default vs interactive human gate)
- Page-1 Scope & verification summary (the boundary-and-state section: test_boundary.py)
- `asp results audit-pack` JSON and Markdown bundle
- Non-blocking module-cohesion lint advisories & hwdoc `brief.md` lede span rendering
- Fresh study from `agentsparse-hw-template` passing `asp doc --check` out of the box
"""

from __future__ import annotations

import copy
import json
import subprocess
from pathlib import Path

import pytest

from agentsparse import cli, dossier, guide, hwdoc, lint, results
from agentsparse.dossier import staleness, tradeoff
from agentsparse.dossier.report import Builder
from agentsparse.hwdoc import elab, refs
from agentsparse.hwtools import site as site_mod
from agentsparse.hwtools.site import tool_path

needs_verilator = pytest.mark.skipif(tool_path("verilator") is None,
                                     reason="verilator not found (lint reads its tree)")


@pytest.fixture(autouse=True)
def _clean_env_and_cwd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("ASP_AUTH_MODE", raising=False)
    monkeypatch.delenv("ASP_ROLE", raising=False)
    monkeypatch.delenv("ASP_VARIANT", raising=False)
    site_mod.load_site.cache_clear()
    yield
    site_mod.load_site.cache_clear()


def _git(root: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@t", *args],
        check=True,
        capture_output=True,
    )


def _add_rec(root: Path, **kw) -> dict:
    kw.setdefault("tools", {"t": "1"})
    rec = results.record(root, **kw)
    results.append(root, rec)
    return rec


# ── 1. Dossier and query truth fixes (and the brief's period) ──────────────────────────


def test_b4_single_workload_gate_power_never_divides_by_default_activity(tmp_path: Path):
    root = tmp_path / "pwr"
    root.mkdir()
    (root / "study.toml").write_text(
        '[study]\nname = "pwr"\ntop = "unit"\n[target]\nclk_mhz = 300\n'
    )
    (root / "brief.md").write_text(
        "# pwr\n\n## Unit\nA unit.\n\n## Landing spot\nunknown\n\n"
        "## Questions\n1. Dynamic power across K.\n"
    )
    (root / "contract.md").write_text(
        "# Contract\n\nStatus: **approved** (2026-11-20).\n\n"
        "## 8. Evidence plan\n- Q1: cost at `route_asic` (`power_dyn_w`) at K = 4, 8.\n"
    )
    for k, mw in ((4, 0.0051), (8, 0.0052)):
        _add_rec(
            root,
            link="cost",
            tier="route_asic",
            workload="gate:tb/top",
            params={"K": k, "clk_mhz": 300, "corner": "tt"},
            metrics={"power_dyn_w": (mw, "W"), "activity_coverage": (1.0, "fraction")},
            variant="sparse",
        )
    # Baseline was only measured at default-activity (vectorless), NOT gate:tb/top!
    _add_rec(
        root,
        link="cost",
        tier="route_asic",
        role="baseline",
        workload="default-activity",
        params={"K": 4, "clk_mhz": 300, "corner": "tt"},
        metrics={"power_dyn_w": (0.0020, "W")},
        variant="dense",
    )

    b = Builder(root, lint=False)
    b.build()
    t = b.tradeoff
    assert t is not None
    pcol = [c.metric for c in t.columns].index("power_dyn_w")
    # Baseline cell must NOT be populated from default-activity, and ratios must be empty!
    assert t.cell(0, pcol).value is None
    assert t.cell(1, pcol).ratio == ""
    assert t.cell(2, pcol).ratio == ""

    brief_md = dossier.markdown(dossier.build(root, lint=False).brief)
    assert "×2.55" not in brief_md and "×2.60" not in brief_md
    assert "workload `gate:tb/top` (also recorded: workload `default-activity`)" in brief_md
    # Period after `unknown` landing spot (15_cold_clone_report.md)
    assert "**Landing spot.** unknown. Harness: none" in brief_md


def test_b4_unlike_marks_one_sided_context_params_only():
    cand = {
        "link": "cost",
        "workload": "",
        "tools": {"vivado": "2023.2"},
        "source": {"package": "0.2.0"},
        "params": {"K": 8, "clk_mhz": 300, "LAYERS": "all"},
    }
    base_missing = {
        "link": "cost",
        "workload": "",
        "tools": {"vivado": "2023.2"},
        "source": {"package": "0.2.0"},
        "params": {"K": 8},
    }
    diff = tradeoff.unlike(cand, base_missing, ignore={"K"})
    # A design knob only the candidate has (a top-k study's tie policy) is not a difference.
    assert not any(d.startswith("LAYERS") for d in diff)
    assert tradeoff.unlike({**cand, "params": {"K": 8, "tie": "low_index"}},
                           {**base_missing, "params": {"K": 8}}, ignore={"K"}) == []
    # A context key (clock, memory, corner) stated on one side only is.
    assert "clk_mhz = 300 against unstated" in diff
    assert tradeoff.unlike({**cand, "params": {"K": 8, "memory": "hbm_u280"}}, base_missing,
                           ignore={"K"}) == ["memory = hbm_u280 against unstated"]
    assert tradeoff.unlike({**cand, "params": {"K": 8}},
                           {**base_missing, "params": {"K": 8, "corner": "ss"}},
                           ignore={"K"}) == ["corner = unstated against ss"]
    # Both sides state a design knob with different values: unlike.
    assert tradeoff.unlike({**cand, "params": {"K": 8, "LAYERS": "all"}},
                           {**base_missing, "params": {"K": 8, "LAYERS": "one"}},
                           ignore={"K"}) == ["LAYERS = all against one"]

    # Equivalent clock under CLK_MHZ vs clk_mhz is NOT flagged as unlike
    base_same_clk = {
        **base_missing,
        "params": {"K": 8, "CLK_MHZ": 300.0, "LAYERS": "all"},
    }
    assert tradeoff.unlike(cand, base_same_clk, ignore={"K"}) == []


def test_unlike_compares_the_framework_release_not_its_commit():
    rec = {"link": "cost", "workload": "", "tools": {}, "params": {"K": 8}}
    a = {**rec, "source": {"package": "0.2.0.dev0+1a2b3c4"}}
    b = {**rec, "source": {"package": "0.2.0.dev0"}}
    c = {**rec, "source": {"package": "0.2.0.dev0+1234567.dirty"}}
    d = {**rec, "source": {"package": "0.3.0+1234567"}}
    assert tradeoff.unlike(a, b, ignore={"K"}) == []
    assert tradeoff.unlike(a, c, ignore={"K"}) == []
    assert tradeoff.unlike(d, a, ignore={"K"}) == ["agentsparse 0.3.0 against 0.2.0.dev0"]


def test_b5_cited_failed_records_never_corrupt_self_ok_fidelity_or_baseline(tmp_path: Path):
    root = tmp_path / "b5"
    root.mkdir()
    (root / "study.toml").write_text(
        '[study]\nname = "b5"\ntop = "unit"\n[target]\nclk_mhz = 300\n'
    )
    (root / "brief.md").write_text("# b5\n\n## Unit\nU.\n\n## Questions\n1. LUT at K = 4, 8.\n")
    (root / "contract.md").write_text(
        "# C\n\nStatus: **approved**.\n\n"
        "## 8. Evidence plan\n- Q1: cost at `route_fpga` (`lut`) at K = 4, 8.\n"
    )
    _add_rec(root, link="cost", tier="synth_fpga", params={"K": 4, "clk_mhz": 300},
             metrics={"lut": 100}, variant="v")
    _add_rec(root, link="cost", tier="route_fpga", params={"K": 4, "clk_mhz": 300},
             metrics={"lut": 100}, variant="v")
    _add_rec(root, link="cost", tier="route_fpga", role="baseline",
             params={"K": 4, "clk_mhz": 300}, metrics={"lut": 80}, variant="base")

    # K = 8 failed route_fpga AND a broken baseline run failed route_fpga; both cited
    bad_cand = _add_rec(
        root, link="cost", tier="route_fpga", params={"K": 8, "clk_mhz": 300},
        metrics={"lut": 9000}, variant="v", ok=False,
    )
    _add_rec(root, link="cost", tier="synth_fpga", params={"K": 8, "clk_mhz": 300},
             metrics={"lut": 110}, variant="v")
    bad_base = _add_rec(
        root, link="cost", tier="route_fpga", role="baseline",
        params={"K": 8, "clk_mhz": 300}, metrics={"lut": 1}, variant="base", ok=False,
    )
    (root / "decisions.md").write_text(
        f"# Decisions\n\n## 2026-11-20: K=8 failed\n"
        f"Candidate `{bad_cand['id']}` and baseline `{bad_base['id']}` failed.\n"
    )

    b = Builder(root, lint=False)
    audit_md = dossier.markdown(b.build())
    # self.ok contains strictly ok: True records — never coerced ok: False copies!
    assert all(r["ok"] and r["id"] not in b.negative for r in b.ok)
    # Tier fidelity (synth_fpga ÷ route_fpga) only pairs K=4 (100/100 = ×1), never K=8's 9000!
    fid_sec = audit_md.split("## 6. Tier fidelity")[1].split("## 7.")[0]
    assert "| lut | `synth_fpga` | `route_fpga` | 1 | ×1 |" in fid_sec
    # Failed baseline (lut=1) is never used as a denominator!
    assert "×9000" not in audit_md and "9e+03" not in audit_md
    # The health text says what the tables do: the candidate shown, the baseline left out.
    flat = " ".join(audit_md.split())
    assert "1 failed candidate run(s) the author cites are shown as negative results" in flat
    assert ("1 failed baseline run(s) the author cites are left out of the tables" in flat)


def test_b10_b16_b17_query_link_multiunit_tiebreak_and_numeric_params():
    base_template = {
        "schema": 1,
        "id": "20261120T120000-000001",
        "ts": "2026-11-20T12:00:00-0500",
        "study": "s",
        "visibility": "open",
        "unit": "u_a",
        "role": "candidate",
        "params": {"K": 8, "clk_mhz": 300},
        "harness": "operator",
        "workload": "",
        "link": "behaviour",
        "tier": "sim_rtl",
        "estimated": False,
        "ok": True,
        "metrics": {"cycles": {"value": 100, "unit": "cycles"}},
        "tools": {},
        "source": {"commit": "a", "dirty": False, "package": "0.2"},
    }

    def mk(rid: str, **over) -> dict:
        r = copy.deepcopy(base_template)
        r["id"] = f"20261120T120000-{rid}"
        r.update(over)
        return r

    # 1. Link separation: function record at sim_rtl does NOT pair with behaviour baseline
    fn_cand = mk("000001", link="function", metrics={"cycles": {"value": 50, "unit": "cycles"}})
    beh_base = mk("000002", role="baseline", link="behaviour",
                  metrics={"cycles": {"value": 100, "unit": "cycles"}})
    assert results.vs_baseline([fn_cand, beh_base], "cycles")[0]["baseline_id"] == ""
    assert results.fidelity(
        [fn_cand, mk("000003", link="behaviour", tier="fpga")], "cycles", "sim_rtl", "fpga"
    ) == []

    # 2. Multi-unit isolation: u_b must NOT fall back to candidate unit u_a's own baseline
    ua_cand = mk("000010", unit="u_a", role="candidate")
    ua_base = mk("000011", unit="u_a", role="baseline",
                 metrics={"cycles": {"value": 200, "unit": "cycles"}})
    ub_cand = mk("000012", unit="u_b", role="candidate")
    pairs = {p["unit"]: p for p in results.vs_baseline([ua_cand, ua_base, ub_cand], "cycles")}
    assert pairs["u_a"]["baseline_id"] == ua_base["id"]
    assert pairs["u_b"]["baseline_id"] == ""

    # 3. Dedicated reference baseline (not in cand_units) STILL pairs across units
    ref_base = mk("000013", unit="op_passthrough", role="baseline",
                  metrics={"cycles": {"value": 250, "unit": "cycles"}})
    pairs2 = {p["unit"]: p for p in results.vs_baseline([ub_cand, ref_base], "cycles")}
    assert pairs2["u_b"]["baseline_id"] == ref_base["id"]

    # 4. B16 + B17: 1-second timestamp tie keeps LAST record in file; 300 == 300.0
    b_old = mk("000020", role="baseline", params={"K": 8, "clk_mhz": 300.0},
               metrics={"cycles": {"value": 500, "unit": "cycles"}})
    b_new = mk("000021", role="baseline", params={"K": 8, "clk_mhz": 300.0},
               metrics={"cycles": {"value": 200, "unit": "cycles"}})
    (row,) = results.vs_baseline([ua_cand, b_old, b_new], "cycles")
    assert row["baseline_id"] == b_new["id"] and row["ratio"] == pytest.approx(0.5)


def test_b18_staleness_tracks_rsp_policy_operator_and_ignores_study_units(tmp_path: Path):
    root = tmp_path / "st"
    (root / "hw" / "rtl").mkdir(parents=True)
    (root / "model").mkdir()
    (root / "hw" / "rtl" / "u_a.sv").write_text("module u_a; endmodule\n")
    (root / "hw" / "rtl" / "u_b.sv").write_text("module u_b; endmodule\n")
    (root / "model" / "config.py").write_text('PARAMS = {"N": 8}\n')
    toml_base = (
        '[study]\nname = "st"\ntop = "u_a"\nunits = ["u_a"]\n'
        '[harness]\nname = "operator"\n'
    )
    (root / "study.toml").write_text(toml_base)
    _git(root, "init", "-q")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "init")

    r_ua_beh = _add_rec(
        root, unit="u_a", link="behaviour", tier="sim_rtl",
        params={"N": 8, "memory": "hbm_u280_banks2"}, metrics={"cycles": 10},
    )
    r_ub_beh = _add_rec(
        root, unit="u_b", link="behaviour", tier="sim_rtl",
        params={"N": 8, "memory": "hbm_u280_banks2"}, metrics={"cycles": 20},
    )
    r_ua_cost = _add_rec(
        root, unit="u_a", link="cost", tier="synth_fpga",
        params={"N": 8, "clk_mhz": 300}, metrics={"lut": 50},
    )
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "recs")

    def stale_ids() -> set[str]:
        rows = results.load(root)
        chk = staleness.Checker(root, rows)
        try:
            return {r["id"] for r in rows if chk.check(r).stale}
        finally:
            chk.close()

    # Editing [study] units stales nothing
    (root / "study.toml").write_text(toml_base.replace('["u_a"]', '["u_a", "u_b"]'))
    _git(root, "commit", "-qam", "units")
    assert stale_ids() == set()

    # Editing [harness.operator.u_b] stales ONLY u_b's operator behaviour record
    (root / "study.toml").write_text(
        (root / "study.toml").read_text()
        + '\n[harness.operator.u_b]\ndescriptor = "model/ub_desc.py"\n'
    )
    _git(root, "commit", "-qam", "op_ub")
    assert stale_ids() == {r_ub_beh["id"]}

    # Editing [harness] rsp_policy stales behaviour sim_rtl records, not synth_fpga cost
    (root / "study.toml").write_text(
        toml_base.replace('name = "operator"', 'name = "operator"\nrsp_policy = "round_robin"')
    )
    _git(root, "commit", "-qam", "rsp")
    assert stale_ids() == {r_ua_beh["id"], r_ub_beh["id"]}
    assert r_ua_cost["id"] not in stale_ids()


# ── 2. Site-Level Authorization Modes (autonomous vs interactive) ────────────────────────


def _guide_study(tmp_path: Path, status: str, extra_contract: str = "") -> Path:
    root = tmp_path / "gs"
    (root / "model").mkdir(parents=True)
    (root / "hw" / "rtl").mkdir(parents=True)
    (root / "study.toml").write_text(
        '[study]\nname = "gs"\ntop = "u_top"\n[target]\nclk_mhz = 300\nasic = "none"\n'
    )
    (root / "model" / "config.py").write_text('PARAMS = {"W": 8}\n')
    (root / "brief.md").write_text(
        "# gs\n\n## Unit\nAdd.\n\n## Landing spot\nunknown\n\n## Workload\nunknown\n\n"
        "## Baseline\nunknown\n\n## Questions\n1. LUT at 300 MHz.\n\n"
        "## Limits\nStop at `synth_fpga`.\n"
    )
    (root / "contract.md").write_text(
        f"# Contract\n\nStatus: **{status}**\n\n"
        "## 1. Restatement\n1+1=2.\n\n## 2. Interface\na,b->y.\n\n"
        "## 3. Data formats\nu8.\n\n## 4. Parameters\nW=8.\n\n"
        "## 5. Assumptions invented\n- Unsigned (*provisional*).\n\n"
        "## 6. Correctness definition\ny=a+b.\n\n"
        "## 7. Module plan\n- `u_top`: adder; golden `model/u.py::add`\n\n"
        "## 8. Evidence plan\n- Q1: cost at `synth_fpga`, metrics `lut`, `ff`.\n"
        + extra_contract
    )
    (root / "hw" / "rtl" / "u_top.sv").write_text(
        "// Module: u_top\n// Function: Add.\n// Golden: model/u.py::add\n"
        "// Latency: combinational\n// Interfaces: none\n// Parameters: none\n"
        "module u_top; endmodule\n"
    )
    return root


def test_site_authorization_autonomous_vs_interactive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    root = _guide_study(tmp_path, status="approved-by-agent")
    site_file = tmp_path / "site.json"
    site_file.write_text("{}\n")
    monkeypatch.setenv("AGENTSPARSE_SITE", str(site_file))
    site_mod.load_site.cache_clear()

    # Default is interactive (the researcher approves): approved-by-agent blocks
    assert site_mod.authorization_mode() == "interactive"
    steps_default = guide.steps(guide.read(root, lint=False))
    assert steps_default[0].phase == "contract" and steps_default[0].blocking
    # it says how a site delegates approval, and does not assume no hardware exists yet
    assert '"authorization": "autonomous"' in steps_default[0].why
    assert "ASP_AUTH_MODE=autonomous" in steps_default[0].why
    assert "before writing hardware" not in steps_default[0].why

    # Autonomous in site.json: approved-by-agent passes the pre-RTL gate
    site_file.write_text('{"authorization": "autonomous"}\n')
    site_mod.load_site.cache_clear()
    assert site_mod.authorization_mode() == "autonomous"
    steps_auto = guide.steps(guide.read(root, lint=False))
    assert steps_auto[0].phase != "contract" and not steps_auto[0].blocking

    # Interactive in site.json: approved-by-agent blocks at [contract]
    site_file.write_text('{"authorization": "interactive"}\n')
    site_mod.load_site.cache_clear()
    assert site_mod.authorization_mode() == "interactive"
    st_inter = guide.read(root, lint=False)
    steps_inter = guide.steps(st_inter)
    assert len(steps_inter) == 1
    assert steps_inter[0].phase == "contract"
    assert steps_inter[0].blocking and steps_inter[0].gate == "researcher"
    assert "blocked in interactive mode" in guide.render(st_inter, steps_inter)

    # $ASP_AUTH_MODE overrides site.json
    monkeypatch.setenv("ASP_AUTH_MODE", "autonomous")
    assert site_mod.authorization_mode() == "autonomous"
    assert not guide.steps(guide.read(root, lint=False))[0].blocking

    # Once human sets Status: approved, interactive mode unblocks Phase 5
    monkeypatch.setenv("ASP_AUTH_MODE", "interactive")
    (root / "contract.md").write_text(
        (root / "contract.md").read_text().replace("approved-by-agent", "approved")
    )
    assert not guide.steps(guide.read(root, lint=False))[0].blocking

    # Invalid mode raises ValueError directly and blocks safely in guide.read
    monkeypatch.setenv("ASP_AUTH_MODE", "bogus-mode")
    with pytest.raises(ValueError, match="unknown authorization mode"):
        site_mod.authorization_mode()
    bad_steps = guide.steps(guide.read(root, lint=False))
    assert bad_steps[0].blocking and "bogus-mode" in bad_steps[0].why


# ── 3. Page-1 Scope & Verification + audit-pack ──────────────────────────────────────────


def test_results_audit_pack_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    root = _guide_study(
        tmp_path,
        status="approved",
        extra_contract="\n## 9. Boundary and state\n- **Inside:** the adder.\n",
    )
    r1 = _add_rec(
        root, unit="u_top", link="cost", tier="synth_fpga",
        params={"W": 8, "clk_mhz": 300}, metrics={"lut": 45, "ff": 32},
    )
    r_ret = _add_rec(
        root, unit="u_top", link="cost", tier="synth_fpga",
        params={"W": 16, "clk_mhz": 300}, metrics={"lut": 99},
    )
    results.retract(root, [r_ret["id"]], "wrong width")

    assert cli.main(["-C", str(root), "results", "audit-pack", "--json"]) == 0
    pack = json.loads(capsys.readouterr().out)
    assert pack["study"]["name"] == "gs"
    assert pack["counts"]["retracted"] == 1
    assert pack["counts"]["unpaired_candidates"] == 1
    assert any(p["id"] == r1["id"] for p in pack["page1_records"])
    assert pack["hardware"]["module_count"] == 1 and pack["hardware"]["total_loc"] > 0
    assert len(pack["checklist"]) >= 5
    assert pack["study"]["boundary"]["inside"] == "the adder."

    out_md = tmp_path / "pack.md"
    assert cli.main(["-C", str(root), "results", "audit-pack", "--out", str(out_md)]) == 0
    capsys.readouterr()
    md = out_md.read_text()
    assert "# Audit pack: gs" in md
    assert "## 1. Active Page-1 & verdict records" in md
    assert "## 4. Adversarial re-derivation checklist" in md
    assert "wrong width" in md


def test_audit_pack_refuses_private_studies_like_export(tmp_path: Path,
                                                         capsys: pytest.CaptureFixture[str]):
    root = _guide_study(tmp_path, status="approved")
    toml = root / "study.toml"
    toml.write_text(toml.read_text().replace('top = "u_top"\n',
                                             'top = "u_top"\nvisibility = "private"\n'))
    _add_rec(root, unit="u_top", link="cost", tier="synth_fpga",
             params={"W": 8, "clk_mhz": 300}, metrics={"lut": 45})
    capsys.readouterr()
    assert cli.main(["-C", str(root), "results", "export", "--out",
                     str(tmp_path / "x.jsonl")]) == 1
    export_err = capsys.readouterr().err
    out = tmp_path / "pack.json"
    for argv in (["--json"], ["--out", str(out)], ["--records", str(root)],
                 ["--records", str(root / "results" / "records.jsonl"), "--json"]):
        assert cli.main(["-C", str(root), "results", "audit-pack", *argv]) == 1, argv
        err = capsys.readouterr()
        assert "refusing to bundle" in err.err and "--allow-private" in err.err
        assert err.out == ""
    assert "--allow-private" in export_err
    assert not out.exists()
    assert cli.main(["-C", str(root), "results", "audit-pack", "--json",
                     "--allow-private"]) == 0
    assert json.loads(capsys.readouterr().out)["study"]["visibility"] == "private"
    # Private records in an open study's file are refused too.
    open_root = _guide_study(tmp_path / "o", status="approved")
    rec = results.record(open_root, unit="u_top", link="cost", tier="synth_fpga",
                         params={"W": 8, "clk_mhz": 300}, metrics={"lut": 45},
                         tools={"t": "1"})
    rec["visibility"] = "private"  # written by hand: append() refuses it in an open study
    rfile = open_root / "results" / "records.jsonl"
    rfile.parent.mkdir(parents=True, exist_ok=True)
    rfile.write_text(json.dumps(rec) + "\n")
    capsys.readouterr()
    assert cli.main(["-C", str(open_root), "results", "audit-pack", "--json"]) == 1
    # A records path with nothing behind it is a usage error, not an empty pack.
    assert cli.main(["results", "audit-pack", "--records",
                     str(tmp_path / "nowhere" / "r.jsonl")]) == 2


def test_audit_pack_scrubs_absolute_home_paths(tmp_path: Path,
                                               capsys: pytest.CaptureFixture[str]):
    root = _guide_study(tmp_path, status="approved")
    note = (f"spec {root.resolve()}/eval/spec_eval.json; dump "
            "/home/someone/flows/orfs/run/dump.vcd and /Users/other/x.log")
    _add_rec(root, unit="u_top", link="cost", tier="synth_fpga",
             params={"W": 8, "clk_mhz": 300}, metrics={"lut": 45}, note=note)
    capsys.readouterr()
    assert cli.main(["-C", str(root), "results", "audit-pack", "--json"]) == 0
    text = capsys.readouterr().out
    pack = json.loads(text)
    notes = [r["note"] for r in pack["page1_records"]] + [
        u.get("note", "") for u in pack["unpaired_candidates"]]
    assert any("spec eval/spec_eval.json" in n for n in notes), notes
    assert "/home/" not in text and "/Users/" not in text and str(root) not in text
    assert "~/flows/orfs/run/dump.vcd" in text
    md = tmp_path / "pack.md"
    assert cli.main(["-C", str(root), "results", "audit-pack", "--out", str(md)]) == 0
    assert "/home/" not in md.read_text() and str(root) not in md.read_text()


# ── 4. Module-Cohesion Lint Advisory, hwdoc Brief Lede, & Template `doc --check` ─────────


@needs_verilator
def test_lint_cohesion_advisories_are_non_blocking(tmp_path: Path):
    root = tmp_path / "frag"
    rtl = root / "hw" / "rtl"
    (rtl / "gen").mkdir(parents=True)
    (rtl / "gen" / "params.svh").write_text("// GENERATED\n`define W 8\n")
    (root / "model").mkdir()
    (root / "model" / "config.py").write_text('PARAMS = {"W": 8}\n')
    (root / "study.toml").write_text('[study]\nname = "frag"\ntop = "u_top"\n')

    # Create 10 leaf modules + 1 non-top structural shell `mid_shell` + 1 top = 12 modules (> 10)
    model_fns = []
    test_fns = ["from frag import *"]
    walk_secs = ["# Walkthrough"]
    for i in range(10):
        m = f"leaf_{i}"
        (rtl / f"{m}.sv").write_text(
            f"// Module:     {m}\n"
            f"// Function:   Pass {i}.\n"
            f"// Golden:     model/frag.py::{m}\n"
            f"// Latency:    0 (combinational)\n"
            f"// Interfaces: io [level]: a, y\n"
            f"// Parameters: none\n\n"
            f"module {m} (\n    input  logic a,\n    output logic y\n);\n"
            f"  assign y = a;\nendmodule\n"
        )
        (root / "tb" / m).mkdir(parents=True)
        (root / "tb" / m / f"test_{m}.py").write_text(
            f"from frag import {m}\ndef test_x():\n    assert {m}(1) == 1\n"
        )
        model_fns.append(f"def {m}(a):\n    return a\n")
        test_fns.append(f"def test_{m}():\n    assert {m}(0) == 0\n")
        walk_secs.append(f"## {m}\nCombinational.\n")

    # Non-top zero-logic structural shell (like as_front / as_back)
    insts = "\n".join(f"  leaf_{i} u_{i} (.a(a), .y(w_{i}));" for i in range(10))
    wires = "\n".join(f"  logic w_{i};" for i in range(10))
    (rtl / "mid_shell.sv").write_text(
        "// Module:     mid_shell\n"
        "// Function:   Intermediate wiring shell.\n"
        "// Golden:     none (structural)\n"
        "// Latency:    0 (combinational)\n"
        "// Interfaces: io [level]: a, y\n"
        "// Parameters: none\n\n"
        f"module mid_shell (\n    input  logic a,\n    output logic y\n);\n"
        f"{wires}\n{insts}\n  assign y = w_0;\nendmodule\n"
    )
    walk_secs.append("## mid_shell\nCombinational.\n")

    (rtl / "u_top.sv").write_text(
        "// Module:     u_top\n"
        "// Function:   Top wrapper.\n"
        "// Golden:     none (structural)\n"
        "// Latency:    0 (combinational)\n"
        "// Interfaces: io [level]: a, y\n"
        "// Parameters: none\n\n"
        "module u_top (\n    input  logic a,\n    output logic y\n);\n"
        "  mid_shell u_mid (\n      .a(a),\n      .y(y)\n  );\n"
        "endmodule\n"
    )
    walk_secs.append("## u_top\nCombinational.\n")

    (root / "model" / "frag.py").write_text("\n".join(model_fns))
    (root / "model" / "test_frag.py").write_text("\n".join(test_fns))
    (root / "walkthrough.md").write_text("\n\n".join(walk_secs))

    rep = lint.lint_study(root, run_tools=False)
    assert rep.ok and rep.unwaived == []
    assert not any("spans" in n or "module target" in n for n in rep.notes), rep.notes
    assert any("`mid_shell` is a non-top structural module" in n
               and "Keep it when its children are the parts of one functional block" in n
               and "prefer flat" not in n for n in rep.notes)
    assert not any("`u_top` is a non-top" in n for n in rep.notes)

    # No module-count target anywhere: not an asp next step, not on page one.
    (root / "brief.md").write_text(
        "# frag\n\n## Unit\nPass.\n\n## Landing spot\nunknown\n\n## Workload\nunknown"
        "\n\n## Baseline\nunknown\n\n## Questions\n1. LUT.\n\n## Limits\nStop at "
        "`synth_fpga`.\n")
    (root / "contract.md").write_text(
        "# Contract\n\nStatus: **approved**\n\n## 1. Restatement\nx\n\n"
        "## 2. Interface\nx\n\n## 3. Data formats\nx\n\n## 4. Parameters\nx\n\n"
        "## 5. Assumptions invented\n- none\n\n## 6. Correctness definition\nx\n\n"
        "## 7. Module plan\n" + "".join(f"- `leaf_{i}`\n" for i in range(10))
        + "- `mid_shell`\n- `u_top`\n\n## 8. Evidence plan\n- Q1: cost at "
        "`synth_fpga`, metric `lut`.\n\n## 9. Boundary and state\n"
        "- `max_modules`: 4\n- `ff_budget`: 100\n")
    found = guide.steps(guide.read(root, lint=False))
    assert not any("odule count" in s.title for s in found), [s.title for s in found]
    d = dossier.build(root, lint=False)
    for text in (dossier.markdown(d.brief), dossier.markdown(d.audit)):
        assert "max_modules" not in text and "module cohesion" not in text
        assert "Module count" not in text


def test_hwdoc_brief_lede_suppresses_unresolved_badge():
    res = refs.Resolver(
        modules={"topk_matvec": "#m-topk_matvec"},
        params={"DATA_W": refs.Target("", "parameter DATA_W")},
    )
    probs: list[refs.Unresolved] = []
    html = refs.inline(
        "Compute `down_proj` on `DATA_W`-bit lanes in `topk_matvec` (`other.md`).",
        res,
        None,
        "overview",
        probs,
        report_unresolved=False,
    )
    assert probs == []
    assert 'class="unresolved"' not in html
    assert "<code>down_proj</code>" in html
    assert "<code>other.md</code>" in html
    assert 'href="#m-topk_matvec"' in html


@pytest.mark.skipif(not elab.yosys_binary(), reason="yosys not installed")
def test_fresh_template_study_passes_asp_doc_check(tmp_path: Path):
    work_tpl = Path(__file__).resolve().parents[2] / "agentsparse-hw-template"
    if not work_tpl.is_dir():
        from agentsparse.flow.new import NewError, template_dir

        try:
            work_tpl = template_dir(None)
        except NewError as exc:
            pytest.skip(f"no study template: {exc}")
    study = tmp_path / "fresh"
    assert (
        cli.main(
            ["new", str(study), "--flavor", "rtl", "--template", str(work_tpl), "--no-git"]
        )
        == 0
    )
    assert cli.main(["-C", str(study), "doc", "--check", "--no-stale"]) == 0
    site = hwdoc.build_study(study, check_stale=False)
    assert site.problems == []


# ── 5. Page-1 Dossier Adversarial Audit Fixes (D1–D4 + Hold/DRC Violation Guard) ─────────


def test_d1_dirty_baseline_propagates_degree_mark_to_range_and_ratio_cells(tmp_path: Path):
    root = tmp_path / "d1"
    root.mkdir()
    (root / "study.toml").write_text('[study]\nname = "d1"\ntop = "u"\n[target]\nclk_mhz = 300\n')
    (root / "brief.md").write_text("# d1\n\n## Unit\nU.\n\n## Questions\n1. Area.\n")
    (root / "contract.md").write_text(
        "# C\n\nStatus: **approved**\n\n## 8. Evidence plan\n"
        "- Q1: cost at `route_asic` (`area_um2`) at K = 4, 8.\n"
    )
    _git(root, "init", "-q")
    _git(root, "add", ".")
    _git(root, "commit", "-qam", "init")

    # K = 4 has clean candidate + clean baseline (1000 um2)
    _add_rec(
        root,
        unit="u",
        variant="cand",
        link="cost",
        tier="route_asic",
        params={"K": 4, "clk_mhz": 300, "corner": "tt"},
        metrics={"area_um2": (2400.0, "um2")},
    )
    _add_rec(
        root,
        unit="u",
        variant="dense",
        role="baseline",
        link="cost",
        tier="route_asic",
        params={"K": 4, "clk_mhz": 300, "corner": "tt"},
        metrics={"area_um2": (1000.0, "um2")},
    )
    # K = 8 has clean candidate + DIRTY baseline (1100 um2 -> baseline cell is a range 1,000–1,100)
    _add_rec(
        root,
        unit="u",
        variant="cand",
        link="cost",
        tier="route_asic",
        params={"K": 8, "clk_mhz": 300, "corner": "tt"},
        metrics={"area_um2": (2530.0, "um2")},
    )
    dirty_base = results.record(
        root,
        unit="u",
        variant="dense",
        role="baseline",
        link="cost",
        tier="route_asic",
        params={"K": 8, "clk_mhz": 300, "corner": "tt"},
        metrics={"area_um2": (1100.0, "um2")},
        tools={"t": "1"},
    )
    dirty_base["source"]["dirty"] = True
    results.append(root, dirty_base)

    d = dossier.build(root, lint=False)
    brief = dossier.markdown(d.brief)
    base_row = next(ln for ln in brief.splitlines() if ln.startswith("| Baseline"))
    k4_row = next(ln for ln in brief.splitlines() if ln.startswith("| K = 4 |"))
    k8_row = next(ln for ln in brief.splitlines() if ln.startswith("| K = 8 |"))
    assert "1 in the table, marked °" in brief
    assert "1,000–1,100°" in base_row, base_row
    assert "°" not in k4_row, k4_row
    assert "2,530 (×2.30)°" in k8_row, k8_row
    assert "° recorded from a modified working tree" in brief


def test_d2_asic_column_never_mixes_tt_and_ss_corners(tmp_path: Path):
    root = tmp_path / "d2"
    root.mkdir()
    (root / "study.toml").write_text('[study]\nname = "d2"\ntop = "u"\n[target]\nclk_mhz = 300\n')
    (root / "brief.md").write_text("# d2\n\n## Unit\nU.\n\n## Questions\n1. Area and power.\n")
    (root / "contract.md").write_text(
        "# C\n\nStatus: **approved**\n\n## 8. Evidence plan\n"
        "- Q1: cost at `route_asic` (`area_um2`, `power_dyn_w`) at K = 4, 8.\n"
    )
    # K = 4 has TT first, then newer SS; K = 8 has only TT
    for k, tt_c, tt_b in ((4, 3004.0, 1241.0), (8, 3020.0, 1241.0)):
        _add_rec(
            root,
            unit="u",
            variant="cand",
            link="cost",
            tier="route_asic",
            workload="gate:tb/u",
            params={"K": k, "clk_mhz": 300, "corner": "tt"},
            metrics={"area_um2": (tt_c, "um2"), "power_dyn_w": (0.00282, "W")},
        )
        _add_rec(
            root,
            unit="u",
            variant="dense",
            role="baseline",
            link="cost",
            tier="route_asic",
            workload="gate:tb/u",
            params={"K": k, "clk_mhz": 300, "corner": "tt"},
            metrics={"area_um2": (tt_b, "um2"), "power_dyn_w": (0.00157, "W")},
        )
    # Newer SS records at K = 4 must NOT overwrite K = 4 into SS while K = 8 stays TT
    _add_rec(
        root,
        unit="u",
        variant="cand",
        link="cost",
        tier="route_asic",
        workload="gate:tb/u",
        params={"K": 4, "clk_mhz": 300, "corner": "ss"},
        metrics={"area_um2": (3020.0, "um2"), "power_dyn_w": (0.00224, "W")},
    )
    _add_rec(
        root,
        unit="u",
        variant="dense",
        role="baseline",
        link="cost",
        tier="route_asic",
        workload="gate:tb/u",
        params={"K": 4, "clk_mhz": 300, "corner": "ss"},
        metrics={"area_um2": (1245.0, "um2"), "power_dyn_w": (0.00124, "W")},
    )

    brief = dossier.markdown(dossier.build(root, lint=False).brief)
    base_row = next(ln for ln in brief.splitlines() if ln.startswith("| Baseline"))
    k4_row = next(ln for ln in brief.splitlines() if ln.startswith("| K = 4 |"))
    assert "1,241–1,245" not in base_row, base_row
    assert "| 1,241 |" in base_row
    assert "3,004 (×2.42)" in k4_row, k4_row
    assert "corner = tt (also recorded: corner = ss)" in brief


def test_d3_d4_multiunit_q_summary_baseline_and_tb_params_on_cost(tmp_path: Path):
    root = tmp_path / "d34"
    root.mkdir()
    (root / "study.toml").write_text(
        '[study]\nname = "d34"\nflavor = "rtl"\ntop = "call1"\nunits = ["call1", "call2"]\n'
        "[target]\nclk_mhz = 300\n"
    )
    (root / "hw" / "rtl").mkdir(parents=True)
    for m in ("call1", "call2", "sub_sel"):
        (root / "hw" / "rtl" / f"{m}.sv").write_text(
            f"// Purpose: {m}\n// Golden: none (structural)\nmodule {m}(); endmodule\n"
        )
    (root / "brief.md").write_text(
        "# d34\n\n## Unit\nTwo units.\n\n## Questions\n"
        "1. Bit-exact on captured data.\n"
        "2. Cost in LUT at 300 MHz.\n"
    )
    (root / "contract.md").write_text(
        "# C\n\nStatus: **approved**\n\n## 8. Evidence plan\n"
        "- Q1: function at `sim_rtl` (`bit_exact`, `vectors`) at TB_DATA = 1, B = 8, 16.\n"
        "- Q2: cost at `route_fpga` (`lut`, `ff`) at B = 8.\n"
    )
    # Function records at TB_DATA = 1 (plus submodule baseline with vectors = 51)
    for b_val in (8, 16):
        _add_rec(
            root,
            unit="call1",
            variant="sparse",
            link="function",
            tier="sim_rtl",
            params={"B": b_val, "TB_DATA": 1},
            metrics={
                "bit_exact": (True, "bool"),
                "vectors": (64, "count"),
                "bytes_read": (1024 * b_val, "bytes"),
            },
        )
        _add_rec(
            root,
            unit="call1",
            variant="dense",
            role="baseline",
            link="function",
            tier="sim_rtl",
            params={"B": b_val, "TB_DATA": 1},
            metrics={
                "bit_exact": (True, "bool"),
                "vectors": (64, "count"),
                "bytes_read": (32768, "bytes"),
            },
        )
    _add_rec(
        root,
        unit="sub_sel",
        variant="dense",
        role="baseline",
        link="function",
        tier="sim_rtl",
        params={"B": 8, "TB_DATA": 1},
        metrics={"bit_exact": (True, "bool"), "vectors": (51, "count")},
    )
    # Cost records carry TB_DATA = 0 (default config) for call1 AND call2
    _add_rec(
        root,
        unit="call1",
        variant="sparse",
        link="cost",
        tier="route_fpga",
        params={"B": 8, "TB_DATA": 0, "clk_mhz": 300},
        metrics={"lut": (4992, "count"), "ff": (2348, "count")},
    )
    _add_rec(
        root,
        unit="call1",
        variant="dense",
        role="baseline",
        link="cost",
        tier="route_fpga",
        params={"B": 8, "TB_DATA": 0, "clk_mhz": 300},
        metrics={"lut": (4382, "count"), "ff": (2077, "count")},
    )
    _add_rec(
        root,
        unit="call2",
        variant="dense",
        role="baseline",
        link="cost",
        tier="route_fpga",
        params={"B": 8, "TB_DATA": 0, "clk_mhz": 300},
        metrics={"lut": (1342, "count"), "ff": (611, "count")},
    )

    brief = dossier.markdown(dossier.build(root, lint=False).brief)
    # D4: LUT and FF columns appear on Page 1 despite fixed TB_DATA = 1 from Q1
    b8_row = next(ln for ln in brief.splitlines() if ln.startswith("| B = 8 |"))
    assert "4,992 (×1.14)" in b8_row and "2,348 (×1.13)" in b8_row, b8_row
    # D3: Q1 & Q2 baselines never pool sub_sel (51) or call2 (1,342 LUT / 611 FF)
    q1 = next(ln for ln in brief.splitlines() if ln.startswith("| Q1 |"))
    q2 = next(ln for ln in brief.splitlines() if ln.startswith("| Q2 |"))
    assert "51–64" not in q1 and "against 64 for the baseline" in q1, q1
    assert "1,342" not in q2 and "4,992 against 4,382 for the baseline" in q2, q2


def test_historic_hold_or_drc_violation_treated_as_failed_in_dossier(tmp_path: Path):
    root = tmp_path / "hold"
    root.mkdir()
    (root / "study.toml").write_text(
        '[study]\nname = "hold"\ntop = "u"\n[target]\nclk_mhz = 300\n'
    )
    (root / "brief.md").write_text("# hold\n\n## Unit\nU.\n\n## Questions\n1. Area.\n")
    (root / "contract.md").write_text(
        "# C\n\nStatus: **approved**\n\n## 8. Evidence plan\n"
        "- Q1: cost at `route_asic` (`area_um2`) at K = 4, 6, 8.\n"
    )
    for k in (4, 6):
        _add_rec(
            root,
            unit="u",
            variant="exact",
            role="baseline",
            link="cost",
            tier="route_asic",
            params={"K": k, "clk_mhz": 300},
            metrics={"area_um2": (100.0, "um2"), "whs_ps": (12.0, "ps"),
                     "drc_violations": (0, "count")},
        )
    # K = 4: clean passing record
    _add_rec(
        root,
        unit="u",
        variant="approx",
        link="cost",
        tier="route_asic",
        params={"K": 4, "clk_mhz": 300},
        metrics={"area_um2": (95.0, "um2"), "whs_ps": (15.0, "ps"),
                 "drc_violations": (0, "count")},
    )
    # K = 6: historic ok=True with whs_ps = -2.22 ps, cited in verdict.md -> shown with ✗
    hold_bad = _add_rec(
        root,
        unit="u",
        variant="approx",
        link="cost",
        tier="route_asic",
        ok=True,
        params={"K": 6, "clk_mhz": 300},
        metrics={"area_um2": (90.0, "um2"), "whs_ps": (-2.22, "ps"),
                 "drc_violations": (0, "count")},
    )
    # K = 8: historic ok=True with drc_violations = 3, UNCITED -> excluded from passing table
    _add_rec(
        root,
        unit="u",
        variant="approx",
        link="cost",
        tier="route_asic",
        ok=True,
        params={"K": 8, "clk_mhz": 300},
        metrics={"area_um2": (85.0, "um2"), "whs_ps": (10.0, "ps"),
                 "drc_violations": (3, "count")},
    )
    (root / "verdict.md").write_text(
        f"# V\n\n## Answer: Q1\n\nK = 6 had a hold violation (`{hold_bad['id']}`).\n"
    )

    b = Builder(root, lint=False)
    audit_md = dossier.markdown(b.build())
    brief_md = dossier.markdown(dossier.build(root, lint=False).brief)
    assert all(r["id"] != hold_bad["id"] for r in b.ok)
    k4_row = next(ln for ln in brief_md.splitlines() if ln.startswith("| K = 4 |"))
    k6_row = next(ln for ln in brief_md.splitlines() if ln.startswith("| K = 6 |"))
    k8_row = next(ln for ln in brief_md.splitlines() if ln.startswith("| K = 8 |"))
    assert "95 (×0.950)" in k4_row and "✗" not in k4_row, k4_row
    assert "90 (×0.900)✗" in k6_row, k6_row
    assert "*not measured*" in k8_row, k8_row
    assert "violated setup or hold timing or DRC" in audit_md


def test_next_json_without_boundary_section_has_no_boundary_key(tmp_path: Path):
    """guide/state.py: ``to_dict`` adds the contract's boundary only when the section is
    written (a contract without it gives the JSON it gave before)."""
    root = _guide_study(tmp_path, status="approved")
    d = guide.read(root, lint=False).to_dict()
    assert "boundary" not in d["contract"] and "state_questions" not in d["contract"]
    json.dumps(d, default=str)


def test_unmigrated_records_file_fails_with_one_message(tmp_path: Path,
                                                        capsys: pytest.CaptureFixture[str]):
    """A pre-1.0 power record (no activity source in workload) stops asp dossier and
    asp asic pairs with a message naming the migration script, not a traceback."""
    root = _guide_study(tmp_path, status="approved")
    rec = results.record(root, unit="u_top", link="cost", tier="route_asic",
                         params={"W": 8, "clk_mhz": 300, "corner": "tt"},
                         metrics={"area_um2": (10.0, "um2")}, tools={"t": "1"})
    rec["metrics"]["power_dyn_w"] = {"value": 0.001, "unit": "W"}  # pre-1.0: no workload
    rfile = root / "results" / "records.jsonl"
    rfile.parent.mkdir(parents=True, exist_ok=True)
    rfile.write_text(json.dumps(rec) + "\n")
    capsys.readouterr()
    assert cli.main(["-C", str(root), "dossier", "--stdout", "--no-lint"]) == 1
    err = capsys.readouterr().err
    assert "scripts/migrate_records_v1.py" in err and "Traceback" not in err
    assert cli.main(["-C", str(root), "asic", "pairs"]) == 2
    assert "scripts/migrate_records_v1.py" in capsys.readouterr().out


def test_b16_prefer_activity_takes_the_latest_of_one_source_and_canonical_params():
    from agentsparse.dossier.evidence import prefer_activity

    def rec(i: str, ts: str, clk: float | int, workload: str) -> dict:
        return {"id": i, "ts": ts, "unit": "u", "variant": "", "role": "candidate",
                "harness": "none", "workload": workload, "params": {"clk_mhz": clk},
                "metrics": {"power_dyn_w": {"value": 1.0, "unit": "W"}}}

    a = rec("a", "2026-11-20T10:00:00-0500", 300, "default-activity")
    b = rec("b", "2026-11-20T11:00:00-0500", 300.0, "default-activity")
    c = rec("c", "2026-11-20T11:00:00-0500", 300, "default-activity")
    assert [r["id"] for r in prefer_activity([a, b])] == ["b"]
    assert [r["id"] for r in prefer_activity([b, c])] == ["c"]  # equal ts: file order
    g = rec("g", "2026-11-19T09:00:00-0500", 300, "gate:tb/u")
    assert [r["id"] for r in prefer_activity([g, a, b])] == ["g"]  # source first
