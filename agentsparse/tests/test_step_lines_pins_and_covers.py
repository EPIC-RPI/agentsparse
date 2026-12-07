"""Problems a KV-writer study met (2026-11-24): step lines with a build directory outside
the study, the pin a synth revision is judged by, and an unknown proof's covers; each
reproduced first."""

from __future__ import annotations

from pathlib import Path

from test_flow import study  # noqa: F401  (fixture)

from agentsparse.flow import regress


def test_a_build_dir_outside_the_study_does_not_break_the_step_lines(study, tmp_path):  # noqa: F811
    """(a) `[build] dir` outside the study: the mirror step of a --set run (and the hls
    step) printed `gen_dir.relative_to(root)`, which raised ValueError ("is not in the
    subpath of") and failed the step."""
    far = tmp_path / "far_build"
    toml = study / "study.toml"
    toml.write_text(toml.read_text() + f'\n[build]\ndir = "{far}"\n')
    out = regress.Run(study, through="mirror", overrides={"N": 8}, record=False,
                      echo=None).run()
    mirror = next(s for s in out["steps"] if s["name"] == "mirror")
    assert mirror["status"] == "pass", mirror["detail"]
    assert str(far) in mirror["detail"]
    assert regress.shown(far / "x" / "y.svh", study) == str(far / "x" / "y.svh")
    assert regress.shown(study / "build" / "y.svh", study) == "build/y.svh"
    assert Path(regress.shown(study, study)) == Path(".")


def test_synth_rev_judges_the_pin_of_head_not_the_old_revision(study, tmp_path,  # noqa: F811
                                                                monkeypatch):
    """(b) `asp synth --rev REV` ran the regression in the old revision's checkout and
    checked that checkout's `[study] framework` pin: a study whose pin moved since could
    not synthesize its own earlier commits. The campaign's pin is HEAD's (the records go
    into HEAD's file, and the framework that runs is today's either way)."""
    from agentsparse.flow import framework

    old = tmp_path / "old"
    old.mkdir()
    for f in study.rglob("*"):
        if f.is_file():
            dst = old / f.relative_to(study)
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(f.read_bytes())
    head_toml = study / "study.toml"
    head_toml.write_text(head_toml.read_text().replace("[study]\n",
                                                       '[study]\nframework = "1111111"\n', 1))
    old_toml = old / "study.toml"
    old_toml.write_text(old_toml.read_text().replace("[study]\n",
                                                     '[study]\nframework = "2222222"\n', 1))
    monkeypatch.setattr(framework, "installed", lambda: "0.2.0.dev0+1111111")
    lines: list[str] = []
    out = regress.Run(old, through="mirror", records_to=study, where_note="revision x",
                      echo=lines.append).run()
    assert not any("REFUSED" in ln for ln in lines), lines
    assert out["ok"]
    # and HEAD's pin still refuses when it is HEAD's that does not hold
    monkeypatch.setattr(framework, "installed", lambda: "0.2.0.dev0+2222222")
    lines.clear()
    out = regress.Run(old, through="mirror", records_to=study, echo=lines.append).run()
    assert not out["ok"] and any("REFUSED" in ln and "'1111111'" in ln for ln in lines)


def _fake_sby(prove_status: str, bmc_status: str, with_design: bool):
    from agentsparse.hwtools import launch

    def sby(args, *, cwd, **kw):
        task = args[-1]
        d = Path(cwd) / f"proof_{task}"
        (d / "model").mkdir(parents=True, exist_ok=True)
        st = {"prove": prove_status, "bmc": bmc_status}[task]
        (d / "logfile.txt").write_text(f"summary: DONE ({st}, rc=0)\nDONE ({st}, rc=0)\n")
        if with_design:
            (d / "model" / "design.il").write_text("module \\\\x\nend\n")
        return launch.Run(tool="sby", cmd=["sby", *args], returncode=0)
    return sby


def test_an_unknown_proof_searches_its_covers_or_says_it_did_not(tmp_path, monkeypatch):
    """(c) An unknown proof (bmc PASS, prove TIMEOUT) recorded covers_reached 0 without
    searching them, which reads as unreachable. Now its covers are searched in the bmc
    task's design (bounded as for a proof); when they cannot be, the record says "not
    searched" and carries no covers_reached."""
    from agentsparse.verify import prove

    sv = tmp_path / "m.sv"
    sv.write_text("module m (input logic clk, input logic rst_n); endmodule\n")
    props = prove.PropFile(path=tmp_path / "m_props.sv", module="m")
    props.path.write_text("")
    tool = {"python": "python", "sby": "sby"}
    seen = {}

    def fake_covers(work, il, budget, tool_):
        seen["il"] = il
        return {"status": "FAIL", "reached": ["\\\\u.c_wr_beat"], "unreached": ["\\\\u.c_wr_burst"],
                "steps": {}}

    monkeypatch.setattr(prove, "covers", fake_covers)
    monkeypatch.setattr(prove.launch, "sby", _fake_sby("UNKNOWN", "PASS", True))
    p = prove._prove_one("m", props, [sv], [], {}, tmp_path / "w", budget=prove.Budget(),
                         tool=tool, module_params={}, defines=[])
    assert p.status == "unknown" and p.covers_reached == 1 and p.covers_total == 2
    assert seen["il"].parent.parent.name == "proof_bmc"
    assert "covers: 1 of 2 reached within 20 cycles (not reached: c_wr_burst)" in p.detail

    monkeypatch.setattr(prove.launch, "sby", _fake_sby("UNKNOWN", "TIMEOUT", True))
    r = prove._prove_one("m", props, [sv], [], {}, tmp_path / "w1", budget=prove.Budget(),
                         tool=tool, module_params={}, defines=[])
    assert r.status == "unknown" and r.covers_total == 2  # a bmc that timed out: searched too
    monkeypatch.setattr(prove.launch, "sby", _fake_sby("UNKNOWN", "PASS", False))
    q = prove._prove_one("m", props, [sv], [], {}, tmp_path / "w2", budget=prove.Budget(),
                         tool=tool, module_params={}, defines=[])
    assert q.status == "unknown" and q.cover == "-" and "covers not searched" in q.detail

    class Rec:
        def __init__(self):
            self.rows = []

        def add(self, **kw):
            self.rows.append(kw)
            return {"id": str(len(self.rows))}

    rec = Rec()
    monkeypatch.setattr(prove, "versions", lambda tool_: {})
    prove.record_proofs(rec, [p, q], tool)
    a, b = rec.rows
    assert a["metrics"]["covers_reached"] == (1, "count") and \
        a["metrics"]["covers_total"] == (2, "count") and "covers" not in a["tools"]
    assert "covers_reached" not in b["metrics"] and b["tools"]["covers"] == "not searched"
