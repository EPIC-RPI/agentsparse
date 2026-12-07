"""The RTL a harness places for a study's unit: one rule for every harness. A cold-start
user's multi-module stream study passed `asp regress --through sim_rtl` and failed bare
`asp harness sim` with %Error-MODMISSING on each submodule: the stream and memory-path
harness commands took only hw/rtl/<unit>.sv and ``[harness] sources``. The operator
harness already took the unit's instantiation closure (``flow.regress.module_closure``:
siblings the unit never instantiates stay out, since Vivado's packager refuses modules
outside the hierarchy and a two-unit study needs one file list per unit); memory-path,
stream and mem-ctrl now take the same."""

from __future__ import annotations

from pathlib import Path

import pytest

from agentsparse.flow.regress import module_closure

UNIT = """module vsc_unit (input logic clk);
  vsc_sub #(.W(8)) u_sub (.clk(clk));
endmodule
"""
SUB = """module vsc_sub #(parameter int W = 8) (input logic clk);
  vsc_leaf u_leaf (.clk(clk));
endmodule
"""
LEAF = "module vsc_leaf (input logic clk);\nendmodule\n"
OTHER = "module vsc_other (input logic clk);\nendmodule\n"  # never instantiated


def _study(tmp_path: Path, harness: str, sources: list[str] | None = None) -> Path:
    root = tmp_path / "s"
    rtl = root / "hw" / "rtl"
    rtl.mkdir(parents=True)
    for name, text in (("vsc_unit", UNIT), ("vsc_sub", SUB), ("vsc_leaf", LEAF),
                       ("vsc_other", OTHER)):
        (rtl / f"{name}.sv").write_text(text)
    (root / "extra").mkdir()
    (root / "extra" / "vsc_more.sv").write_text("module vsc_more;\nendmodule\n")
    src = f"sources = {sources!r}\n".replace("'", '"') if sources is not None else ""
    (root / "study.toml").write_text(
        '[study]\nname = "s"\nflavor = "rtl"\ntop = "vsc_unit"\n[target]\nclk_mhz = 300\n'
        f'[harness]\nname = "{harness}"\nbaseline = "none"\nunit = "vsc_unit"\n{src}')
    return root


def _defaults(harness: str, root: Path) -> list[str]:
    if harness == "stream":
        from agentsparse.harness.stream.cli import StudyDefaults
        return StudyDefaults(root).sources
    if harness == "mem-ctrl":
        from agentsparse.harness.mem_ctrl.starter import study_slot
        return study_slot(root)["sources"]
    from agentsparse.harness.cli import StudyDefaults
    return StudyDefaults(root).sources


@pytest.mark.parametrize("harness", ["stream", "memory-path", "mem-ctrl"])
def test_harness_takes_the_units_instantiation_closure(tmp_path, harness):
    root = _study(tmp_path, harness)
    got = [Path(s).resolve() for s in _defaults(harness, root)]
    want = [p.resolve() for p in module_closure(root / "hw" / "rtl", "vsc_unit")]
    assert sorted(got) == sorted(want)
    names = {p.stem for p in got}
    assert {"vsc_unit", "vsc_sub", "vsc_leaf"} <= names and "vsc_other" not in names


@pytest.mark.parametrize("harness", ["stream", "memory-path", "mem-ctrl"])
def test_listed_sources_are_kept_beside_the_closure(tmp_path, harness):
    root = _study(tmp_path, harness, sources=["extra/vsc_more.sv"])
    got = {Path(s).resolve() for s in _defaults(harness, root)}
    assert (root / "extra" / "vsc_more.sv").resolve() in got
    assert (root / "hw" / "rtl" / "vsc_sub.sv").resolve() in got


@pytest.mark.parametrize("harness", ["stream", "memory-path", "mem-ctrl"])
def test_a_listed_file_is_authoritative_for_the_modules_it_defines(tmp_path, harness):
    root = _study(tmp_path, harness, sources=["extra/vsc_sub_v2.sv"])
    (root / "extra" / "vsc_sub_v2.sv").write_text(SUB)  # another file defining vsc_sub
    got = {Path(s).resolve() for s in _defaults(harness, root)}
    assert (root / "extra" / "vsc_sub_v2.sv").resolve() in got
    assert (root / "hw" / "rtl" / "vsc_sub.sv").resolve() not in got  # no second vsc_sub
    assert (root / "hw" / "rtl" / "vsc_unit.sv").resolve() in got


def test_a_missing_module_names_the_rule():
    from agentsparse.flow.regress import missing_module_hint

    log = "%Error-MODMISSING: u.sv:3:3: Cannot find file containing module: 'vsc_sub'"
    hint = missing_module_hint(log)
    assert "[harness] sources" in hint and "--src" in hint and "hw/rtl/<module>.sv" in hint
    assert missing_module_hint("%Error: something else") == ""


def test_src_adds_to_the_units_sources_in_every_harness(tmp_path, monkeypatch):
    """One rule for --src: it adds files to the unit's sources
    (its instantiation closure and ``[harness] sources``), never replaces them. Before,
    memory-path's --src replaced them (the closure lost: %Error-MODMISSING again), stream's
    added, and mem-ctrl's was ignored."""
    import argparse

    from agentsparse.harness.cli import StudyDefaults

    root = _study(tmp_path, "memory-path")
    more = str(root / "extra" / "vsc_more.sv")
    d = StudyDefaults(root)
    args = argparse.Namespace(unit=None, src=[more, d.sources[0]])
    d.apply(args)
    assert args.src == [*d.sources, more]  # the defaults first, a repeated file once
    args = argparse.Namespace(unit=None, src=None)
    d.apply(args)
    assert args.src == d.sources

    from agentsparse.harness.mem_ctrl import cli as mc

    root = _study(tmp_path / "mc", "mem-ctrl")
    seen: list[list[str]] = []

    def fake_sim(jobs, *, overrides, build_dir, extra_sources):
        seen.append(list(extra_sources))
        return {"ok": None, "skipped": "stub"}

    monkeypatch.setattr(mc, "simulate", fake_sim)
    more = str(root / "extra" / "vsc_more.sv")
    args = argparse.Namespace(points=None, set=None, src=[more], no_record=True,
                              build_dir=None, keep_build=False)
    mc.sim(args, root)
    slot_sources = __import__("agentsparse.harness.mem_ctrl.starter",
                              fromlist=["study_slot"]).study_slot(root)["sources"]
    assert seen and seen[0] == [*slot_sources, more]


def test_a_src_file_is_used_for_the_modules_it_defines(tmp_path):
    from agentsparse.harness.cli import StudyDefaults, with_sources

    root = _study(tmp_path, "memory-path")
    v2 = root / "extra" / "vsc_sub_v2.sv"
    v2.write_text(SUB)  # a variant of the submodule, given on the command line
    got = with_sources(StudyDefaults(root).sources, [str(v2)])
    assert str(v2) in got and not any(Path(s).name == "vsc_sub.sv" for s in got)
    assert any(Path(s).name == "vsc_leaf.sv" for s in got)
