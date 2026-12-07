"""A study that declares timed ports (study.toml [target] io_delay_ns) and the synthesis
records that were timed otherwise.

Found 2026-11-27: after a study added the key, its earlier untimed synth_fpga and
route_fpga records stayed the latest cost records and answered its questions, with no
`asp next` step and no mark; removing the key left timed records answering an untimed
study. Now `asp next` asks for a run with the declared timing when the latest synthesis
record of a point (its io_delay_ns aside) was timed otherwise, and the dossier marks such a
cell in either direction (contract study.md)."""

from __future__ import annotations

from pathlib import Path

from test_guide import SIM_OK, _git, make_study

from agentsparse import guide, results
from agentsparse.results import query

DECLARE = 'asic = "none"\nio_delay_ns = [1.5, 2.2]\n'


def _synth(root: Path, io: str | None, lut: int,
           source: str = query.IO_SOURCE_OPTION) -> dict:
    extra = {"clk_mhz": 300}
    if io is not None:
        extra["io_delay_ns"] = io
    rec = results.record(root, link="cost", tier="synth_fpga",
                         metrics={"lut": (lut, "count"), "wns_ns": (0.2, "ns")},
                         params={"W": 8, "N": 4, **extra}, unit="tiny_top",
                         tools={"vivado": "2024.2",
                                "io_timing": "untimed" if io is None
                                else f"in {io} ({source})"})
    results.append(root, rec)
    return rec


def _study(tmp_path: Path, declare: bool) -> Path:
    root = make_study(tmp_path)
    if declare:
        toml = root / "study.toml"
        toml.write_text(toml.read_text().replace('asic = "none"\n', DECLARE))
        _git(root, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qam", "timed")
    results.append(root, results.record(root, link="function", tier="sim_rtl",
                                        metrics=SIM_OK, params={"W": 8, "N": 4},
                                        unit="tiny_top", tools={"t": "1"}))
    return root


def _port_steps(root: Path) -> list[guide.Step]:
    return [s for s in guide.steps(guide.read(root, lint=False))
            if s.title.startswith("Synthesise with the declared port timing")]


def test_the_rule_on_one_record():
    untimed = {"link": "cost", "tier": "synth_fpga", "params": {}}
    timed = {"link": "cost", "tier": "route_fpga", "params": {"io_delay_ns": "1.5/2.2"}}
    assert query.ports_timed_otherwise(untimed, (1.5, 2.2))
    assert not query.ports_timed_otherwise(timed, (1.5, 2.2))
    assert query.ports_timed_otherwise(timed, (1.0, 2.2))
    # timed with stated delays while the study declares none: marked
    stated = {**timed, "tools": {"io_timing": f"in 1.5 ns / out 2.2 ns "
                                              f"({query.IO_SOURCE_OPTION})"}}
    assert query.ports_timed_otherwise(stated, None)
    # timed with the shell's measured delays (--shell-io) while the study declares none:
    # not marked (the shell's figures are a measurement); a declaration is still compared with it
    shell = {**timed, "tools": {"io_timing": "in 1.5 ns / out 2.2 ns (a link's medians)"}}
    assert query.shell_timed(shell) and not query.ports_timed_otherwise(shell, None)
    assert query.shell_timed(timed)  # timed, no io_timing: a --shell-io record of before
    assert not query.ports_timed_otherwise(shell, (1.5, 2.2))
    assert query.ports_timed_otherwise(shell, (1.0, 2.2))
    assert not query.ports_timed_otherwise(untimed, None)
    assert not query.ports_timed_otherwise({**untimed, "tier": "sim_rtl"}, (1.5, 2.2))


def test_asp_next_asks_for_the_declared_timing_until_the_latest_record_has_it(tmp_path):
    root = _study(tmp_path, declare=True)
    old = _synth(root, None, 100)  # from before the key
    (step,) = _port_steps(root)
    assert old["id"] in step.why and "untimed" in step.why and not step.blocking
    assert step.commands == ["asp synth"]
    _synth(root, "1.5/2.2", 120)  # the run at the declared timing replaces it
    assert _port_steps(root) == []
    state = guide.read(root, lint=False)
    assert state.to_dict()["evidence"]["ports_otherwise"] == []


def test_without_the_key_no_step_is_asked(tmp_path):
    root = _study(tmp_path, declare=False)
    _synth(root, "1.5/2.2", 120)
    assert _port_steps(root) == []


def _page(root: Path) -> str:
    import agentsparse.dossier as dossier
    from agentsparse.dossier.doc import markdown

    return markdown(dossier.build(root, lint=False).brief)


def test_the_dossier_marks_a_cost_timed_otherwise_in_either_direction(tmp_path):
    root = _study(tmp_path / "a", declare=True)
    _synth(root, None, 100)
    page = _page(root)
    assert "⊥" in page and "Ports timed otherwise than the study declares (in 1.5 ns / " \
        "out 2.2 ns" in page and ": untimed" in page
    # the key removed: a timed record answering an untimed study is marked too
    root = _study(tmp_path / "b", declare=False)
    _synth(root, "1.5/2.2", 120)
    page = _page(root)
    # the study declares none: said as such, never "re-run with the declared timing"
    assert "Ports timed with stated delays while the study declares none" in page
    assert ": in 1.5 ns / out 2.2 ns" in page and "declared timing" not in page
    # a --shell-io record in a study that declares nothing: no mark
    root = _study(tmp_path / "d", declare=False)
    _synth(root, "1.5/2.2", 120, source="a link's medians of the 100 worst paths")
    assert "Ports timed otherwise" not in _page(root)
    # at the declared timing: no mark
    root = _study(tmp_path / "c", declare=True)
    _synth(root, "1.5/2.2", 120)
    assert "Ports timed otherwise" not in _page(root)
