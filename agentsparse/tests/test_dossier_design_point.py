"""The dossier's design point and the port timing of its costs.

Found 2026-11-27 (a lane-group study): with `[dossier] axes = []` the trade-off row and the
cost answer took whichever parameter set ran last (a comparison point, `LANE_PIPE = 1`),
not the study's own; and a timed and an untimed synthesis of one point read as "LUT
4,848–4,851 over 2 points", with no word of what the two points were. Now a parameter the
records vary that no declaration holds is held at the study's value (model/config.py), the
page says where each held value came from, a range over a timed and an untimed run names
each, and a note says how the synthesis cells' ports were timed."""

from __future__ import annotations

from pathlib import Path

from test_guide import _git, make_study

from agentsparse import results


def _synth(root: Path, w: int, lut: int, io: str | None = None) -> dict:
    params = {"W": w, "N": 4, "clk_mhz": 300}
    tools = {"vivado": "2024.2", "io_timing": "untimed"}
    if io is not None:
        params["io_delay_ns"] = io
        tools["io_timing"] = f"in {io} (stated with --io-delay)"
    rec = results.record(root, link="cost", tier="synth_fpga", unit="tiny_top",
                         metrics={"lut": (lut, "count"), "ff": (lut // 2, "count"),
                                  "wns_ns": (0.2, "ns")}, params=params, tools=tools)
    results.append(root, rec)
    return rec


def _study(tmp_path: Path, extra: str = "") -> Path:
    root = make_study(tmp_path)
    toml = root / "study.toml"
    toml.write_text(toml.read_text() + '\n[dossier]\naxes = []\nlinks = ["cost"]\n' + extra)
    _git(root, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qam", "dossier")
    return root


def _page(root: Path) -> str:
    import agentsparse.dossier as dossier
    from agentsparse.dossier.doc import markdown

    return markdown(dossier.build(root, lint=False).brief)


def test_the_row_holds_the_studys_own_point_not_the_last_run(tmp_path):
    root = _study(tmp_path)
    _synth(root, 8, 100)  # the study's point (model/config.py: W = 8)
    _synth(root, 16, 200)  # a comparison point, run last
    page = _page(root)
    assert "| tiny_top | 100 |" in page and "| tiny_top | 200 |" not in page
    assert "at W = 8 (model/config.py)" in page


def test_a_declared_fixed_value_wins_and_is_named(tmp_path):
    root = _study(tmp_path, "fixed = { W = 16 }\n")
    _synth(root, 8, 100)
    _synth(root, 16, 200)
    page = _page(root)
    assert "| tiny_top | 200 |" in page and "at W = 16 (study.toml [dossier] fixed)" in page


def test_a_timed_and_an_untimed_run_are_named_never_one_range(tmp_path):
    root = _study(tmp_path)
    _synth(root, 8, 100)
    _synth(root, 8, 103, io="1.5/2.2")
    page = _page(root)
    assert "Synthesis cells, ports: in 1.5 ns / out 2.2 ns (" in page
    q1 = next(x for x in page.splitlines() if x.startswith("| Q1 "))
    assert "LUT 103 (ports in 1.5 ns / out 2.2 ns), 100 (ports untimed)" in q1, q1
    assert "over 2 points" not in q1


def test_the_audit_says_untimed_where_a_synthesis_record_has_no_delays(tmp_path):
    import agentsparse.dossier as dossier
    from agentsparse.dossier.doc import markdown

    root = _study(tmp_path)
    _synth(root, 8, 100)
    _synth(root, 8, 103, io="1.5/2.2")
    audit = markdown(dossier.build(root, lint=False).audit)
    rows = [x for x in audit.splitlines() if x.startswith("| ") and "| 100 |" in x]
    assert rows and all("| untimed |" in x for x in rows), rows


def _synth2(root: Path, w: int, n: int, lut: int) -> None:
    rec = results.record(root, link="cost", tier="synth_fpga", unit="tiny_top",
                         metrics={"lut": (lut, "count"), "ff": (lut // 2, "count"),
                                  "wns_ns": (0.2, "ns")},
                         params={"W": w, "N": n, "clk_mhz": 300},
                         tools={"vivado": "2024.2", "io_timing": "untimed"})
    results.append(root, rec)


def test_a_config_point_no_record_has_does_not_empty_the_table(tmp_path):
    """Review of 2026-11-27 (D1): holding every varying parameter at its config value
    selected a combination no record had: "No headline number yet" with cost records on
    file. The declared value stays held, a parameter it decides is not held apart, and a
    config value no record carries with the others is dropped and said."""
    root = _study(tmp_path, "fixed = { W = 16 }\n")
    _synth2(root, 8, 4, 100)
    _synth2(root, 16, 8, 200)  # N follows W in the records (a derived width)
    page = _page(root)
    assert "| tiny_top | 200 |" in page and "No headline number yet" not in page
    assert "at W = 16 (study.toml [dossier] fixed)." in page  # N = 4 (config) not held
    root2 = _study(tmp_path / "b")
    _synth2(root2, 8, 8, 100)  # the config's W = 8 with N = 8, and W = 16 with N = 4
    _synth2(root2, 16, 4, 200)
    page = _page(root2)
    assert "No headline number yet" not in page
    # only the value that must move moves, and the cells name one point
    assert ("no record of the unit sits at the study's own point (model/config.py: W = 8); "
            "every cell shows the recorded point nearest it (W = 16)") in page
    assert "| tiny_top | 200 |" in page and "N = 4 (model/config.py)" in page


def test_the_plan_path_falls_back_the_same_way(tmp_path):
    """R3: the evidence-plan and swept paths held a config value with no check either."""
    from agentsparse.dossier import tradeoff

    srcs = {"N": "model/config.py", "K": "the evidence plan"}
    held = {"N": 4, "K": 2}
    points = [{"K": 2, "N": 8, "W": 1}, {"K": 3, "N": 4, "W": 1}]
    tradeoff._check_held(points, held, srcs)
    assert held == {"N": 8, "K": 2} and "(model/config.py: N = 4)" in srcs["_note"]
    held2 = {"N": 8, "K": 2}
    tradeoff._check_held(points, held2, {"N": "model/config.py"})
    assert held2 == {"N": 8, "K": 2}  # a recorded combination: nothing moves
