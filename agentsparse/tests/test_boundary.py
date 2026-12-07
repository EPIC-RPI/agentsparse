"""The contract's optional "Boundary and state" section (brief.md 1.1): parsing, formulas
evaluated per recorded point, a gap shown as a question (never a failure or an exit code),
expectations beside the measured ratios, and an absent section changing nothing."""

from __future__ import annotations

import difflib
import json
import re
from pathlib import Path

import pytest

from agentsparse import cli, dossier, guide, results
from agentsparse.dossier import boundary, docs
from agentsparse.hwtools import site as site_mod

SECTION = """
## 9. Boundary and state

- **Inside:** the histogram, the scan and N_OUT accumulators.
- **Outside:** the activation buffer (N_IN bytes, read twice) and the weight RAM.
- **Slice:** 4 of 2,048 output rows (N_OUT = 4).

```
  x buffer ---> [ unit: hist -> scan -> acc ] <--- weight RAM
```

| State | Bits | In |
|---|---|---|
| histogram | `N_BINS * CNT_W` | flip-flops |
| accumulators | `N_OUT x ACC_W` | flip-flops |
| index buffer | `K * IDX_W` | `asp_ram_sdp` |

- **Expectation:** about 3 times the baseline in `ff`, because the histogram is new.
"""


@pytest.fixture(autouse=True)
def _clean_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(tmp_path)
    for var in ("ASP_AUTH_MODE", "ASP_ROLE", "ASP_VARIANT"):
        monkeypatch.delenv(var, raising=False)
    site_mod.load_site.cache_clear()
    yield
    site_mod.load_site.cache_clear()


def _study(tmp_path: Path, extra: str = "") -> Path:
    root = tmp_path / "bs"
    (root / "model").mkdir(parents=True)
    (root / "hw" / "rtl").mkdir(parents=True)
    (root / "study.toml").write_text(
        '[study]\nname = "bs"\ntop = "u_top"\n[target]\nclk_mhz = 300\nasic = "none"\n')
    (root / "model" / "config.py").write_text(
        'PARAMS = {"K": 4, "N_OUT": 4, "N_BINS": 9, "CNT_W": 4, "ACC_W": 10, "IDX_W": 3}\n')
    (root / "brief.md").write_text(
        "# bs\n\n## Unit\nSelect.\n\n## Landing spot\nunknown\n\n## Workload\nunknown\n\n"
        "## Baseline\nDense.\n\n## Questions\n1. FF against K.\n\n"
        "## Limits\nStop at `synth_fpga`.\n")
    (root / "contract.md").write_text(
        "# Contract\n\nStatus: **approved**\n\n"
        "## 1. Restatement\nx.\n\n## 2. Interface\nx.\n\n## 3. Data formats\nx.\n\n"
        "## 4. Parameters\nK.\n\n## 5. Assumptions invented\n- K small (*provisional*).\n\n"
        "## 6. Correctness definition\nx.\n\n"
        "## 7. Module plan\n- `u_top`: unit; golden `model/u.py::u`\n\n"
        "## 8. Evidence plan\n- Q1: cost at `synth_fpga`, metrics `ff`, at K = 4, 8.\n"
        + extra)
    (root / "hw" / "rtl" / "u_top.sv").write_text(
        "// Module: u_top\n// Function: Select.\n// Golden: model/u.py::u\n"
        "// Latency: combinational\n// Interfaces: none\n// Parameters: none\n"
        "module u_top; endmodule\n")
    return root


def _params(k: int) -> dict:
    return {"K": k, "N_OUT": 4, "N_BINS": 9, "CNT_W": 4, "ACC_W": 10, "IDX_W": 3,
            "clk_mhz": 300}


def _rec(root: Path, role: str, k: int, ff: int, bram: float = 0, **kw) -> dict:
    rec = results.record(root, unit="u_top", link="cost", tier="synth_fpga", role=role,
                         params=_params(k), metrics={"ff": ff, "lut": 10, "bram_tiles": bram},
                         tools={"t": "1"}, **kw)
    results.append(root, rec)
    return rec


def test_parse_boundary_facts_diagram_state_and_expectation(tmp_path: Path):
    bs = docs.boundary_state(docs.read(_study(tmp_path, SECTION) / "contract.md"))
    assert bs is not None
    assert bs.inside.startswith("the histogram") and "read twice" in bs.outside
    assert bs.slice.startswith("4 of 2,048")
    assert "hist -> scan" in bs.diagram
    assert [(s.name, s.formula, s.memory) for s in bs.state] == [
        ("histogram", "N_BINS * CNT_W", False), ("accumulators", "N_OUT x ACC_W", False),
        ("index buffer", "K * IDX_W", True)]
    (exp,) = bs.expectations
    assert exp.factor == 3 and exp.metric == "ff" and exp.because == "the histogram is new"
    assert not bs.problems
    # bullets work too, and a contract without the section reads as None
    c = tmp_path / "c.md"
    c.write_text("# C\n\n## Boundary and state\n- histogram: `N_BINS * CNT_W` bits\n"
                 "- index FIFO: `K * IDX_W` bits in `asp_fifo`\n")
    got = docs.boundary_state(docs.read(c))
    assert got is not None and [(s.name, s.memory) for s in got.state] == [
        ("histogram", False), ("index FIFO", True)]
    c.write_text("# C\n\n## 1. Restatement\nx\n")
    assert docs.boundary_state(docs.read(c)) is None


def test_formulas_evaluate_with_each_records_own_parameters():
    assert boundary.evaluate("N_BINS * CNT_W", {"N_BINS": 129, "CNT_W": 13}) == 1677
    assert boundary.evaluate("129 x 13", {}) == 1677
    assert boundary.evaluate("2^3 + clog2(5632) + bits(5632)", {}) == 8 + 13 + 13
    assert boundary.names("N_OUT * (ACT_W + W_W) + max(K, 1)") == {"N_OUT", "ACT_W", "W_W",
                                                                    "K"}
    with pytest.raises(boundary.FormulaError, match="no parameter `Q`"):
        boundary.evaluate("Q * 2", {})
    with pytest.raises(boundary.FormulaError, match="only numbers"):
        boundary.parse("__import__('os')")
    with pytest.raises(boundary.FormulaError, match="only numbers"):
        boundary.parse("K.real")

    bs = docs.BoundaryState(state=[docs.StateItem("buf", "K * IDX_W"),
                                   docs.StateItem("ram", "K * 8", memory=True)])
    rows = [{"id": f"r{k}", "ts": f"2026-11-2{k}T00:00:00-0500", "ok": True, "link": "cost",
             "tier": "synth_fpga", "role": "candidate", "unit": "u", "harness": "none",
             "workload": "", "params": {"K": k, "IDX_W": 3},
             "metrics": {"ff": {"value": 3 * k, "unit": "count"}}} for k in (2, 4)]
    rows.append({**rows[0], "id": "old", "params": {"K": 9}})  # lacks IDX_W: not evaluated
    chk = boundary.check(bs, rows, lambda r: True)
    by = {p.rec["id"]: p for p in chk.points}
    assert by["r2"].ff_bits == 6 and by["r4"].ff_bits == 12  # per point, not the base
    assert by["r2"].memory_bits == 16 and by["r4"].label == "K = 4"
    assert [(r["id"], lacks) for r, lacks in chk.skipped] == [("old", ["IDX_W"])]
    assert not chk.questions


@pytest.mark.eda  # `asp next` and `asp dossier` run lint (Verilator, Verible) when present
def test_a_gap_is_a_question_in_the_audit_and_next_never_a_failure(
        tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    root = _study(tmp_path, SECTION)
    # inventory at K = 4: 9*4 + 4*10 = 76 flip-flop bits, 12 memory bits
    _rec(root, "candidate", 4, 80, bram=0.5, variant="hist")  # x1.05, a RAM: no question
    _rec(root, "baseline", 4, 25, variant="dense")
    blow = _rec(root, "candidate", 8, 400, variant="hist")  # x5.3: a question
    _rec(root, "baseline", 8, 26, variant="dense")

    st = guide.read(root, lint=False)
    assert len(st.state_questions) == 1 and "5.26×" in st.state_questions[0]
    assert blow["id"][-6:] in st.state_questions[0]
    steps = guide.steps(st)
    gap = [s for s in steps if s.title.startswith("Explain the gap")]
    assert gap and not gap[0].blocking and not any(s.blocking for s in steps)
    d = st.to_dict()["contract"]
    assert d["boundary"]["slice"].startswith("4 of 2,048") and len(d["state_questions"]) == 1

    assert cli.main(["-C", str(root), "next"]) == 0
    assert cli.main(["-C", str(root), "dossier"]) == 0
    capsys.readouterr()
    audit = (root / "audit.md").read_text()
    brief = (root / "dossier.md").read_text()
    assert "### Boundary and state" in audit and "hist -> scan" in audit
    assert "| histogram | `N_BINS * CNT_W` | flip-flops |" in audit
    assert audit.count("**Question:**") == 1 and "400" in audit
    # the memory item: the K = 8 record uses no BRAM, URAM or LUTRAM (same question)
    assert "are they in flip-flops?" in audit
    assert "**Expected (contract):** about 3 times the baseline in `ff`" in audit
    assert "×3.20" in audit and "×15.38" in audit  # 80/25 and 400/26
    # page one: the three boundary lines, the expectation beside its column, and the one
    # question line because the record is in the table
    assert "**Inside the unit (contract).** The histogram" in brief
    assert "**Slice (contract).** 4 of 2,048 output rows" in brief
    assert brief.count("state question:") == 1
    assert "**Against the contract:** state question:" in brief
    assert "expected (contract): about 3× the baseline in FF" in brief


def test_formula_problems_are_reported_not_raised(tmp_path: Path):
    bad = SECTION.replace("`K * IDX_W`", "`K * NOPE`").replace("`N_OUT x ACC_W`",
                                                              "`N_OUT ++* ACC_W`")
    root = _study(tmp_path, bad)
    _rec(root, "candidate", 4, 80)
    st = guide.read(root, lint=False)
    assert st.state_problems and "not a formula" in st.state_problems[0]
    assert any(s.title == "Fix the contract's state inventory" and not s.blocking
               for s in guide.steps(st))
    d = dossier.build(root, lint=False)
    assert "**Not evaluated:**" in dossier.markdown(d.audit)
    # a name no record carries: the record is listed as not evaluated
    root2 = _study(tmp_path / "two", SECTION.replace("`K * IDX_W`", "`K * NOPE`"))
    _rec(root2, "candidate", 4, 80)
    audit = dossier.markdown(dossier.build(root2, lint=False).audit)
    assert "whose parameters lack `NOPE`" in audit and "**Question:**" not in audit


def _anon(text: str) -> list[str]:
    """Lines with record ids, timestamps and study paths made equal across two studies."""
    text = re.sub(r"\b\d{8}T\d{6}-[0-9a-f]{6}\b|\b[0-9a-f]{6}\b", "ID", text)
    text = re.sub(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(:\d{2})?[-+0-9]*", "TS", text)
    return text.replace("/b/bs", "/a/bs").splitlines()


def test_absent_section_changes_nothing(tmp_path: Path):
    """Adding the section adds its own lines and changes no other line of the dossier."""
    plain = _study(tmp_path / "a")
    with_section = _study(tmp_path / "b", SECTION)
    for root in (plain, with_section):
        _rec(root, "candidate", 4, 80, variant="hist")
        _rec(root, "baseline", 4, 25, variant="dense")
    a = dossier.build(plain, lint=False)
    b = dossier.build(with_section, lint=False)
    for name in ("brief", "audit"):
        lines_a = _anon(dossier.markdown(getattr(a, name)))
        lines_b = _anon(dossier.markdown(getattr(b, name)))
        text_a = "\n".join(lines_a)
        for word in ("Boundary", "(contract)", "Expected", "State inventory", "**Question:**"):
            assert word not in text_a
        # no line of the plain dossier is lost or changed (the section only adds lines)
        lost = [ln[2:] for ln in difflib.ndiff(lines_a, lines_b) if ln.startswith("- ")]
        assert lost == [], lost
    st = guide.read(plain, lint=False)
    assert st.boundary is None and not st.state_questions
    assert "boundary" not in st.to_dict()["contract"]
    assert [s.title for s in guide.steps(st)] == [
        s.title for s in guide.steps(guide.read(plain, lint=False))]


def test_audit_pack_carries_the_section(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    root = _study(tmp_path, SECTION)
    _rec(root, "candidate", 8, 400)
    assert cli.main(["-C", str(root), "results", "audit-pack", "--json"]) == 0
    pack = json.loads(capsys.readouterr().out)
    bnd = pack["study"]["boundary"]
    assert bnd["inside"].startswith("the histogram") and len(bnd["state"]) == 3
    assert len(bnd["state_questions"]) == 1 and "{rec:" not in bnd["state_questions"][0]
    plain = _study(tmp_path / "p")
    assert cli.main(["-C", str(plain), "results", "audit-pack", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["study"]["boundary"] is None
