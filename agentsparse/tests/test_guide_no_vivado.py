"""A brief whose Limits exclude Vivado ("No Vivado or Vitis (no licence)") and stop at an
ASIC tier: asp next offered a Vivado step first, synth_fpga ranking below synth_asic
(2026-11-29, a fresh-user study). Its commands now stop below Vivado."""

from __future__ import annotations

from test_guide import BRIEF, make_study

from agentsparse import guide
from agentsparse.guide import bounds, state

LIMITS = ("Stop at `synth_asic`. No Vivado or Vitis (no licence in this setting), no "
          "bitstream, no card.")

# plain instructions that exclude Vivado (2026-11-29, two more review rounds); the clause
# ends right after the tool
ALSO_EXCLUDE = (
    "Do not use Vivado.", "Don't run Vivado or Vitis.", "Never use Vivado.",
    "Stop at `synth_asic`. Not Vivado.", "- Not Vivado", "Must not use any vendor tools.",
    "Nothing that needs Vivado.", "Don\u2019t use Vivado.", "Do not use Vitis or Vivado.",
    "Avoid Vivado.", "Vivado must not be used.", "Do not use Vivado at all.",
    "- Do not use Vivado\n- Stop at `sim_rtl`.")
# read conservatively (2026-11-29): none of these excludes Vivado
NOT_EXCLUDING = (
    "Stop at `route_fpga`; Vivado 2023.2 on the site.", "No ASAP7 licence is needed.",
    "No licence for Questa.", "Do not use more than 4 Vivado jobs.",
    "No more than 4 Vivado jobs.", "It is not a problem to run Vivado.",
    "Never on the card, Vivado OK.", "No Vivado licence is needed for this step.",
    "No vendor tool limit applies.", "Do not run Vivado jobs beyond 4.",
    "It is not Vivado that limits the study.", "Do not use Vivado more than twice a day.",
    "Do not use ASAP7 at the slow corner.", "Nothing that needs Vivado is a problem.")
# a brief that allows Vivado and says how or when to use it (2026-11-29, a review of the
# instruction forms: each of these read as "no Vivado" and withheld FPGA evidence)
SCOPED_USE = (
    "Never invoke Vivado directly; go through asp.",
    "Do not call Vivado by hand; use asp synth.",
    "Do not run Vivado before sim_rtl passes.",
    "Do not run Vivado until the RTL simulates bit-exact.",
    "Do not run Vivado on the login node; use the build host.",
    "We cannot run Vivado on the shared server (no licence there); use the build host.",
    "Don't launch Vivado in GUI mode.", "Do not use Vivado's default strategy.",
    "Do not use Vivado for the ASIC numbers.",
    "Do not use Vivado IP cores; write the FIFO in RTL.",
    "Never use Vivado without a timing constraint file.",
    "Use Vivado. Do not use the vendor tools' GUI.",
    "- Not Vivado 2022.1 (it has the bug); 2023.2 is installed.",
    "Tool version: not Vivado 2022.1.", "Area comes from yosys: not Vivado's estimate.",
    "The ASIC numbers come from the open flow and\nnot Vivado, which gives the FPGA side.",
    "Area comes from yosys and\nnot Vivado.", "Do not use Vivado\nfor the ASIC numbers.",
    "Nothing that needs Vivado runs on the shared host.",
    'Earlier drafts said "Do not use Vivado"; this one allows it.',
    "Avoid Vivado's default strategy.", "Vivado must not be used for the ASIC numbers.")


def test_the_limits_words_that_exclude_vivado():
    assert state.vivado_excluded(LIMITS) == "No Vivado"
    assert state.vivado_excluded("Without a vendor licence; stop at `sim_rtl`.")
    assert state.vivado_excluded("No use of Vivado. Stop at `synth_asic`.")
    for text in ALSO_EXCLUDE:
        assert state.vivado_excluded(text), text
    for text in NOT_EXCLUDING + SCOPED_USE:
        assert state.vivado_excluded(text) == "", text
    assert bounds.bound("asp gls", "synth_asic", no_vivado="No Vivado") \
        == "asp gls --synth yosys"  # gate simulation of the yosys netlist needs no Vivado
    for given in ("asp gls --synth vivado", "asp gls --synth=auto", "asp gls --synth"):
        assert bounds.bound(given, "synth_asic", no_vivado="No Vivado") \
            == "asp gls --synth yosys", given
    assert bounds.bound("asp regress", "synth_asic", "rtl", no_vivado="No Vivado") \
        == "asp regress --through est_fpga"
    assert "Limits say 'No Vivado'" in bounds.bound("asp synth", "synth_asic",
                                                    no_vivado="No Vivado")
    assert bounds.bound("asp asic", "synth_asic", no_vivado="No Vivado") == "asp asic"
    assert bounds.bound("asp regress", "synth_asic", "hls", no_vivado="No Vivado") \
        == "asp regress --through hls"


def test_numbered_and_plus_items_backticks_and_abbreviations():
    """A numbered list item or a "+" bullet ends a clause and starts a "Not Vivado" item,
    the tool may be in backticks, "Vivado is not to be used." counts; the period of "e.g.",
    "vs." or "cf." starts no sentence, so "e.g. not Vivado" names a source and excludes
    nothing. A wrapped line that begins with a number and a lower-case word is no list
    item."""
    for text in ("1. Do not use Vivado\n2. Stop at `sim_rtl`.",
                 "1) Do not use Vivado\n2) Stop at `sim_rtl`.",
                 "+ Do not use Vivado\n+ Stop at `sim_rtl`.", "+ Not Vivado",
                 "1) Not Vivado\n2) Stop at `synth_asic`.", "Do not use `vivado`.",
                 "No `vivado`.", "Vivado is not to be used."):
        assert state.vivado_excluded(text), text
    for text in ("Use yosys for area, e.g. not Vivado.", "Area from yosys vs. not Vivado.",
                 "Area from yosys, cf. not Vivado.", "Do not use Vivado\n2023.2 is installed.",
                 "1. Do not use Vivado before sim_rtl passes\n2. Stop at `route_fpga`.",
                 "Do not use `vivado` by hand.", "Vivado is not to be used for the ASIC side.",
                 "Do not use Vivado\n2. jobs above 4 need a slot.", "Never run Vivado\n2. x"):
        assert state.vivado_excluded(text) == "", text


def test_a_sentence_after_a_one_letter_word_or_a_line_break_is_a_sentence():
    """Only the named abbreviations keep a period from starting a sentence: after a
    one-letter word ("unit X.", "option A.") or "i.e." (which restates the rule before it)
    "Not Vivado." is a sentence of its own, and so it is at the start of a wrapped line."""
    for text in ("Stop at `sim_rtl` for unit X. Not Vivado.",
                 "Run variant A and variant B. Not Vivado.", "Stop at stage B. Not Vivado.",
                 "Use option A. Not Vivado.", "Use plan A, i.e. not Vivado.",
                 "Open tools only, i.e. not Vivado.", "Synthesis with yosys only.\nNot Vivado.",
                 "Stop at `sim_rtl`.\nNot Vivado."):
        assert state.vivado_excluded(text), text


def test_inside_a_numbered_list_the_next_item_ends_the_clause_whatever_its_text():
    """In a numbered list the next numbered line ends the item before it, whether it
    starts lower-case, with a number, a parenthesis or a quote; a line wrapped under an
    item keeps its clause open, and a numbered line after running text still needs a
    capital (the wrapped-line cases of the test above)."""
    for text in ("1. do not use Vivado\n2. stop at `sim_rtl`.",
                 "1) do not use Vivado\n2) stop at `sim_rtl`.",
                 "1. Do not use Vivado\n2. 300 MHz target.",
                 "1. Do not use Vivado\n2. (optional) run the card.",
                 '1. Do not use Vivado\n2. "Phase" lines are fine.',
                 "1. Stop at `synth_asic`.\n2. Do not use Vivado\n3. 4 jobs at most."):
        assert state.vivado_excluded(text), text
    for text in ("1. Do not use Vivado\n   for the ASIC numbers.\n2. stop at `sim_rtl`.",
                 "1. Do not run Vivado before\n   sim_rtl passes\n2. 300 MHz target.",
                 "Do not use Vivado\n2. jobs above 4 need a slot.", "Never run Vivado\n2. x"):
        assert state.vivado_excluded(text) == "", text


def test_asp_next_offers_no_vivado_step(tmp_path):
    brief = BRIEF.replace("Stop at `synth_fpga`. No bitstream, no card. Open.", LIMITS)
    assert brief != BRIEF
    root = make_study(tmp_path, brief=brief)  # its plan asks Q1 at synth_fpga
    st = guide.read(root, lint=False)
    assert st.stop_tier == "synth_asic" and st.no_vivado
    found = guide.steps(st)
    cmds = [c for s in found for c in s.commands]
    assert "asp regress --through sim_rtl" in cmds
    assert not any(bounds.vendor_tier(c) for c in cmds), cmds
    assert not any("evidence at synth_fpga" in s.title for s in found)
    assert any("Limits exclude" in s.title and "Q1" in s.title for s in found)


def test_a_vivado_stop_tier_and_no_vivado_is_a_conflict_not_applied(tmp_path):
    limits = "Stop at `synth_fpga`. No Vivado, no card."
    brief = BRIEF.replace("Stop at `synth_fpga`. No bitstream, no card. Open.", limits)
    root = make_study(tmp_path, brief=brief)
    st = guide.read(root, lint=False)
    assert st.stop_tier == "synth_fpga" and st.no_vivado == "" and st.vivado_conflict
    found = guide.steps(st)
    assert any("Limits stop at synth_fpga" in s.title and s.gate == "researcher"
               for s in found)
    assert "asp regress --through synth_fpga" in [c for s in found for c in s.commands]
