"""Dossier fixes from a user study: the contract Status vocabulary, the author's
written answer per question, tables split by scope and workload class, staleness that
ignores comment/layout-only changes, and retracted records."""

import os
import re
import shutil
import subprocess

import pytest

from agentsparse import dossier, results
from agentsparse.dossier import docs, staleness
from agentsparse.dossier.doc import Para, Table


def _q(text: str, n: int) -> str:
    """Question ``n``'s section of the audit (status, evidence bullets, author's statement)
    on one line, bullets joined by "; "."""
    sec = text.split(f"\n### Q{n}. ", 1)[1]
    sec = re.split(r"\n#{2,3} ", sec, maxsplit=1)[0]
    return "; ".join(ln[2:] if ln.startswith("- ") else ln
                     for ln in sec.splitlines() if ln.strip())



@pytest.fixture(autouse=True)
def _restore_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


BRIEF = """# s

## Unit
A cell.

## Questions
1. Area of the cell and of the core in ASAP7.
2. Is there a K worth using? A direct answer.
"""

CONTRACT = """# Contract

{status}

## 8. Evidence plan
- Q1: cost at `synth_asic` (`area_um2`)
- Q2: cost at `synth_asic` (`area_um2`)
"""


def make(tmp_path, status="Status: **approved** (2026-11-20, by the researcher)."):
    root = tmp_path / "s"
    root.mkdir()
    (root / "study.toml").write_text('[study]\nname = "s"\ntop = "mul"\n'
                                     '[harness]\nname = "replay"\n')
    (root / "brief.md").write_text(BRIEF)
    (root / "contract.md").write_text(CONTRACT.format(status=status))
    return root


def add(root, **kw):
    kw.setdefault("link", "cost")
    kw.setdefault("tier", "synth_asic")
    kw.setdefault("tools", {"yosys": "0.6"})
    rec = results.record(root, **kw)
    results.append(root, rec)
    return rec


def populate(root):
    out = {}
    for scope, area, base in (("cell", 48.0, 58.0), ("core", 12900.0, 13000.0)):
        for k in (4, 8):
            out[(scope, k)] = add(root, metrics={"area_um2": area - k}, variant="sm",
                                  params={"SCOPE": scope, "K": k})
            out[(scope, k, "b")] = add(root, metrics={"area_um2": base}, role="baseline",
                                       variant="exact", params={"SCOPE": scope, "K": k})
    return out


def text_of(root):
    return dossier.markdown(dossier.build(root, lint=False).audit)


# --- (a) contract status --------------------------------------------------------------


@pytest.mark.parametrize("line, state", [
    ("Status: **approved** (2026-11-20, self-approved by the\nstudy agent because the "
     "researcher is away; written for review: every decision the brief\ndid not make is "
     "listed in section 5 and marked *provisional*).", "approved"),
    ("Written by the agent. Status: **approved** (2026-11-20, by the study agent).",
     "approved"),
    ("Status: approved-by-agent (researcher away)", "approved-by-agent"),
    ("Status: `approved-by-agent`.", "approved-by-agent"),
    ("Status: **draft**. More.", "draft"),
    ("Status: approved by the agent", "unclear"),
    ("Status: not approved", "unclear"),
    ("Status: approved-by-agents", "unclear"),
    ("No status here.", "missing"),
])
def test_status_vocabulary(tmp_path, line, state):
    c = tmp_path / "contract.md"
    c.write_text(f"# C\n\n{line}\n\n## 1. Restatement\nx\n")
    assert docs.contract_state(docs.read(c)).state == state


def test_status_in_dossier(tmp_path):
    old_line = ("Status: **approved** (2026-11-20, self-approved by the study agent; every "
                "decision the brief did not make is listed).")
    text = text_of(make(tmp_path, old_line))
    assert "not approved" not in text and "human gate" not in text  # the substring bug
    shutil.rmtree(tmp_path / "s")
    text = text_of(make(tmp_path, "Status: approved-by-agent (researcher away)."))
    assert "not yet reviewed by the researcher" in text
    assert "approved by the agent only" in text and "human gate before hardware" in text
    shutil.rmtree(tmp_path / "s")
    text = text_of(make(tmp_path, "Status: approved by the agent, pending review."))
    assert 'status unclear**: "Status: approved by the agent, pending review"' in text
    assert "write `Status: draft`, `approved` or `approved-by-agent`" in text


# --- (b) the author's written answer ----------------------------------------------------


def test_written_answer_cites_records(tmp_path):
    root = make(tmp_path)
    recs = populate(root)
    rid = recs[("cell", 8)]["id"]
    suffix = rid.rsplit("-", 1)[-1]
    (root / "decisions.md").write_text(
        "# Decisions\n\n## 2026-11-20: done\nx\n\n"
        f"## Answer: Q2\n\nK = 8 saves area (`{suffix}`, against "
        f"{recs[('cell', 8, 'b')]['id']}); the decade of work is added.\n\n"
        "## Answer: Q1\n\nSmall, see above.\n\n## Answer: Q9\n\nNothing.\n")
    doc = dossier.build(root, lint=False).audit
    # the audit quotes each statement in full under its question
    paras = [b.text for b in doc.blocks if isinstance(b, Para)
             and "the author's statement" in b.text]
    q1, q2 = paras
    assert "{rec:" + rid + "}" in q2 and "{rec:" + recs[("cell", 8, "b")]["id"] + "}" in q2
    assert "decisions.md, the author's statement" in q2 and "Warning" not in q2
    assert "decade" in q2 and "added" in q2  # hex-looking words that are not ids stay
    assert "**Warning: it cites no record" in q1
    text = dossier.markdown(doc)
    assert "The author's answer to question 1 (decisions.md) cites no record" in text
    assert "`## Answer: Q9`, but the brief has no question 9" in text
    # verdict.md wins over decisions.md
    (root / "verdict.md").write_text(f"# Verdict\n\n## Answer: Q1\n\nCell {rid}.\n")
    text = text_of(root)
    assert "verdict.md, the author's statement:* Cell" in text
    assert "answered in both verdict.md and decisions.md" in text


def test_written_answer_ambiguous_or_retracted(tmp_path):
    root = make(tmp_path)
    recs = populate(root)
    rid = recs[("core", 4)]["id"]
    results.retract(root, [rid], "core routed with the wrong utilisation")
    (root / "decisions.md").write_text(f"# D\n\n## Answer: Q1\n\nCore {rid}.\n")
    text = text_of(root)
    assert f"it cites `{rid}`, which is retracted" in text


# --- (c) scopes and workload classes ------------------------------------------------------


def test_tables_split_by_scope_and_show_k(tmp_path):
    root = make(tmp_path)
    populate(root)
    doc = dossier.build(root, lint=False).audit
    cost = [b for b in doc.blocks if isinstance(b, Table) and "synth_asic" in b.caption]
    assert [("scope `cell`" in t.caption, "scope `core`" in t.caption) for t in cost] == [
        (True, False), (False, True)]
    for t in cost:
        assert "K" in t.header and len(t.rows) == 2  # two points of one variant, K shown
        assert sorted(r[t.header.index("K")] for r in t.rows) == ["4", "8"]
    text = dossier.markdown(doc)
    row = _q(text, 1)
    assert "**scope `cell`**: area_um2" in row and "**scope `core`**: area_um2" in row


def test_workload_class_and_fidelity_split(tmp_path):
    root = make(tmp_path)
    for scope, wl, lo, hi in (("cell", "uniform-exhaustive", 10, 10),
                              ("core", "model.layers.10.mlp.down_proj", 90, 100)):
        for tier, v in (("model", lo), ("sim_rtl", hi)):
            add(root, link="function", tier=tier, workload=wl, tools={"numpy": "2"},
                metrics={"cycles": v}, params={"SCOPE": scope})
    doc = dossier.build(root, lint=False).audit
    caps = [b.caption for b in doc.blocks if isinstance(b, Table) and "point(s)" in b.caption]
    assert any("scope `cell`, uniform operands" in c for c in caps)
    assert any("scope `core`, captured workload" in c for c in caps)
    fid = next(b for b in doc.blocks if isinstance(b, Table) and "cheaper tier" in b.header)
    assert fid.header[:3] == ["metric", "scope", "workload"]
    assert [(r[1], r[2], r[6]) for r in fid.rows] == [("cell", "uniform", "×1"),
                                                      ("core", "captured", "×0.9")]


# --- (d) staleness ----------------------------------------------------------------------


def test_change_kind_rules():
    sv = "module m; // a comment\n  assign y = a + b; /* block */\nendmodule\n"
    assert staleness.change_kind("hw/rtl/m.sv", sv, "module m;\nassign y = a+b;\nendmodule") \
        is None
    assert staleness.change_kind("hw/rtl/m.sv", sv, sv.replace("a + b", "a - b")) \
        == "code changed"
    assert staleness.change_kind("hw/rtl/m.sv", 'x = "a // b";', 'x = "a";') == "code changed"
    assert staleness.change_kind("hw/rtl/m.sv", "wire a b;", "wire ab;") == "code changed"
    py = '"""Doc."""\nimport os\nimport sys\n\n\ndef f(x):\n    """Doc."""\n    return x  # c\n'
    assert staleness.change_kind("model/m.py", py, py.replace("# c", "").replace(
        '"""Doc."""\n    ', "")) is None
    assert staleness.change_kind("model/m.py", py, py.replace(
        "import os\nimport sys", "import sys\nimport os")) is None  # import order only
    assert staleness.change_kind("tb/t.py", py, py.replace("import os\n", "")) \
        == "imports changed"
    assert staleness.change_kind("model/m.py", py, py.replace("return x", "return -x")) \
        == "code changed"
    assert staleness.change_kind("model/m.py", py, "def (") == "changed (does not parse)"
    assert staleness.change_kind("study.toml", "a = 1 # c\n", "a   = 1\n") is None
    assert staleness.change_kind("study.toml", "a = 1\n", "a = 2\n") == "values changed"
    assert staleness.change_kind("x/new.sv", None, "x") == "added"
    # an unused import of an outside module removed (ruff F401): ignored when the caller
    # says which modules are outside the study; a used one, or an added one, is not
    outside = lambda m: m != "helpers"  # noqa: E731
    assert staleness.change_kind("tb/t.py", py, py.replace("import os\n", ""), outside) is None
    used = py.replace("return x", "return os.sep")
    assert staleness.change_kind("tb/t.py", used, used.replace("import os\n", ""), outside) \
        == "imports changed"
    assert staleness.change_kind("tb/t.py", py, py.replace("import os\n", "import re\n"),
                                 outside) == "imports changed"
    local = py.replace("import sys", "import helpers")
    assert staleness.change_kind("tb/t.py", local, local.replace("import helpers\n", ""),
                                 outside) == "imports changed"


def test_comment_only_change_is_not_stale(tmp_path):
    if shutil.which("git") is None:
        pytest.skip("git not available")
    root = make(tmp_path)
    (root / "hw" / "rtl").mkdir(parents=True)
    (root / "tb").mkdir()
    (root / "hw" / "rtl" / "m.sv").write_text("module m;\nassign y = a;\nendmodule\n")
    (root / "tb" / "test_m.py").write_text("import cocotb\nimport numpy as np\n")

    def git(*args):
        subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True,
                       env={**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t",
                            "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t"})

    git("init", "-q")
    git("add", "-A")
    git("commit", "-qm", "a")
    add(root, metrics={"area_um2": 1.0}, params={"SCOPE": "cell"})
    add(root, link="function", tier="sim_rtl", metrics={"bit_exact": True},
        tools={"verilator": "5"}, params={"SCOPE": "cell"})
    (root / "hw" / "rtl" / "m.sv").write_text("// what m does\nmodule m;\n  assign y = a;"
                                              "  /* wire */\nendmodule\n")
    (root / "tb" / "test_m.py").write_text("import cocotb\nimport numpy as np\nimport os\n")
    git("commit", "-qam", "b")
    text = text_of(root)
    # the testbench change is not comment-only: the simulation record is stale ...
    assert "(`sim_rtl`) come from commit" in text and "`tb/test_m.py`: imports changed" in text
    assert "1 other file(s) changed only in comments, layout, import order or unused " \
        "imports" in text
    # ... the synthesis record does not depend on tb/, and hw/ changed only in comments
    bullets = [line for line in text.splitlines() if line.startswith("- ")]
    notes = [line for line in text.splitlines() if "still describe the current" in line]
    assert not any("synth_asic" in b for b in bullets)
    assert len(notes) == 1 and "(`synth_asic`) come from commit" in notes[0]


# --- retraction in the dossier ------------------------------------------------------------


def test_dossier_skips_retracted(tmp_path):
    root = make(tmp_path)
    recs = populate(root)
    bad = recs[("cell", 4)]
    results.retract(root, [bad["id"]], "ran at the wrong clock")
    doc = dossier.build(root, lint=False).audit
    text = dossier.markdown(doc)
    assert "1 retracted and left out" in text
    tables = [b for b in doc.blocks if isinstance(b, Table)]
    appendix, retracted = tables[-2], tables[-1]
    assert bad["id"] not in {r[1].strip("`") for r in appendix.rows}
    assert retracted.rows[0][0] == f"`{bad['id']}`" and retracted.rows[0][-1] == \
        "ran at the wrong clock"
    assert "run(s) failed" not in text  # the retraction record is not a failed run


# --- explicit retraction and unlabelled vs labelled pairing ------------------------------


def test_unlabelled_records_retracted_and_never_paired_with_a_labelled_baseline(tmp_path):
    root = make(tmp_path)

    def put(**kw):
        return add(root, **kw)

    # unlabelled candidates K=4 and K=8; K=4 is explicitly retracted when re-run under a label
    old4 = put(metrics={"area_um2": 44.0}, params={"SCOPE": "cell", "K": 4})
    old8 = put(metrics={"area_um2": 40.0}, params={"SCOPE": "cell", "K": 8})
    gone = put(metrics={"area_um2": 1.0}, params={"SCOPE": "cell", "K": 2})
    results.retract(root, [gone["id"]], "probe")
    for k in (4, 8):
        put(metrics={"area_um2": 58.0}, role="baseline", variant="exact",
            params={"SCOPE": "cell", "K": k})
    put(metrics={"area_um2": 44.0}, variant="sm", params={"SCOPE": "cell", "K": 4})
    results.retract(root, [old4["id"]], "superseded by labelled sm re-run")
    put(metrics={"area_um2": 42.0}, variant="sm", params={"SCOPE": "cell", "K": 8})
    doc = dossier.build(root, lint=False).audit
    text = dossier.markdown(doc)
    assert "2 retracted and left out" in text
    q1 = _q(text, 1)
    # the unlabelled K=8 record stays, once, under a clearly named group ...
    assert q1.count("no variant label (recorded without --variant)") == 1
    assert old4["id"][-6:] not in q1.split("variant `sm`")[0]
    # ... and its ratio is not taken against the labelled baseline
    unl = q1.split("no variant label (recorded without --variant): ")[1].split("; variant")[0]
    assert old8["id"][-6:] in unl and "candidate ÷ baseline" not in unl
    assert "variant `sm`" in q1 and "candidate ÷ baseline ×0.724 to ×0.759" in q1
    # retracted records appear nowhere in the body
    body = text.split("## Appendix")[0]
    assert gone["id"][-6:] not in body and old4["id"][-6:] not in body
