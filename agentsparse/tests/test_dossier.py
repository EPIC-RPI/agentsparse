"""The feasibility dossier (``asp dossier``): golden rendering of the fixture study, every
citation resolving to a record, empty links shown, privacy, HTML, document parsing."""

import json
import os
import re
import shutil
import subprocess
from html.parser import HTMLParser
from pathlib import Path

import pytest

from agentsparse import __version__, cli, dossier, results
from agentsparse.dossier import docs
from agentsparse.dossier.doc import Para
from agentsparse.dossier.report import PRIVATE_STAMP, DossierError
from agentsparse.hwtools.site import tool_path

needs_verilator = pytest.mark.skipif(tool_path("verilator") is None,
                                     reason="verilator not found (lint reads its tree)")

HERE = Path(__file__).parent / "fixtures" / "dossier"
FIXTURE = HERE / "study"
GOLDEN = HERE / "golden.md"  # the audit
GOLDEN_BRIEF = HERE / "golden_brief.md"  # the brief (dossier.md)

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


def _normal(text: str) -> str:
    return text.replace(f"agentsparse {__version__}", "agentsparse VERSION")


def copy_fixture(tmp_path, name="study"):
    dst = tmp_path / name
    shutil.copytree(FIXTURE, dst, ignore=shutil.ignore_patterns("__pycache__"))
    return dst


def test_golden_dossier():
    d = dossier.build(FIXTURE, lint=False)
    for path, doc in ((GOLDEN, d.audit), (GOLDEN_BRIEF, d.brief)):
        text = _normal(dossier.markdown(doc))
        if os.environ.get("ASP_UPDATE_GOLDEN"):
            path.write_text(text)
        assert text == path.read_text(), f"{path.name}: regenerate with ASP_UPDATE_GOLDEN=1"


GOLDEN_ASIC_BRIEF = HERE / "golden_brief_asic.md"  # the fixture with ASAP7 at its clock


def test_golden_dossier_with_asic_columns(tmp_path):
    """The fixture plus ASAP7 routed area and power at the 300 MHz target
    (``make_fixture.py --asic``): the trade-off table has an ASIC column, with a ratio
    within the flow's spread."""
    root = copy_fixture(tmp_path)
    recs = root / "results" / "records.jsonl"
    recs.write_text(recs.read_text() + (HERE / "asic_records.jsonl").read_text())
    text = _normal(dossier.markdown(dossier.build(root, lint=False).brief))
    if os.environ.get("ASP_UPDATE_GOLDEN"):
        GOLDEN_ASIC_BRIEF.write_text(text)
    assert text == GOLDEN_ASIC_BRIEF.read_text(), "regenerate with ASP_UPDATE_GOLDEN=1"
    assert "Area (µm²) ↓ · `route_asic`" in text  # power is past the 10-column cap here
    assert "905 (×1.01)≈" in text


def test_brief_is_short_and_every_reference_is_in_the_audit():
    d = dossier.build(FIXTURE, lint=False)
    brief = dossier.markdown(d.brief)
    assert len(brief.splitlines()) <= 80
    refs = set(re.findall(r"\{rec:([0-9A-Za-z-]+)\}", " ".join(
        getattr(b, "text", "") + " ".join(c for row in getattr(b, "rows", []) for c in row)
        + " ".join(getattr(b, "items", [])) for b in d.brief.blocks)))
    for blk in d.brief.blocks:  # the sources list sits in a details block
        for inner in getattr(blk, "blocks", []):
            refs |= set(re.findall(r"\{rec:([0-9A-Za-z-]+)\}", " ".join(
                getattr(inner, "items", []))))
    rows = next(b for b in d.audit.blocks if getattr(b, "row_ids", None)
                and "id" in b.header)
    assert refs and refs <= set(rows.row_ids)  # each one has its row in the record list
    # no table cell of the brief holds more than one number's worth of words
    for b in d.brief.blocks:
        if getattr(b, "kind", "") == "tradeoff":
            assert all(len(c.split()) <= 6 for row in b.rows for c in row[1:])


def test_every_citation_is_a_record():
    doc = dossier.build(FIXTURE, lint=False).audit
    ids = {r["id"] for r in results.load(FIXTURE)}
    cited = set()
    for b in doc.blocks:
        texts = [getattr(b, "text", "")] + [c for row in getattr(b, "rows", []) for c in row]
        texts += getattr(b, "items", []) + [getattr(b, "caption", "")]
        for t in texts:
            cited |= set(re.findall(r"\{rec:([0-9A-Za-z-]+)\}", t))
    assert cited and cited <= ids
    # every ok record that is the latest of its point is cited somewhere
    shown = {r["id"] for r in results.load(FIXTURE) if r["ok"]}
    assert len(cited & shown) >= 40


def test_numbers_in_link_tables_come_from_records():
    """Each metric cell of the link tables is a record value (or candidate / baseline)."""
    rows = results.load(FIXTURE)
    values = {dossier.evidence.fmt(v["value"]) for r in rows for v in r["metrics"].values()}
    values |= {dossier.evidence.fmt(v) for r in rows for v in r["params"].values()}
    doc = dossier.build(FIXTURE, lint=False).audit
    checked = 0
    for b in doc.blocks:
        if not hasattr(b, "rows") or "record" not in getattr(b, "header", []):
            continue
        skip = {i for i, h in enumerate(b.header) if h == "runs"}
        for row in b.rows:
            for i, c in enumerate(row):
                if i in skip or "{rec:" in c or c in ("", "candidate", "baseline") \
                        or c.startswith("`"):
                    continue
                head = c.split(" (")[0]  # drop "(×ratio)" and "(same values)"
                for part in head.split(" / "):
                    if re.fullmatch(r"-?[0-9.e+]+|yes|no", part):
                        assert part in values, (c, part)
                        checked += 1
    assert checked > 50


def test_empty_study_shows_no_evidence_everywhere(tmp_path):
    root = tmp_path / "empty"
    root.mkdir()
    (root / "study.toml").write_text('[study]\nname = "empty"\ntop = "u"\n')
    d = dossier.build(root, lint=False)
    text = dossier.markdown(d.audit)
    for heading in ("1. Questions in full", "2. Function", "3. Cost of the unit",
                    "4. Behaviour against the baseline", "5. Projection to the landing spot",
                    "6. Tier fidelity", "7. Hardware walkthrough index",
                    "8. Waivers and open assumptions", "9. What was not done",
                    "10. Record health", "Appendix: records"):
        assert f"## {heading}" in text
    assert text.count("**No evidence yet.**") == 5  # function, accuracy, cost, behaviour, proj.
    assert "states no questions" in text and "There is no `contract.md`" in text
    brief = dossier.markdown(d.brief)
    assert "**No headline number yet**" in brief and "no brief.md" in brief


def test_private_study_is_stamped_and_refuses_public(tmp_path):
    root = copy_fixture(tmp_path)
    toml = root / "study.toml"
    toml.write_text(toml.read_text().replace('visibility = "open"', 'visibility = "private"'))
    doc = dossier.build(root, lint=False).audit
    text = dossier.markdown(doc)
    sections = re.split(r"^## ", text, flags=re.M)
    assert len(sections) > 10
    assert PRIVATE_STAMP in sections[0]
    for sec in sections[1:]:
        assert sec.split("\n", 3)[2] == f"> **{PRIVATE_STAMP}**", sec[:80]
    page = dossier.html_page(doc)
    assert 'class="stamp stamp-fixed"' in page and page.count(PRIVATE_STAMP) == len(sections)
    brief = dossier.markdown(dossier.build(root, lint=False).brief)  # the brief too
    parts = re.split(r"^## ", brief, flags=re.M)
    assert PRIVATE_STAMP in parts[0] and all(PRIVATE_STAMP in x for x in parts[1:])
    with pytest.raises(DossierError, match="private"):
        dossier.build(root, lint=False, public=True)
    assert cli.main(["-C", str(root), "dossier", "--public", "--no-lint"]) == 1
    assert not (root / "dossier.md").exists()


def test_open_study_with_a_private_record_is_stamped(tmp_path):
    root = copy_fixture(tmp_path)
    path = root / "results" / "records.jsonl"
    lines = path.read_text().splitlines()
    rec = json.loads(lines[0])
    rec["visibility"] = "private"
    path.write_text("\n".join([json.dumps(rec)] + lines[1:]) + "\n")
    assert dossier.build(root, lint=False).audit.stamp == PRIVATE_STAMP
    with pytest.raises(DossierError):
        dossier.build(root, lint=False, public=True)


class _Checker(HTMLParser):
    VOID = {"meta", "br", "img", "hr", "link", "input"}

    def __init__(self):
        super().__init__()
        self.stack, self.ids, self.hrefs, self.external = [], set(), [], []

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if "id" in a:
            self.ids.add(a["id"])
        if tag == "a":
            self.hrefs.append(a.get("href", ""))
        # an inline script is part of the page; anything loaded from elsewhere is not
        if (tag in ("script", "link", "img") and (a.get("src") or a.get("href"))) \
                or (a.get("src") or "").startswith("http"):
            self.external.append(tag)
        if tag not in self.VOID:
            self.stack.append(tag)

    def handle_endtag(self, tag):
        assert self.stack and self.stack[-1] == tag, (tag, self.stack[-3:])
        self.stack.pop()


def test_html_is_self_contained_and_links_resolve(tmp_path):
    root = copy_fixture(tmp_path)
    assert cli.main(["-C", str(root), "dossier", "--html", "--no-lint"]) == 0
    page = (root / "dossier.html").read_text()
    audit = (root / "audit.html").read_text()
    md = (root / "dossier.md").read_text()
    assert md.startswith("# Feasibility dossier: fixture-gather")
    assert (root / "audit.md").read_text().startswith("# Feasibility audit: fixture-gather")
    checks = {}
    for name, text in (("brief", page), ("audit", audit)):
        chk = checks[name] = _Checker()
        chk.feed(text)
        assert chk.stack == [] and chk.external == []
        assert "prefers-color-scheme: dark" in text
    links = [h[1:] for h in checks["audit"].hrefs if h.startswith("#")]
    assert links and all(h in checks["audit"].ids for h in links)
    # the brief links into the audit (records, sections), and every target exists there
    to_audit = [h.split("#", 1)[1] for h in checks["brief"].hrefs
                if h.startswith("audit.html#")]
    assert to_audit and all(h in checks["audit"].ids for h in to_audit)
    assert "<title>Feasibility dossier: fixture-gather</title>" in page
    # a link written for the one-page dossier (dossier.html#r-<id>) is sent to the audit
    assert "location.replace('audit.html'+h)" in page


def test_untimed_est_fpga_pairs_with_clocked_synth_fpga(tmp_path):
    root = tmp_path / "untimed"
    root.mkdir()
    (root / "study.toml").write_text('[study]\nname = "untimed"\ntop = "u"\n')
    results.append(root, results.record(root, link="cost", tier="est_fpga", metrics={"lut": 50},
                                        tools={"yosys": "0.6"}, estimated=True, params={"K": 1}))
    results.append(root, results.record(root, link="cost", tier="synth_fpga",
                                        metrics={"lut": 100}, tools={"vivado": "2023.2"},
                                        estimated=False, params={"K": 1, "clk_mhz": 300.0}))
    text = dossier.markdown(dossier.build(root, lint=False).audit)
    assert '<a id="verdict"></a>\n## 1. Questions in full' in text
    assert '<a id="fidelity"></a>\n## 6. Tier fidelity' in text
    assert "| lut | `est_fpga` | `synth_fpga` | 1 | ×0.5 |" in text


def test_stale_records_are_reported(tmp_path):
    if shutil.which("git") is None:
        pytest.skip("git not available")
    root = copy_fixture(tmp_path)
    (root / "results" / "records.jsonl").write_text("")

    def git(*args):
        subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True,
                       env={**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t",
                            "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t"})

    git("init", "-q")
    git("add", "-A")
    git("commit", "-qm", "a")
    results.append(root, results.record(root, link="cost", tier="synth_fpga",
                                        metrics={"lut": 10}, params={"BLOCK": 1}))
    # gather_unit does not instantiate gather_count: not in the record's file list
    (root / "hw" / "rtl" / "gather_count.sv").write_text("// changed\n")
    git("commit", "-qam", "b")
    text = dossier.markdown(dossier.build(root, lint=False).audit)
    assert "an input they consumed" not in text and "nothing they consumed changed" in text
    unit = root / "hw" / "rtl" / "gather_unit.sv"
    unit.write_text(unit.read_text().replace("endmodule", "  gather_count u_count ();\n"
                                             "endmodule"))
    git("commit", "-qam", "c")
    text = dossier.markdown(dossier.build(root, lint=False).audit)
    assert "an input they consumed changed since (`hw/rtl/gather_unit.sv`: code changed)" \
        in text


def test_records_sharing_an_input_are_counted_once_not_marked(tmp_path):
    """A model record that names no producer only *shares* the golden tests' imports:
    one line counts them, and none is marked stale."""
    if shutil.which("git") is None:
        pytest.skip("git not available")
    root = copy_fixture(tmp_path)
    (root / "results" / "records.jsonl").write_text("")
    (root / "model" / "helper.py").write_text("K = 1\n")
    (root / "model" / "test_helper.py").write_text("import helper\n\n\ndef test_k():\n"
                                                   "    assert helper.K\n")

    def git(*args):
        subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True,
                       env={**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t",
                            "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t"})

    git("init", "-q")
    git("add", "-A")
    git("commit", "-qm", "a")
    for k in (1, 2, 3):
        results.append(root, results.record(root, unit="nowhere", link="function",
                                            tier="model", metrics={"bit_exact": True},
                                            params={"BLOCK": k}))
    git("add", "-A")
    git("commit", "-qm", "records")
    (root / "model" / "helper.py").write_text("K = 2\n")
    git("commit", "-qam", "c")
    d = dossier.build(root, lint=False)
    text = dossier.markdown(d.audit)
    assert "3 record(s) shown (`model`) share this input: `model/helper.py` (code changed)" \
        in text
    assert "an input they consumed changed" not in text


@needs_verilator
def test_lint_runs_when_asked():
    doc = dossier.build(FIXTURE, lint=True).audit
    assert any(isinstance(b, Para) and "`asp lint`" in b.text and "generated" in b.text
               for b in doc.blocks)


# --- document parsing --------------------------------------------------------------------


def test_document_parsing(tmp_path):
    brief = docs.read(FIXTURE / "brief.md")
    assert docs.questions(brief)[2].startswith("Port efficiency against")
    contract = docs.read(FIXTURE / "contract.md")
    assert docs.contract_status(contract) == "approved (synthetic)"
    prov, other = docs.assumptions(contract)
    assert len(prov) == 2 and other == ["Ties do not arise: indices are unique."]
    plan = docs.evidence_plan(contract, ("sim_rtl", "route_asic", "fpga", "eval", "projection"))
    assert plan[2].link == "cost" and plan[2].tier == "route_asic"
    assert plan[2].metrics == ["area_um2", "fmax_mhz"]
    assert plan[4].link == "projection" and plan[4].tier == "projection"
    # table form, and prose assumptions split into sentences
    c = tmp_path / "contract.md"
    c.write_text("# C\n\nStatus: **draft**. More.\n\n## 5. Assumptions invented\nA is "
                 "fixed (*provisional*). B is settled.\n\n## 8. Evidence plan\n"
                 "| Q | link | tier |\n|---|---|---|\n| Q1 | cost | `synth_fpga` |\n")
    cd = docs.read(c)
    assert docs.contract_status(cd) == "draft"
    assert docs.assumptions(cd) == (["A is fixed (*provisional*)."], ["B is settled."])
    assert docs.evidence_plan(cd, ("synth_fpga",))[1].tier == "synth_fpga"
    # the template's guidance text counts as not written
    t = tmp_path / "brief.md"
    t.write_text("# <study name>\n\n## Questions\nThe feasibility questions to answer, in "
                 "priority order.\n")
    assert docs.questions(docs.read(t)) == []


# --- roles, variants, mutation evidence, points of interest, tool notes (results.md) ----


def _add(study, **kw):
    results.append(study, results.record(study, **kw))


def test_variants_side_by_side_and_baseline_apart(tmp_path):
    s = copy_fixture(tmp_path)
    for block, area in ((1, 1500.0), (4, 1600.0)):
        _add(s, link="cost", tier="route_asic", variant="alt",
             params={"BLOCK": block, "N": 4096, "corner": "tt", "clk_mhz": 1000.0},
             metrics={"area_um2": area, "fmax_mhz": 1000.0}, tools={"openroad": "x"})
    text = dossier.markdown(dossier.build(s, lint=False).audit)
    q2 = _q(text, 2)
    assert "variant `alt`: area_um2" in q2 and "baseline: area_um2 900" in q2
    assert q2.index("variant `alt`") < q2.index("baseline:")
    table = text[text.index("**ASAP7 post-route"):].split("\n\n")[1]
    assert "| variant |" in table.splitlines()[0]
    rows = [ln for ln in table.splitlines()[2:]]
    roles = [ln.split("|")[3].strip() for ln in rows]
    assert roles.count("baseline") <= 2 and "alt" in table


def test_mutation_record_is_testbench_evidence_not_a_failed_run(tmp_path):
    s = copy_fixture(tmp_path)
    rec = results.record(s, link="function", tier="sim_rtl", ok=True,
                         params={"BLOCK": 1, "N": 4096},
                         metrics={"mutants_total": 12, "mutants_killed": 9,
                                  "mutants_survived": (3, "count"),
                                  "mutants_equivalent": (0, "count"),
                                  "mutants_invalid": (0, "count"),
                                  "mutation_score": (0.75, "ratio")},
                         tools={"verilator": "5"})
    results.append(s, rec)
    crashed = results.record(s, link="function", tier="sim_rtl", ok=False,
                             params={"BLOCK": 4, "N": 4096},
                             metrics={"mutants_total": 12, "mutants_killed": 0},
                             tools={"verilator": "5"}, note="mutator crashed")
    results.append(s, crashed)
    text = dossier.markdown(dossier.build(s, lint=False).audit)
    table = text[text.index("**Mutation testing"):]
    assert "| 9 | 3 |" in table and "0.75" in table and "not discussed in decisions.md" in table
    health = text.split("## 10.")[1].split("## Appendix")[0]
    assert rec["id"].rsplit("-", 1)[-1] not in health
    assert crashed["id"].rsplit("-", 1)[-1] in health
    assert _q(text, 7).count("9") >= 1
    suffix = rec["id"].rsplit("-", 1)[-1]
    with (s / "decisions.md").open("a") as fh:
        fh.write(f"\n## 2026-11-03: mutation survivors\n\nThe 3 survivors of …{suffix} are "
                 "reset values rewritten before use; justified.\n")
    text = dossier.markdown(dossier.build(s, lint=False).audit)
    # prose is not a survivor's state (review of 2026-11-27): it is said as discussed only
    assert "discussed in decisions.md (2026-11-03: mutation survivors)" in text
    assert "3 survivor(s): 3 state not recorded" in text and "survivors justified" not in text


def test_evidence_plan_points_restrict_the_verdict(tmp_path):
    s = copy_fixture(tmp_path)
    c = (s / "contract.md").read_text().replace(
        "Q3: behaviour at `fpga` (`port_efficiency`, `time_us`).",
        "Q3: behaviour at `fpga` (`port_efficiency`, `time_us`) at BLOCK = 4.")
    (s / "contract.md").write_text(c + "\nA closing paragraph about N = 64 is not a plan.\n")
    text = dossier.markdown(dossier.build(s, lint=False).audit)
    q3 = _q(text, 3)
    assert "at BLOCK=4 (evidence plan)" in q3 and "BLOCK=1:" not in q3
    q7 = _q(text, 7)
    assert "N=64" not in q7


def test_plan_where_parsing():
    names = {"K", "N_IN"}
    assert docs.plan_where("over K at N_IN = 5632, candidate beside", names) == {
        "N_IN": [5632]}
    assert docs.plan_where("K = 704, 1056, 1408 against dense", names) == {
        "K": [704, 1056, 1408]}
    assert docs.plan_where("ACT_W = 8 and K = N_IN", names) == {}
    assert docs.plan_where("at N_IN = 5632.", names) == {"N_IN": [5632]}


def test_tool_generic_note_is_not_quoted_as_the_studys(tmp_path):
    from agentsparse.hwtools.synth import YOSYS_XILINX_CALIBRATION

    s = copy_fixture(tmp_path)
    _add(s, link="cost", tier="est_fpga", params={"BLOCK": 1, "N": 4096},
         metrics={"lut": 100}, tools={"yosys": "0.4"},
         note="yosys synth_xilinx estimate; " + YOSYS_XILINX_CALIBRATION)
    text = dossier.markdown(dossier.build(s, lint=False).audit)
    assert "[tool-generic calibration note" in text
    assert "3969 vs 7409" not in text


def test_summary_helpers_take_nested_parameter_values():
    """An imported document may carry a table as a parameter value (an engine option)."""
    from agentsparse.dossier import report

    rows = [{"params": {"engine": {"backend": "card"}, "n": 2}},
            {"params": {"engine": {"backend": "fastsim"}, "n": 1}},
            {"params": {"engine": {"backend": "card"}, "n": 1}}]
    assert len(report._values(rows, "engine")) == 2
    assert report._mode(rows, "engine") == {"backend": "card"}
    assert report._values(rows, "n") == [1, 2] and report._mode(rows, "n") == 1


def test_dossier_and_groups_take_a_table_valued_parameter_that_varies(tmp_path):
    """A parameter whose values are tables or lists (an imported document's
    engine option) and that varies across the records chose the trade-off rows and crashed
    the dossier (unhashable row keys, ``set`` of values); ``asp results table --group-by``
    on it crashed the same way."""
    import copy

    from agentsparse.results import table_groups

    root = copy_fixture(tmp_path)
    rows = []
    for i, r in enumerate(results.load(root)):
        r = copy.deepcopy(r)
        r["params"] = {"engine": {"backend": ["card", "fastsim", "sim"][i % 3]}, "lst": [i % 2]}
        rows.append(r)
    (root / "results" / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    d = dossier.build(root, lint=False)
    brief = dossier.markdown(d.brief)
    dossier.markdown(d.audit)
    assert 'engine = {"backend": "card"}' in brief
    for by in ("engine", "lst"):
        groups = table_groups.group(rows, [by], ["mean"])
        assert sum(g["n"] for g in groups) == len(rows)
    seen = [v for g in table_groups.group(rows, ["engine"], ["mean"]) for v in g["engine"]]
    assert {json.dumps(v) for v in seen} <= {json.dumps({"backend": b})
                                             for b in ("card", "fastsim", "sim")}


def test_a_superseded_citation_keeps_its_number_check_and_its_failed_mark(tmp_path):
    """Superseding a cited record leaves the verdict's number
    check on (against the record's own numbers) and a cited failed run stays a negative
    result in the record health."""
    from agentsparse import results

    root = copy_fixture(tmp_path)
    (root / "verdict.md").write_text("# Verdict\n\n## Answer: Q2\n\nThe routed unit takes "
                                     "999 LUT (`336898`) at BLOCK 1.\n")
    (root / "decisions.md").write_text((root / "decisions.md").read_text()
                                       + "\nThe failed run 6ef362 is a negative result.\n")
    plain = dossier.markdown(dossier.build(root, lint=False).audit)
    assert "it states 999 LUT beside" in plain
    results.supersede(root, ["336898", "6ef362"], "rev2", "the next design", force=True)
    audit = dossier.markdown(dossier.build(root, lint=False).audit)
    assert "it states 999 LUT beside" in audit and "which records 430" in audit
    assert "1 failed run(s) were superseded by a later design revision" in audit
    assert "1 the author cites stay negative results" in audit
    assert "`20261101T100002-6ef362`" in audit and "**FAILED**" in audit
