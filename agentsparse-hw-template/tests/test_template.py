"""The template as the flow sees it: `asp new` from this checkout, then `asp regress` on
the result, for both flavors. Steps whose tools are absent report skipped, so this runs
anywhere the agentsparse package imports; with Verilator and cocotb present the rtl
testbenches run, with g++ the hls portable build runs. Vendor tools are not invoked
(`--through` stops before Vivado; for hls, `ASP_TEST_VITIS=1` lets csim run)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
agentsparse = pytest.importorskip("agentsparse.flow", reason="agentsparse package not importable")


def asp(*args: str, cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, "-m", "agentsparse.cli", *args], cwd=cwd,
                          capture_output=True, text=True, timeout=1800, env=dict(os.environ))



def test_gitignore_patterns_hold_no_comment():
    """Each .gitignore line is a pattern or a comment, never both: a comment pasted into
    ``sim_build/`` made it ``sim_# build outputs...`` and cocotb's build directory was no
    longer ignored (2026-11-29, a fresh-user study)."""
    lines = (ROOT / ".gitignore").read_text().splitlines()
    assert [ln for ln in lines if "#" in ln and not ln.lstrip().startswith("#")] == []
    assert "sim_build/" in lines

def test_template_manifest_names_existing_paths():
    import tomllib

    manifest = tomllib.loads((ROOT / "template.toml").read_text())
    for flavor in manifest["flavor"].values():
        for rel in flavor["drop"]:
            assert (ROOT / rel).exists(), rel
        assert (ROOT / "hw").exists() and flavor["top"]


def test_committed_headers_match_config():
    from agentsparse.flow import params

    for flavor in ("rtl", "hls"):
        want = params.render(flavor, params.base(ROOT))
        assert (ROOT / params.HEADER[flavor]).read_text() == want, flavor


def test_new_study_holds_no_shared_machinery(tmp_path):
    out = asp("new", "demo", "--flavor", "rtl", "--template", str(ROOT), "--no-git", cwd=tmp_path)
    assert out.returncode == 0, out.stdout + out.stderr
    names = {p.name for p in (tmp_path / "demo").rglob("*")}
    for shared in ("run_regression.sh", "parse_reports.py", "hls_compat.h", "Makefile",
                   "ooc.tcl", "run.tcl", "check_arch.py", "INSTANTIATE.md"):
        assert shared not in names, shared


@pytest.mark.parametrize("flavor,through", [("rtl", "sim_rtl"), ("hls", "sim_c")])
def test_new_then_regress(tmp_path, flavor, through):
    out = asp("new", "demo", "--flavor", flavor, "--template", str(ROOT), "--no-git",
              cwd=tmp_path)
    assert out.returncode == 0, out.stdout + out.stderr
    study = tmp_path / "demo"
    if flavor == "hls" and not os.environ.get("ASP_TEST_VITIS"):
        # keep Vitis out of a unit test run: hide it from the site config lookup
        site = tmp_path / "site.json"
        site.write_text(json.dumps({"tools": {"vitis_hls": str(tmp_path / "absent")}}))
        os.environ["AGENTSPARSE_SITE"] = str(site)
    try:
        run = asp("regress", "--through", through, "--json", cwd=study)
    finally:
        os.environ.pop("AGENTSPARSE_SITE", None)
    result = json.loads(run.stdout)
    assert result["ok"], json.dumps(result["steps"], indent=1)
    rows = [json.loads(line) for line in (study / "results" / "records.jsonl").open()]
    assert any(r["link"] == "function" and r["tier"] == "model" for r in rows)


@pytest.mark.parametrize("flavor", ["rtl", "hls"])
def test_fresh_study_passes_doc_check(tmp_path, flavor):
    """Every backticked name of the worked example's walkthrough resolves in a fresh study,
    with no vendor tool: a fresh hls study failed `asp doc --check` with 16 problems
    (pragma words, the generated RTL's port names, a dropped rtl module, a file the template
    drops), all in walkthrough.hls.md (2026-12-02, a fresh-clone audit)."""
    out = asp("new", "demo", "--flavor", flavor, "--template", str(ROOT), "--no-git",
              cwd=tmp_path)
    assert out.returncode == 0, out.stdout + out.stderr
    check = asp("doc", "--check", cwd=tmp_path / "demo")
    if check.returncode == 3 and "SKIPPED" in check.stderr:
        # a tool the check needs is absent (yosys for the rtl structure, as on the hosted
        # runner): `asp doc` says so and exits 3, like the other tool-dependent steps
        pytest.skip(check.stderr.strip())
    assert check.returncode == 0, check.stdout + check.stderr
    assert " 0 problem(s)" in check.stdout, check.stdout


def test_new_study_carries_agents_md_and_skills(tmp_path):
    """Every study gets the operating procedure and the skills `asp next` points to,
    each a Claude Code skill: <name>/SKILL.md with name and description frontmatter whose
    body points to the package's text (`asp skill show <name>`)."""
    out = asp("new", "demo", "--flavor", "rtl", "--template", str(ROOT), "--no-git", cwd=tmp_path)
    assert out.returncode == 0, out.stdout + out.stderr
    study = tmp_path / "demo"
    assert (study / "AGENTS.md").is_file()
    assert (study / ".claude" / "CLAUDE.md").read_text().strip() == "@../AGENTS.md"
    json.loads((study / ".claude" / "settings.json").read_text())
    skills = sorted(p.parent.name for p in (study / ".claude" / "skills").glob("*/SKILL.md"))
    agents = (study / "AGENTS.md").read_text()
    for name in skills:
        head = (study / ".claude" / "skills" / name / "SKILL.md").read_text().split("---")
        assert head[0] == "" and f"name: {name}\n" in head[1], name
        assert "description: " in head[1], name
        assert f"`{name}`" in agents, f"AGENTS.md does not name the skill {name}"
    # each skill is a pointer to the package's text (asp skill show), and the study is in
    # step with the package: its AGENTS.md is the package's, nothing has drifted
    for name in skills:
        assert f"asp skill show {name}" in (study / ".claude/skills" / name / "SKILL.md"
                                            ).read_text(), name
    assert not (study / ".claude/skills/new-module/idioms.md").exists()
    try:
        from agentsparse.guide import skills as served
    except ImportError:  # a package without `asp skill`
        return
    assert served.drift(study) == [], served.drift(study)
    assert sorted(s.name for s in served.skills()) == skills
    assert "idioms.md" in served.get("new-module").files
    try:
        from agentsparse.guide.advice import SKILLS
    except ImportError:  # a package without `asp next`
        return
    assert set(SKILLS) <= set(skills), set(SKILLS) - set(skills)


def test_study_toml_writes_the_style_keys_the_package_reads():
    """Style contract 1.4 sizes a module by statements: the template wrote
    `max_module_lines = 150`, which `asp lint` then called "no longer read" in every new
    study. The template writes the package's keys, at the package's default."""
    import tomllib
    from agentsparse import study

    style = tomllib.loads((ROOT / "study.toml").read_text())["style"]
    want = study.DEFAULTS["style"]
    assert "max_module_lines" not in style
    assert set(style) <= set(want) | {"s16"}, set(style) - set(want)
    assert style["max_module_statements"] == want["max_module_statements"]


def test_the_template_is_in_step_with_the_package():
    """The template's AGENTS.md and skill pointers are the package's (what `asp check`
    reports and `asp skill sync` rewrites): `asp new` re-writes them in a new study, but a
    stale copy here is what a reader of the template sees (it said 150 code lines)."""
    served = pytest.importorskip("agentsparse.guide.skills",
                                 reason="a package without `asp skill`")
    assert served.drift(ROOT) == [], served.drift(ROOT)


def test_settings_allow_the_read_only_commands():
    """The permission list names the commands a study session runs without asking, and
    asks for the gated ones (AGENTS.md: bitstreams, card runs, GPU evaluations)."""
    perms = json.loads((ROOT / ".claude" / "settings.json").read_text())["permissions"]
    for cmd in ("prove", "lib", "results audit-pack", "replay emu", "skill", "lint", "next"):
        assert f"Bash(asp {cmd}:*)" in perms["allow"], cmd
    for cmd in ("deploy build", "deploy run", "replay eval", "xclbin run", "xclbin record",
                "seq record", "results import", "results retract"):
        assert f"Bash(asp {cmd}:*)" in perms["ask"], cmd
    # only tightening here: no allow rule covers a command that asks
    for rule in perms["allow"]:
        prefix = rule.removeprefix("Bash(").removesuffix(":*)")
        assert not any(a.removeprefix("Bash(").startswith(prefix + " ")
                       for a in perms["ask"] + perms["deny"]), rule
