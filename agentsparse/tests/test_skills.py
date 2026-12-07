"""Skills and the study operating procedure served by the package (guide/skills.py,
``asp skill``), drift between a study and the package (``asp check``), and the commands
the skills and the prompts name all exist."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pytest

from agentsparse import cli
from agentsparse.guide import advice, skills

PKG = Path(__file__).resolve().parents[1]


def test_every_skill_asp_next_names_is_served():
    names = {s.name for s in skills.skills()}
    assert set(advice.SKILLS) <= names
    for s in skills.skills():
        assert s.description, s.name
        assert skills.text(s.name).startswith(f"---\nname: {s.name}\n")
    assert "idioms.md" in skills.get("new-module").files
    assert "top k" in skills.text("new-module", "idioms.md").lower()
    with pytest.raises(skills.SkillError):
        skills.get("no-such-skill")
    with pytest.raises(skills.SkillError):
        skills.text("new-module", "absent.md")


def test_rules_name_every_skill():
    rules = skills.rules()
    for s in skills.skills():
        assert f"`{s.name}`" in rules, s.name
    assert "asp skill show" in rules


def test_sync_then_no_drift_and_old_copies_are_found(tmp_path):
    study = tmp_path / "s"
    study.mkdir()
    drift = skills.drift(study)
    assert any("AGENTS.md is missing" in d for d in drift)
    assert len(drift) == 1 + len(skills.skills())
    # an old full copy (a study made before the package served the skills)
    old = study / ".claude" / "skills" / "new-module"
    old.mkdir(parents=True)
    (old / "SKILL.md").write_text("---\nname: new-module\ndescription: x\n---\nold text\n")
    (old / "idioms.md").write_text("old idioms\n")
    (study / "AGENTS.md").write_text("an edited procedure\n")
    drift = skills.drift(study)
    assert any("AGENTS.md differs" in d for d in drift)
    assert any("new-module" in d and "old copy" in d for d in drift)
    written = skills.sync(study)
    assert study / "AGENTS.md" in written and not (old / "idioms.md").exists()
    assert skills.drift(study) == []
    assert "asp skill show new-module" in (old / "SKILL.md").read_text()
    assert skills.sync(study) == []  # in step: nothing to write
    # a study's own skill is its business; a pointer to a skill the package lost is not
    own = study / ".claude" / "skills" / "mine"
    own.mkdir()
    (own / "SKILL.md").write_text("---\nname: mine\ndescription: y\n---\nmy own\n")
    assert skills.drift(study) == []
    (own / "SKILL.md").write_text("run `asp skill show mine`\n")
    assert skills.drift(study) == ["skill mine points to the package, which has no such "
                                   "skill (`asp skill sync` removes the pointer)"]


def test_cli_skill(tmp_path, monkeypatch, capsys):
    assert cli.main(["skill", "list"]) == 0
    assert "new-module" in capsys.readouterr().out
    assert cli.main(["skill", "show", "new-module", "idioms.md"]) == 0
    assert capsys.readouterr().out == skills.text("new-module", "idioms.md")
    assert cli.main(["skill", "show", "nope"]) == 2
    study = tmp_path / "s"
    study.mkdir()
    (study / "study.toml").write_text('[study]\nname = "s"\ntop = "t"\n')
    monkeypatch.chdir(study)
    assert cli.main(["skill", "check"]) == 1
    assert cli.main(["skill", "sync"]) == 0
    # sync wrote no permission rules: the missing file is reported (only reported)
    assert not (study / ".claude" / "settings.json").exists()
    capsys.readouterr()
    assert cli.main(["skill", "check"]) == 1
    out = capsys.readouterr().out
    assert ".claude/settings.json is missing" in out and "(the researcher's to add)" in out
    assert "Bash(asp deploy run:*)" in out and "skilldata" not in out  # no file to copy
    # the researcher adds the missing ask and deny rules by hand (written out, not copied
    # from the package): in step
    (study / ".claude" / "settings.json").write_text(json.dumps(
        {"permissions": {"ask": list(TEMPLATE_ASK), "deny": list(TEMPLATE_DENY)}}))
    assert cli.main(["skill", "check"]) == 0
    from agentsparse.flow import check

    assert check.run()["study_drift"] == []
    assert "study vs package (AGENTS.md, skills): in step" in check.render(check.run())


def _parsers() -> dict[str, argparse.ArgumentParser]:
    parser = cli.build_parser()
    sub = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    return dict(sub.choices)


def _subcommands(p: argparse.ArgumentParser) -> set[str] | None:
    for a in p._actions:
        if isinstance(a, argparse._SubParsersAction):
            return set(a.choices)
    return None


COMMAND = re.compile(r"\basp ([a-z][a-z-]*)(?: ([a-z][a-z-]*))?")


@pytest.mark.parametrize("path", sorted([*(PKG / "prompts").glob("*.md"),
                                         *skills.DATA.rglob("*.md")]), ids=lambda p: p.name)
def test_every_command_named_exists(path):
    """`asp <command> [<subcommand>]` in a prompt or a skill names a real command (the
    drift the outside review found: dead commands in prompts)."""
    parsers = _parsers()
    text = path.read_text()
    assert "trace.jsonl" not in text
    for cmd, subcmd in COMMAND.findall(text):
        assert cmd in parsers, f"{path.name}: `asp {cmd}` is not a command"
        subs = _subcommands(parsers[cmd])
        if subs and subcmd:
            assert subcmd in subs, f"{path.name}: `asp {cmd} {subcmd}` is not a command"


# --- pointers and retired skills ------------------------------------------------------


def _synced(tmp_path: Path) -> Path:
    study = tmp_path / "s"
    study.mkdir()
    skills.sync(study)
    assert skills.drift(study) == []
    return study


def test_an_older_pointer_is_drift_and_sync_rewrites_it(tmp_path):
    study = _synced(tmp_path)
    ptr = study / ".claude" / "skills" / "new-module" / "SKILL.md"
    ptr.write_text(ptr.read_text().replace("description: ", "description: an old text, "))
    assert any("new-module" in d and "older pointer" in d for d in skills.drift(study))
    assert ptr in skills.sync(study)
    assert skills.drift(study) == []


def test_sync_removes_a_pointer_to_a_retired_skill(tmp_path):
    study = _synced(tmp_path)
    gone = study / ".claude" / "skills" / "removed-skill"
    gone.mkdir()
    (gone / "SKILL.md").write_text("---\nname: removed-skill\ndescription: x\n---\n"
                                   "run `asp skill show removed-skill`\n")
    assert any("removed-skill" in d for d in skills.drift(study))
    skills.sync(study)
    assert not gone.exists()
    assert skills.drift(study) == []


def _leaf_commands() -> list[str]:
    out = []
    for name, p in sorted(_parsers().items()):
        subs = _subcommands(p)
        out += [f"asp {name} {s}" for s in sorted(subs)] if subs else [f"asp {name}"]
    return out


# --- the documentation names real commands, and docs/commands.md names them all ---------

_TEMPLATE = PKG.parent / "agentsparse-hw-template"
DOC_FILES = sorted([*(PKG / "docs").rglob("*.md"), PKG / "README.md",
                    *(PKG / "agentsparse" / "harness").glob("*/README.md"),
                    *(PKG / "agentsparse" / "harness").glob("*/walkthrough.md"),
                    *([_TEMPLATE / "README.md", _TEMPLATE / "INSTANTIATE.md",
                       *(_TEMPLATE / "docs").glob("*.md")]
                      if (_TEMPLATE / "template.toml").is_file() else [])])


@pytest.mark.parametrize("path", DOC_FILES, ids=lambda p: str(p.relative_to(PKG.parent)))
def test_every_command_the_docs_name_exists(path):
    """`asp <command> [<subcommand>]` in the documentation names a real command (the
    outside review found `asp harness card` in docs/tools.md)."""
    parsers = _parsers()
    for cmd, subcmd in COMMAND.findall(path.read_text()):
        assert cmd in parsers, f"{path.name}: `asp {cmd}` is not a command"
        subs = _subcommands(parsers[cmd])
        if subs and subcmd:
            assert subcmd in subs, f"{path.name}: `asp {cmd} {subcmd}` is not a command"


def test_commands_md_names_every_command():
    """Every command and subcommand the CLI registers appears in docs/commands.md, the
    page AGENTS.md sends an agent to (24 were missing)."""
    spans = [s.replace("\\|", "|").split()
             for s in re.findall(r"`(asp [^`]*)`", (PKG / "docs" / "commands.md").read_text())]
    missing = []
    for cmd in _leaf_commands():
        _, name, *sub = cmd.split()
        named = any(len(s) > 1 and s[1] == name and (
            not sub or (len(s) > 2 and sub[0] in s[2].split("|"))) for s in spans)
        if not named:
            missing.append(cmd)
    assert missing == []


# --- permission rules: the reference is reported against, never written ------------------


def _rule(rule: str) -> tuple[str, bool]:
    """``Bash(asp x y:*)`` -> ("asp x y", True); ``Bash(asp x)`` -> ("asp x", False)."""
    body = rule.removeprefix("Bash(").removesuffix(")")
    return (body[:-2], True) if body.endswith(":*") else (body, False)


def _covered(cmd: str, rules: list[str]) -> bool:
    for r in rules:
        prefix, wild = _rule(r)
        if cmd == prefix or (wild and cmd.startswith(prefix + " ")):
            return True
    return False


# Commands that run on the card, link a bitstream, use the GPU evaluation, or change which
# records count: the human gates of AGENTS.md and docs/commands.md. Written out here, not
# read from the settings file under test.
MUST_ASK = ("asp deploy build", "asp deploy run", "asp xclbin run", "asp xclbin record",
            "asp seq record", "asp replay eval", "asp results import",
            "asp results retract", "asp results supersede", "asp slots run")


# The template's ask and deny rules (agentsparse-hw-template/.claude/settings.json), written
# out: the reference must be exactly these, whether or not the template is checked out.
TEMPLATE_ASK = ("Bash(asp deploy build:*)", "Bash(asp deploy run:*)", "Bash(asp replay eval:*)",
                "Bash(asp results retract:*)", "Bash(asp deploy cost:*)",
                "Bash(asp results import:*)", "Bash(asp results supersede:*)",
                "Bash(asp xclbin run:*)", "Bash(asp xclbin record:*)",
                "Bash(asp seq record:*)", "Bash(asp slots run:*)", "Bash(asp new:*)")
TEMPLATE_DENY = ("Edit(results/records.jsonl)", "Write(results/records.jsonl)",
                 "Edit(hw/rtl/gen/**)", "Write(hw/rtl/gen/**)", "Edit(hw/hls/gen/**)",
                 "Write(hw/hls/gen/**)")


def test_the_reference_is_the_templates_ask_and_deny_rules_and_nothing_else():
    """The reference holds what asp skill check compares and nothing it could suggest to
    loosen: no allow rules (an allow list of its own would have let `asp fit`, an hour of
    Vivado, run unasked while `asp deploy cost` asks)."""
    ref = skills.settings()["permissions"]
    assert set(ref) == {"ask", "deny"}
    assert sorted(ref["ask"]) == sorted(TEMPLATE_ASK)
    assert sorted(ref["deny"]) == sorted(TEMPLATE_DENY)
    tpl = _TEMPLATE / ".claude" / "settings.json"
    if not (_TEMPLATE / "template.toml").is_file():
        pytest.skip("no sibling template checkout (the lists above are pinned anyway)")
    perms = json.loads(tpl.read_text())["permissions"]
    assert sorted(perms["ask"]) == sorted(ref["ask"])
    assert sorted(perms["deny"]) == sorted(ref["deny"])


def test_the_gates_ask():
    rules = skills.settings()["permissions"]
    for cmd in MUST_ASK:
        assert cmd in _leaf_commands(), cmd
        assert _covered(cmd, rules["ask"]), f"{cmd} must ask"
    assert set(skills.CARD_COMMANDS) <= set(MUST_ASK)


def test_the_shipped_rules_are_narrow_on_their_own():
    """Every ask rule names a real asp command, and the files no tool may hand-edit are
    denied."""
    rules = skills.settings()["permissions"]
    parsers = _parsers()
    for r in rules["ask"]:
        assert r.startswith("Bash(asp "), r
        prefix, _ = _rule(r)
        words = prefix.split()
        assert len(words) >= 2 and words[1] in parsers, r
        subs = _subcommands(parsers[words[1]])
        if subs and len(words) > 2 and not words[2].startswith("-"):
            assert words[2] in subs, r
    for f in ("results/records.jsonl", "hw/rtl/gen/**", "hw/hls/gen/**"):
        assert f"Edit({f})" in rules["deny"] and f"Write({f})" in rules["deny"], f


def _with_rules(tmp_path: Path, perms: dict) -> Path:
    tmp_path.mkdir(parents=True)
    study = _synced(tmp_path)
    (study / ".claude" / "settings.json").write_text(json.dumps({"permissions": perms}))
    return study


def test_check_reports_card_commands_unasked_and_missing_gates_and_nothing_else(tmp_path):
    ref = skills.settings()["permissions"]
    # in step: the reference itself, and stricter (an ask rule moved to deny, fewer allows)
    assert skills.permission_drift(_with_rules(tmp_path / "a", ref)) == []
    stricter = {"allow": [], "ask": [r for r in ref["ask"] if "retract" not in r],
                "deny": [*ref["deny"], "Bash(asp results retract:*)"]}
    assert skills.permission_drift(_with_rules(tmp_path / "b", stricter)) == []
    # one broader ask rule of the study holds every reference rule it covers
    broad = {"ask": ["Bash(asp:*)"], "deny": ref["deny"]}
    assert skills.permission_drift(_with_rules(tmp_path / "c", broad)) == []
    # a card command allowed by a wildcard, a gate dropped, a deny rule weakened to ask
    loose = {"allow": ["Bash(asp deploy:*)", "Bash(asp next:*)"],
             "ask": [r for r in ref["ask"] if "deploy" not in r and "import" not in r]
             + ["Edit(results/records.jsonl)"],
             "deny": [r for r in ref["deny"] if r != "Edit(results/records.jsonl)"]}
    found = skills.permission_drift(_with_rules(tmp_path / "d", loose))
    card = [f for f in found if "card command `" in f]
    assert [f.split("`")[1] for f in card] == ["asp deploy build", "asp deploy run"]
    assert all("Bash(asp deploy:*)" in f for f in card)
    ask = next(f for f in found if "lacks the reference's ask rule(s)" in f)
    assert "Bash(asp results import:*)" in ask and "Bash(asp deploy build:*)" in ask
    deny = next(f for f in found if "lacks the reference's deny rule(s)" in f)
    assert deny.endswith("Edit(results/records.jsonl)")  # in ask is not in deny
    assert len(found) == 4
    # never a loosening: dozens of the reference's allow rules are missing, none is named
    assert not any("allow" in f.split(":", 1)[1].replace("allowed by", "") for f in found)
    # an option before the command is the same command: a broad allow reaches it
    sly = {"allow": ["Bash(asp:*)"], "ask": ref["ask"], "deny": ref["deny"]}
    found = skills.permission_drift(_with_rules(tmp_path / "e", sly))
    card = [f for f in found if "card command `" in f]
    assert [f.split("`")[1] for f in card] == list(skills.CARD_COMMANDS)
    assert all("asp -C DIR" in f for f in card)
    assert found[0].endswith("wrap any command: Bash(asp:*) (a card command run through it "
                             "is not asked)")
    # a wrapper lets anything through it, a card command included
    wraps = ["Bash(python:*)", "Bash(flock:*)", "Bash(asp slots:*)", "Bash(/x/bin/python3.12:*)",
             "Bash", "Bash(env *)"]
    narrow = ["Bash(python -m pytest:*)", "Bash(asp slots)", "Bash(asp slots --json)",
              "Bash(flock)", "Bash(asp next:*)", "Edit(*)"]
    found = skills.permission_drift(_with_rules(tmp_path / "f", {
        "allow": wraps + narrow, "ask": ref["ask"], "deny": ref["deny"]}))
    named = [f.split("wrap any command: ", 1)[1].split(" (")[0] for f in found
             if "wrap any command" in f]
    assert named == wraps


@pytest.mark.parametrize("text", ["{not json", json.dumps({"permissions": {"allow": None}}),
                                  json.dumps({"permissions": {"allow": ["Bash(asp next)", 3]}}),
                                  json.dumps({"permissions": {"ask": "Bash(asp new:*)"}}),
                                  json.dumps(["permissions"])])
def test_a_malformed_permissions_table_is_reported_not_a_crash(tmp_path, text):
    study = _synced(tmp_path)
    path = study / ".claude" / "settings.json"
    path.write_text(text)
    (found,) = skills.permission_drift(study)
    assert "cannot be read (fix it by hand)" in found
    skills.sync(study)
    assert path.read_text() == text


def test_sync_never_writes_the_permission_rules(tmp_path, monkeypatch):
    """No tool writes a study's .claude/settings.json. sync
    leaves the file's bytes and mtime as they were, however far it is from the reference,
    and never creates it."""
    import os

    monkeypatch.chdir(tmp_path)  # cli.main(["-C", ...]) changes the working directory
    study = _synced(tmp_path)
    (study / "study.toml").write_text('[study]\nname = "s"\ntop = "t"\n')
    assert not (study / ".claude" / "settings.json").exists()  # sync made none
    (study / "AGENTS.md").write_text("an edited procedure\n")  # sync has work to do
    assert skills.sync(study) and not (study / ".claude" / "settings.json").exists()
    assert cli.main(["-C", str(study), "skill", "sync"]) == 0
    assert not (study / ".claude" / "settings.json").exists()
    path = study / ".claude" / "settings.json"
    text = json.dumps({"permissions": {"allow": ["Bash(asp deploy run:*)"]}, "model": "x"})
    path.write_text(text)
    os.utime(path, ns=(1_000_000_000, 1_000_000_000))
    before = (path.read_bytes(), path.stat().st_mtime_ns)
    assert skills.permission_drift(study)  # far from the reference: reported
    (study / "AGENTS.md").write_text("edited again\n")
    assert path not in skills.sync(study)
    assert cli.main(["-C", str(study), "skill", "sync"]) == 0
    assert (path.read_bytes(), path.stat().st_mtime_ns) == before
