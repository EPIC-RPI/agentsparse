"""Subsystems the repository's own docs call frozen, experimental or archived
(docs/archived.md, docs/ROADMAP.md) say so where a user first meets them: the first line of
the command's ``--help`` (its description), the command list of ``asp --help`` and the
help of each option that turns one on. Nothing is removed; only the text is checked."""

from __future__ import annotations

import argparse

import pytest

from agentsparse.cli import build_parser


def _sub(parser: argparse.ArgumentParser, name: str) -> tuple[argparse.ArgumentParser, str]:
    """The subparser ``name`` of ``parser`` and its one-line help in the command list."""
    for act in parser._actions:
        if isinstance(act, argparse._SubParsersAction) and name in act.choices:
            helps = {a.dest: a.help or "" for a in act._choices_actions}
            return act.choices[name], helps.get(name, "")
    raise KeyError(name)


def _option_help(parser: argparse.ArgumentParser, flag: str) -> str:
    for act in parser._actions:
        if flag in act.option_strings:
            return act.help or ""
    raise KeyError(flag)


@pytest.mark.parametrize("path,word", [
    (["seq"], "EXPERIMENTAL, FROZEN"),
    (["seq", "dis"], "EXPERIMENTAL, FROZEN"),
    (["seq", "trace"], "EXPERIMENTAL, FROZEN"),
    (["seq", "record"], "EXPERIMENTAL, FROZEN"),
    (["doc"], "FROZEN"),
])
def test_a_frozen_command_says_so_first(path, word):
    p = build_parser()
    listed = ""
    for name in path:
        p, listed = _sub(p, name)
    assert (p.description or "").startswith(word), path
    if len(path) == 1:
        assert listed.startswith(word), path


@pytest.mark.parametrize("cmd,flags", [
    (["deploy", "build"], ("--engines", "--dispatch", "--engine-pcs", "--sequencer")),
    (["harness", "sim"], ("--engines", "--dispatch", "--engine-pcs")),
])
def test_an_option_that_turns_on_a_frozen_part_says_so_first(cmd, flags):
    p = build_parser()
    for name in cmd:
        p, _ = _sub(p, name)
    for flag in flags:
        assert _option_help(p, flag).lower().startswith("experimental, frozen"), (cmd, flag)


def test_the_archived_and_experimental_choices_are_named():
    p = build_parser()
    _, regress = _sub(p, "regress")
    assert "ARCHIVED seam" in regress
    harness, _ = _sub(p, "harness")
    init, _ = _sub(harness, "init")
    assert "EXPERIMENTAL" in _option_help(init, "--harness")
    project, _ = _sub(p, "project")
    assert "EXPERIMENTAL" in _option_help(project, "--spot")


def test_the_hls_flavour_is_marked_experimental():
    new, _ = _sub(build_parser(), "new")
    assert "hls (EXPERIMENTAL" in _option_help(new, "--flavor")
