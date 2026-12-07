"""verible-verilog-format version gate: an absent or too-old formatter is a note, never a
traceback and never an S11 verdict (tools.verible_status, VERIBLE_MIN)."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from agentsparse import lint
from agentsparse.hwtools.site import tool_path
from agentsparse.lint import tools

needs_verilator = pytest.mark.skipif(tool_path("verilator") is None,
                                     reason="verilator not found (lint reads its tree)")

FIX = Path(__file__).parent / "fixtures" / "lint"


def _fake(tmp_path: Path, version_text: str) -> str:
    exe = tmp_path / "verible-verilog-format"
    body = version_text.replace("\n", "\\n")
    exe.write_text(f'#!/bin/sh\nif [ "$1" = --version ]; then printf "{body}"; exit 0; fi\n'
                   'cat "$1"\n')
    exe.chmod(0o755)
    return str(exe)


@pytest.mark.parametrize("text, ok", [
    ("v0.0-3667-g88d12889\n", True),
    ("v0.0-3900-gabcdef0\n", True),
    ("<unknown-git-version>\nCommit\t2024-06-10\nBuilt\t2024-06-10T15:34:16Z\n", True),
    ("v0.0-3100-g0123456\n", False),
    ("<unknown-git-version>\nCommit\t2023-01-05\n", False),
    ("something else\n", True),  # unreadable: used as it is
])
def test_verible_version_gate(tmp_path, monkeypatch, text, ok):
    exe = _fake(tmp_path, text)
    monkeypatch.setattr(tools, "find", lambda name, binary: exe)
    status = tools.verible_status()
    assert status["ok"] is ok and status["path"] == exe
    if not ok:
        assert "older than the minimum v0.0-3667" in status["message"]


def test_too_old_verible_is_a_note_in_lint(tmp_path, monkeypatch):
    exe = _fake(tmp_path, "v0.0-3100-g0123456\n")
    monkeypatch.setattr(tools, "find", lambda name, binary: exe if "verible" in name else None)
    report = lint.lint_files([FIX / "bad_S5"], run_tools=True)
    assert not any(v.rule == "S11" for v in report.violations)
    assert any("older than the minimum" in n and "format check is skipped" in n
               for n in report.notes)
    assert report.tools["verible_format"] == "absent"


def test_missing_verible_is_a_note(monkeypatch):
    monkeypatch.setattr(tools, "find", lambda *a: None)
    status = tools.verible_status()
    assert not status["ok"] and "not found" in status["message"]


# -- a file verible reads but cannot format ---------------------------------------------------

def _fake_failing(tmp_path: Path) -> str:
    """A formatter that, like verible on unformattable.sv, prints its complaint on stderr,
    echoes the input unchanged and exits 0."""
    exe = tmp_path / "verible-verilog-format"
    exe.write_text('#!/bin/sh\nif [ "$1" = --version ]; then echo v0.0-3667-g88d12889; '
                   'exit 0; fi\n'
                   'echo "$1: Formatted output is lexically different from the input.    '
                   'Please file a bug.  Details:" >&2\n'
                   'cat "$1"\n')
    exe.chmod(0o755)
    return str(exe)


def test_a_file_the_formatter_cannot_format_is_a_note(tmp_path, monkeypatch):
    """Before 2026-11-24 the check compared verible's output with the input, found them
    equal, and passed a file nobody formatted, silently. v1.3 S11: a note naming the file
    and verible's message (the author cannot clear a formatter's bug), not a finding."""
    exe = _fake_failing(tmp_path)
    monkeypatch.setattr(tools, "find", lambda name, binary: exe if "verible" in name else None)
    src = tmp_path / "plain.sv"
    src.write_text("module plain;\nendmodule\n")
    found, notes, _ = tools.verible_format([src])
    assert found == [], found
    (note,) = [n for n in notes if "could not format" in n]
    assert str(src) in note and "lexically different" in note and "format not checked" in note
    report = lint.lint_files([src], run_tools=True)
    assert not any(v.rule == "S11" and "format" in v.message for v in report.violations)
    assert any("could not format" in n for n in report.notes)


@pytest.mark.skipif(not tools.verible_status()["ok"], reason="verible-verilog-format absent or "
                    "older than the minimum")
def test_the_real_formatter_on_a_file_it_cannot_format():
    found, notes, _ = tools.verible_format([FIX / "verible" / "unformattable.sv"])
    assert found == [] and any("could not format" in n and "unformattable.sv" in n
                               for n in notes), (found, notes)


@needs_verilator
def test_the_note_names_the_escape_and_the_escape_works(tmp_path):
    """The note says how to have the rest of the file checked: `// verilog_format: off`
    ... `on` around the construct verible cannot format; with them, no note."""
    if not tools.verible_status()["ok"]:
        pytest.skip("verible-verilog-format absent or older than the minimum")
    src = FIX / "verible" / "unformattable.sv"
    _, notes, _ = tools.verible_format([src])
    assert any("`// verilog_format: off`" in n for n in notes), notes
    lines = src.read_text().splitlines(keepends=True)
    first = next(i for i, ln in enumerate(lines) if "localparam" in ln)
    last = next(i for i, ln in enumerate(lines) if ln.strip().startswith("end") and
                not ln.strip().startswith("endmodule"))
    fenced = tmp_path / "unformattable.sv"
    fenced.write_text("".join(lines[:first] + ["  // verilog_format: off\n"]
                              + lines[first:last + 1] + ["  // verilog_format: on\n"]
                              + lines[last + 1:]))
    found, notes, _ = tools.verible_format([fenced])
    assert not [n for n in notes if "could not format" in n], notes
    # the format check runs again: what it finds outside the fence is ordinary formatting,
    # and once the file is formatted it passes
    assert all("not in verible-verilog-format style" in m for _, _, m in found), found
    subprocess.run([tools.verible_status()["path"], "--inplace", str(fenced)], check=True)
    found, notes, _ = tools.verible_format([fenced])
    assert found == [] and not [n for n in notes if "could not format" in n], (found, notes)
