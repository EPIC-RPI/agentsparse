"""The one launch layer (``hwtools.launch``): every program the package starts goes through
it, and every launch has a time limit, its own process group, the site environment and
one result shape for a missing, timed-out or failed tool."""

from __future__ import annotations

import json
import os
import re
import sys
import time
import uuid
from pathlib import Path

import pytest

from agentsparse import exits
from agentsparse.hwtools import launch
from agentsparse.hwtools import site as site_mod

PKG = Path(__file__).resolve().parents[1] / "agentsparse"

# Starting a program outside hwtools: the subprocess module, os.system/exec/spawn, pty, an
# asyncio child, or hwtools.proc's run/popen called directly (launch is the layer above it).
LAUNCH = re.compile(r"^\s*(?:import subprocess\b|from subprocess import)|\bos\.(?:system|exec\w*|"
                    r"spawn\w*|popen)\(|\bpty\.spawn\(|create_subprocess_\w+\(|"
                    r"\b(?:hw_)?proc\.(?:run|popen)\(", re.M)

# What is left outside hwtools, with the reason. Each entry must still need it (the test
# fails when one no longer does, so the list only shrinks).
ALLOWED: dict[str, str] = {}  # 2026-11-23: the last direct launches moved to launch


def _offenders() -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for path in sorted(PKG.rglob("*.py")):
        rel = path.relative_to(PKG).as_posix()
        if rel.startswith("hwtools/"):
            continue
        hits = [m.group(0).strip() for m in LAUNCH.finditer(path.read_text())]
        if hits:
            out[rel] = hits
    return out


def test_nothing_outside_hwtools_starts_a_program():
    found = _offenders()
    extra = sorted(set(found) - set(ALLOWED))
    assert not extra, ("start tools through agentsparse.hwtools.launch (docs/tools.md), not "
                       f"directly: {[(f, found[f]) for f in extra]}")
    stale = sorted(set(ALLOWED) - set(found))
    assert not stale, f"no longer launch anything; remove them from ALLOWED: {stale}"


def test_inside_hwtools_only_launch_and_proc_touch_subprocess():
    users = sorted(p.name for p in (PKG / "hwtools").glob("*.py")
                   if re.search(r"^\s*import subprocess\b", p.read_text(), re.M))
    assert users == ["launch.py", "proc.py"]


# ── the result shape ────────────────────────────────────────────────────────────────────


def _site(tmp_path: Path, monkeypatch, config: dict) -> None:
    (tmp_path / "site.json").write_text(json.dumps(config))
    monkeypatch.setenv("AGENTSPARSE_SITE", str(tmp_path / "site.json"))
    site_mod.load_site.cache_clear()


@pytest.fixture(autouse=True)
def _fresh_site():
    site_mod.load_site.cache_clear()
    yield
    site_mod.load_site.cache_clear()


def test_missing_tool_is_a_gap_not_an_exception(tmp_path, monkeypatch):
    _site(tmp_path, monkeypatch, {"tools": {"ghost": str(tmp_path / "nope")}})
    r = launch.run("ghost", ["--version"], timeout=10)
    assert r.missing and not r.ok and not r.ran and r.returncode is None
    assert "ghost not found" in r.why()
    assert launch.gap_code(r) == exits.GAPS and launch.gap_code(r, strict=True) == exits.FAILED
    ran = launch.python(["-c", "pass"], timeout=60)
    assert ran.ok and launch.gap_code(ran) is None
    with pytest.raises(launch.ToolError, match="ghost not found"):
        r.check()


def test_site_environment_log_and_exit_code(tmp_path, monkeypatch):
    _site(tmp_path, monkeypatch, {"env": {"ASP_LAUNCH_PROBE": "from-site"}})
    log = tmp_path / "logs" / "one.log"
    r = launch.python(["-c", "import os, sys; print(os.environ['ASP_LAUNCH_PROBE']); "
                       "sys.exit(4)"], timeout=60, log=log)
    assert r.returncode == 4 and not r.ok and r.ran and r.stdout.strip() == "from-site"
    assert r.why() == "python exited 4"
    text = log.read_text()
    assert text.startswith("$ ") and "from-site" in text and "python exited 4" in text
    own = launch.python(["-c", "import os; print(os.environ.get('ASP_LAUNCH_PROBE'))"],
                        timeout=60, env={"PATH": os.environ.get("PATH", "")})
    assert own.stdout.strip() == "None"  # a caller's own environment replaces the site's


def test_bytes_and_input(tmp_path):
    r = launch.python(["-c", "import sys; sys.stdout.buffer.write(sys.stdin.buffer.read())"],
                      timeout=60, input="abc")
    assert r.stdout == "abc"
    b = launch.python(["-c", "import sys; sys.stdout.buffer.write(b'\\xff')"], timeout=60,
                      text=False)
    assert b.stdout == b"\xff"


def _alive(token: str) -> list[int]:
    out = []
    for d in Path("/proc").iterdir():
        if d.name.isdigit():
            try:
                if token in (d / "cmdline").read_bytes().decode(errors="replace"):
                    out.append(int(d.name))
            except OSError:
                continue
    return out


def test_time_limit_kills_the_whole_group():
    token = f"asp-launch-{uuid.uuid4().hex}"
    child = f'"{sys.executable}" -c "import time; time.sleep(300)" {token} & wait'
    started = time.monotonic()
    r = launch.shell(child, timeout=1)
    assert r.timed_out and r.returncode is None and "timed out after 1 s" in r.why()
    assert time.monotonic() - started < 30
    end = time.monotonic() + 5
    while _alive(token) and time.monotonic() < end:
        time.sleep(0.1)
    assert _alive(token) == []


def test_watch_streams_lines_and_beats(tmp_path):
    lines: list[str] = []
    beats: list[float] = []
    script = "import time\nprint('one', flush=True)\ntime.sleep(1.2)\nprint('two')\n"
    r = launch.watch("python", ["-c", script], exe=sys.executable, timeout=30,
                     on_line=lines.append, heartbeat=beats.append, heartbeat_s=0.3)
    assert r.ok and [ln.strip() for ln in lines] == ["one", "two"] and beats
    gone = launch.watch("ghost", [], exe=str(tmp_path / "nope"), timeout=5)
    assert gone.missing


def test_one_function_per_tool_names_the_tool(tmp_path, monkeypatch):
    _site(tmp_path, monkeypatch, {"tools": {}})
    monkeypatch.setenv("PATH", str(tmp_path))  # nothing on PATH
    for fn, name in ((lambda: launch.yosys(["-V"]), "yosys"),
                     (lambda: launch.yosys(["-V"], asic=True), "yosys_asic"),
                     (lambda: launch.verilator(["--version"]), "verilator"),
                     (lambda: launch.sta(["-version"]), "sta"),
                     (lambda: launch.openroad(["-version"]), "openroad"),
                     (lambda: launch.vpp(["--version"]), "v++"),
                     (lambda: launch.vitis_hls(["-version"]), "vitis_hls"),
                     (lambda: launch.sby(["--help"]), "sby"),
                     (lambda: launch.xsim("xvlog", ["--version"]), "xvlog"),
                     (lambda: launch.vivado("x.tcl", log=tmp_path / "v.log"), "vivado")):
        r = fn()
        assert r.missing and r.tool == name, name
    with pytest.raises(ValueError, match="xsim stage"):
        launch.xsim("xcompile", [])
