"""The shared version probe (``hwtools._probe``) and the plugin checks built on it."""

import json

from agentsparse.hwtools import _probe, vivado, xrt
from agentsparse.hwtools import site as site_mod

TOOL_KEYS = {"ok", "path", "version"}


def _use_site(tmp_path, monkeypatch, config: dict):
    (tmp_path / "site.json").write_text(json.dumps(config))
    monkeypatch.setenv("AGENTSPARSE_SITE", str(tmp_path / "site.json"))
    site_mod.load_site.cache_clear()


def test_probe_absent_tool(monkeypatch):
    monkeypatch.setattr(_probe, "tool_path", lambda name: None)
    assert _probe.probe("ghost") == {"ok": False, "path": None, "version": None}


def test_probe_via_site_config(tmp_path, monkeypatch):
    fake = tmp_path / "faketool"
    fake.write_text("#!/bin/sh\necho 'banner'\necho 'faketool v1.2.3 (64-bit)'\n")
    fake.chmod(0o755)
    _use_site(tmp_path, monkeypatch, {"tools": {"faketool": str(fake)}})
    try:
        out = _probe.probe("faketool", ["--version"])
        assert out == {"ok": True, "path": str(fake), "version": "faketool v1.2.3 (64-bit)"}
        out = _probe.probe("faketool", ["--version"], pattern=r"^banner")
        assert out["version"] == "banner"
    finally:
        site_mod.load_site.cache_clear()


def test_probe_runs_from_scratch_dir_and_leaves_cwd_clean(tmp_path, monkeypatch):
    noisy = tmp_path / "noisy"
    noisy.write_text("#!/bin/sh\necho 'noisy v0.1'\ntouch noisy.log\n")
    noisy.chmod(0o755)
    _use_site(tmp_path, monkeypatch, {"tools": {"noisy": str(noisy)}})
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    try:
        assert _probe.probe("noisy")["version"] == "noisy v0.1"
        assert list(work.iterdir()) == []
    finally:
        site_mod.load_site.cache_clear()


def test_probe_unexecutable_tool_is_reported_not_raised(tmp_path, monkeypatch):
    broken = tmp_path / "broken"
    broken.write_text("not a program")  # exists, not executable
    _use_site(tmp_path, monkeypatch, {"tools": {"broken": str(broken)}})
    try:
        out = _probe.probe("broken")
        assert out["ok"] is False and out["path"] == str(broken) and "error" in out
    finally:
        site_mod.load_site.cache_clear()


def test_plugin_checks_have_uniform_shape(tmp_path, monkeypatch):
    _use_site(tmp_path, monkeypatch, {"part": "xcpart"})
    try:
        for mod in (vivado, xrt):
            report = mod.check()
            assert set(report) >= TOOL_KEYS, mod.__name__
            assert isinstance(report["ok"], bool)
        assert vivado.check()["part"] == "xcpart"
    finally:
        site_mod.load_site.cache_clear()
