"""The harness cost steps that open a routed link checkpoint declare the memory that
checkpoint needs (``fit.checkpoint_mem_gb``), as ``asp fit link`` does, not the
``impl`` kind's 16 GB: a 674 MB link checkpoint peaked at 17.4 GB reading it, and one of
764 MB was killed by the out-of-memory killer under 16 GB. No vendor tool is run."""

from __future__ import annotations

import contextlib
from types import SimpleNamespace

from agentsparse.flow import fit
from agentsparse.harness.memory_path.fpga import cost as mp_cost
from agentsparse.harness.stream.fpga import cost as st_cost
from agentsparse.hwtools import launch, site, slots


def _big_dcp(tmp_path):
    dcp = tmp_path / "level0_wrapper_routed.dcp"
    with dcp.open("wb") as fh:
        fh.truncate(764_355_032)  # sparse: the size is what counts
    return dcp


def _fake_slot(seen):
    def fake(tool, **kw):
        seen.update(kw)
        return contextlib.nullcontext()
    return fake


def _no_vivado(*a, **k):
    return SimpleNamespace(output="", returncode=1, why=lambda: "stub")


def test_memory_path_cost_sizes_its_slot_from_the_checkpoint(tmp_path, monkeypatch):
    dcp = _big_dcp(tmp_path)
    seen: dict = {}
    monkeypatch.setattr(mp_cost, "tool_path", lambda name: "/bin/true")
    monkeypatch.setattr(mp_cost, "vendor_slot", _fake_slot(seen))
    monkeypatch.setattr(mp_cost.launch, "vivado", _no_vivado)
    mp_cost.run_vivado(dcp, tmp_path / "out", "mp_krnl_1")
    assert seen.get("mem_gb") == fit.checkpoint_mem_gb(dcp) == 29.0, seen


def test_stream_cost_sizes_its_slot_from_the_checkpoint(tmp_path, monkeypatch):
    dcp = _big_dcp(tmp_path)
    seen: dict = {}
    monkeypatch.setattr(site, "tool_path", lambda name: "/bin/true")
    monkeypatch.setattr(slots, "vendor_slot", _fake_slot(seen))
    monkeypatch.setattr(launch, "vivado", _no_vivado)
    st_cost.slot_report(tmp_path / "build", {"name": "st_krnl"}, dcp=dcp)
    assert seen.get("mem_gb") == fit.checkpoint_mem_gb(dcp) == 29.0, seen
