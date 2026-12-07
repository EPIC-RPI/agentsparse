"""asp deploy run records carry the bitstream's identity, as engine-run records do."""

from __future__ import annotations

import argparse
import hashlib
import json

from agentsparse.harness.operator import cli as op_cli


def test_deploy_run_records_name_the_bitstream_build(tmp_path, monkeypatch):
    bdir = tmp_path / "opspa9"
    bdir.mkdir()
    xclbin = bdir / "op_krnl.xclbin"
    xclbin.write_bytes(b"not a real xclbin")
    (bdir / "build.json").write_text(json.dumps({"name": "op_krnl", "clk_mhz": 300,
                                                 "build_id": "op_krnl-1"}))
    (bdir / "link_finished.txt").write_text("2026-11-24T04:00:00-05:00\n")
    seen = {}

    class Rec:
        def __init__(self, record_dir, tier, tools, labels, artifacts):
            seen["tools"] = tools

        def __call__(self, runs):
            pass

        def report(self):
            pass

    from agentsparse.hwtools import xclbin as xb
    from agentsparse.hwtools import xrt

    # the fake bitstream has no .xclbin.info beside it: no xclbinutil read either (a
    # vendor tool, which the merge tier never starts)
    monkeypatch.setattr(xb, "xclbinutil_path", lambda: None)
    monkeypatch.setattr(op_cli, "_PointRecorder", Rec)
    monkeypatch.setattr(op_cli, "run_points", lambda *a, **k: [])
    monkeypatch.setattr(xrt, "check", lambda: {"version": "2.16"})
    args = argparse.Namespace(xclbin=str(xclbin), points=None, clk_mhz=300.0, card=0,
                              json=False)
    assert op_cli.deploy_run(args, None, bdir, (None, None), tmp_path) == 0
    t = seen["tools"]
    assert t["bitstream_build"] == "opspa9" and t["bitstream"] == str(xclbin)
    assert t["xclbin_sha256"] == hashlib.sha256(xclbin.read_bytes()).hexdigest()
    assert t["backend"] == "card" and t["clk_mhz"] == "300.0" and t["xrt"] == "2.16"
    assert t["identity_verified"] in ("true", "false")  # the verdict is there either way
