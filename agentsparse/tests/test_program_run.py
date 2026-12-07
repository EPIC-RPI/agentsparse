"""Records of sequencer program runs (bridge/program_run.py, contract results.md "Program
runs"; package SQ3, item 2): one record per run, at the backend's tier, with the program's
digest, calls, per-call gap statistics from the trace, total cycles, hashes equal or not,
the halt code and, on the card, the shared card identity; the dossier lists them in a table
of their own and in no other."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from agentsparse import results, runtime
from agentsparse.bridge import program_run
from agentsparse.bridge.errors import BridgeError
from agentsparse.harness.operator.model import seq as S
from agentsparse.results import records as rec_mod

BASE = ["op_passthrough", "op_dense_small"]


def _trace(n: int, call: int = 1000, gap: int = 26, err_last: int = 0) -> list[dict]:
    out, t = [], 200
    for k in range(n):
        out.append({"call": k, "unit": 1, "err": err_last if k == n - 1 else 0,
                    "t_start": t, "t_done": t + call + (k % 2), "hash": 1000 + k})
        t += call + (k % 2) + gap + (k % 3)
    return out


def _doc(n: int = 5, **kw) -> dict:
    listing = "\n".join(f"{k:4d} CALL  op_dense_small   frames 1 x 64 B" for k in range(n))
    doc = {"backend": "fastsim", "units": BASE, "clk_mhz": 300.0, "memory": "hbm2",
           "program": {"listing": listing + f"\n{n:4d} HALT"}, "calls": n,
           "seq": {"status": {"busy": 0, "done": 1, "error": 0, "code": 0, "pc": n},
                   "calls": n, "cycles": 9000, "wall_s": 0.001, "trace": _trace(n),
                   "trace_first": 0, "hashes_equal_golden_walk": True, "bit_exact": True},
           "hashes_equal_host": True, "host": {"wall_s": 0.01, "per_call_us": 2000.0}}
    doc.update(kw)
    return doc


def _m(rec, k):
    return rec["metrics"][k]["value"]


def test_a_program_run_record():
    rec = program_run.build(None, _doc(), workload="w")
    assert rec["tier"] == "sim_rtl" and rec["link"] == "function" and rec["ok"]
    assert rec["unit"] == "op_dense_small" and rec["params"] == {"memory": "hbm2",
                                                                 "clk_mhz": 300.0}
    calls, gaps = program_run.gaps(_trace(5))
    assert _m(rec, "gap_cycles_median") == sorted(gaps)[(len(gaps) - 1) // 2]
    assert _m(rec, "gap_cycles_min") == min(gaps) and _m(rec, "gap_cycles_max") == max(gaps)
    assert _m(rec, "call_cycles_max") == max(calls)
    assert _m(rec, "program_cycles") == 9000 and _m(rec, "program_us") == 30.0
    assert _m(rec, "hashes_equal") and _m(rec, "hashes_equal_host") and _m(rec, "bit_exact")
    assert _m(rec, "outputs_equal") == 5 and _m(rec, "halt_code") == 0
    t = rec["tools"]
    assert t["program_run"] == "1" and t["halt"] == "HALT" and t["program_tokens"] == "1"
    listing = _doc()["program"]["listing"]
    assert t["program_sha256"] == S.digest(listing, S.loop_line())
    assert program_run.is_program_run(rec)


@pytest.mark.parametrize("change", ["hash", "host", "output", "halt"])
def test_a_failed_check_fails_the_record(change):
    doc = _doc()
    if change == "hash":
        doc["seq"]["hashes_equal_golden_walk"] = False
    elif change == "host":
        doc["hashes_equal_host"] = False
    elif change == "output":
        doc["seq"].update(bit_exact=False, n_exact=4)
    else:
        doc["seq"]["status"] = {"busy": 0, "done": 0, "error": 1, "code": S.ERR_WATCHDOG,
                                "pc": 3}
    rec = program_run.build(None, doc)
    assert not rec["ok"]
    if change == "halt":
        assert rec["tools"]["halt"] == "watchdog" and _m(rec, "halt_code") == S.ERR_WATCHDOG
    if change == "output":
        assert _m(rec, "outputs_equal") == 4


def test_the_listing_beside_the_document(tmp_path):
    doc = _doc()
    listing = doc.pop("program")["listing"]
    (tmp_path / "program.txt").write_text(listing + "\n")
    (tmp_path / "run.json").write_text(json.dumps(doc))
    rec = program_run.build(None, doc, path=tmp_path / "run.json")
    assert rec["tools"]["program_sha256"] == S.digest(listing, S.loop_line())
    assert rec["workload"] == "run"
    with pytest.raises(BridgeError, match="names no program"):
        program_run.build(None, doc, path=tmp_path / "elsewhere" / "run.json")
    doc["program"] = {"listing": listing + "\n   9 LOOP"}
    with pytest.raises(BridgeError, match="loop line"):
        program_run.build(None, doc)


def test_a_card_run_names_what_ran(tmp_path):
    xclbin = tmp_path / "op_krnl.xclbin"
    xclbin.write_bytes(b"not really")
    # the .xclbin.info v++ writes beside it (a capture of opspa4's): no xclbinutil launched
    info = Path(__file__).parent / "data" / "xclbin" / "opspa4.info.txt"
    (tmp_path / "op_krnl.xclbin.info").write_text(info.read_text())
    (tmp_path / "build.json").write_text(json.dumps({"units": BASE, "build_id": "b1",
                                                     "achieved_mhz": 300}))
    doc = _doc(backend=None, xclbin=str(xclbin))
    doc.pop("units")
    doc.pop("memory")
    rec = program_run.build(None, doc)
    t = rec["tools"]
    # the bitstream's path as a record writes it (results.md, "Host paths")
    assert rec["tier"] == "fpga" and t["backend"] == "card"
    assert t["bitstream"] == rec_mod.neutral_text(str(xclbin))
    assert t["xclbin_sha256"] and t["identity_read"] == "record"
    assert t["xclbin_info"] == "info file" and t["xclbin_uuid"]
    assert rec["unit"] == "op_dense_small"  # unit 1 of the build's units
    assert rec["params"]["clk_mhz"] == 300.0
    ident = {"backend": "card", "bitstream": "x", "xclbin_sha256": "ab", "clk_mhz": "250",
             "identity_verified": "true"}
    rec = program_run.build(None, _doc(backend="card", xclbin="x", identity=ident))
    assert rec["tools"]["identity_read"] == "run" and rec["params"]["clk_mhz"] == 250.0


def test_a_compiled_program_makes_a_document():
    rng = np.random.default_rng(1)
    s = runtime.open("golden", "op_dense_small", params={"N_IN": 64})
    w = s.load("w", rng.integers(-128, 128, (32, 64), dtype=np.int8))
    xs = [s.to(rng.integers(-128, 128, (1, 64), dtype=np.int8), layout="row")
          for _ in range(3)]
    with s.program() as prog:
        for x in xs:
            s.call(x, w)
    prog.compile(units=BASE)
    walk = prog.walk()
    words = []
    for k in range(len(walk.calls)):
        words += S.trace_entry(k, 1, 0, 100 + 500 * k, 400 + 500 * k, walk.hashes[k])
    run = {"status": S.DONE | (4 << S.PC_SHIFT), "calls": 3, "cycles": 1500, "wall_s": 1e-3,
           "trace": S.parse_trace(words), "trace_first": 0, "hashes_equal": True}
    doc = program_run.document(prog, run, backend="fastsim", clk_mhz=300.0, bit_exact=True,
                               memory="hbm2")
    rec = program_run.build(None, doc)
    assert rec["ok"] and rec["tools"]["program_sha256"] == prog.digest()
    assert _m(rec, "gap_cycles_median") == 200 and _m(rec, "calls_planned") == 3
    s.close()


def test_the_dossier_shows_program_runs_in_their_own_table(tmp_path):
    from agentsparse.dossier import report

    root = tmp_path / "s"
    root.mkdir()
    (root / "study.toml").write_text('[study]\nname = "s"\ntop = "op_x"\n'
                                     '[harness]\nname = "operator"\nunit = "op_x"\n')
    rec = program_run.build(root, _doc(), workload="w")
    results.append(root, rec)
    other = results.record(root, link="function", tier="sim_rtl", unit="op_x",
                           metrics={"vectors": 3, "mismatches": (0, "count")},
                           tools={"verilator": "5"}, params={"memory": "hbm2"})
    results.append(root, other)
    from agentsparse.dossier.doc import markdown

    b = report.Builder(root, lint=False)
    assert [r["id"] for r in b.programs] == [rec["id"]]
    assert rec["id"] not in {r["id"] for r in b.ok} and other["id"] in {r["id"] for r in b.ok}
    text = markdown(b.build())
    assert "## Sequencer program runs" in text and rec["id"][-6:] in text
