"""The on-card call sequencer (``harness/operator/model/seq.py``, ``rtl/op_seq*.sv``,
``rtl/op_cfg_hash.sv``; ``asp deploy build --sequencer``): its golden model, the kernel
option (off, every generated file is byte for byte as before), lint, every module
testbench, the property files, the runtime's program recorder and compiler, the
``operator-program`` capture, and fastsim's program mode (sequencer-driven and
host-driven runs of one program: byte-identical outputs, equal configuration hashes,
both equal to the golden program)."""

from __future__ import annotations

import hashlib
import re
import subprocess

import numpy as np
import pytest
from test_operator_engines import HEADERS, TOPS, _digests  # the digests of `next`

from agentsparse import runtime
from agentsparse.bridge import opprogram
from agentsparse.harness import lib
from agentsparse.harness.lib import cocotb_run
from agentsparse.harness.operator import fastsim, kernel, seq_build
from agentsparse.harness.operator.fpga import build
from agentsparse.harness.operator.model import config, csr
from agentsparse.harness.operator.model import seq as S
from agentsparse.harness.operator.model.test_seq import *  # noqa: F403
from agentsparse.harness.operator.tb import seq as seq_tb
from agentsparse.hwtools.site import tool_path
from agentsparse.verify import prove

COCOTB, WHY_C = cocotb_run.available()
FAST, WHY_F = fastsim.available()
needs_cocotb = pytest.mark.skipif(not COCOTB, reason=f"simulator absent: {WHY_C}")
needs_fast = pytest.mark.skipif(not FAST, reason=f"verilator absent: {WHY_F}")
needs_verilator = pytest.mark.skipif(not tool_path("verilator"), reason="verilator absent")
TOOLS = prove.tools()
needs_sby = pytest.mark.skipif(not TOOLS["ok"],
                               reason=f"yosys with read_slang, sby, z3: {TOOLS['missing']}")
P = config.params()
BASE = list(kernel.BUILTIN_UNITS)


# ── the kernel option ────────────────────────────────────────────────────────────────────


def test_kernel_files_unchanged_without_the_sequencer(tmp_path):
    for key, kw in (("default", {}), ("soft_reset", {"soft_reset": True})):
        d = _digests(tmp_path / key, BASE, sequencer=False, **kw)
        assert d.pop("gen/op_krnl.sv") == TOPS[key], key
        assert d == HEADERS, key
        bj = (tmp_path / key / "build.json").read_text()
        assert "sequencer" not in bj and "op_seq" not in bj


def test_kernel_with_the_sequencer(tmp_path):
    prep = build.prepare(tmp_path, units=BASE, sequencer=True, soft_reset=True)
    top = (tmp_path / "gen" / "op_krnl.sv").read_text()
    assert prep["sequencer"] == seq_build.spec(2) and prep["sequencer"]["window"] == [0xE00, 0xF00]
    for inst in ("u_seq_gate", "u_seq_xbar", "u_seq (", "u_cfg_hash"):
        assert inst in top
    assert ".s_awvalid(s_axi_control_awvalid)" in top  # the host's port: the gate's alone
    assert top.count("s_axi_control_") == 17 * 2  # its port list and the gate's pins
    assert ".s_awvalid(sh_axi_awvalid)" in top  # the shell watches the shared bus
    names = [p.name for p in map(lambda s: __import__("pathlib").Path(s), prep["sources"])]
    assert {"axi_lite_xbar.sv", "op_seq.sv", "op_cfg_hash.sv", "asp_ram_sdp.sv"} <= set(names)
    # the axi interfaces (only the cells' *_intf wrappers use them) stay out: Vivado's IP
    # packager rejects their struct ports (IP_Flow 19-4824, the first --sequencer package)
    assert "axi_intf.sv" not in names
    # the headers and the link are those of the plain kernel
    plain = _digests(tmp_path / "plain", BASE, soft_reset=True)
    for rel in HEADERS:
        assert hashlib.sha256((tmp_path / rel).read_bytes()).hexdigest() == plain[rel], rel
    words = seq_build.cfg_words(P)
    assert len(words) == S.n_cfg_words(0, P) and words[0] == "32'(unit_sel)"


def test_deploy_build_option_parses():
    import argparse

    from agentsparse.harness.operator.build_options import add_build_options

    ap = argparse.ArgumentParser()
    add_build_options(ap)
    assert ap.parse_args(["--sequencer"]).sequencer and not ap.parse_args([]).sequencer


def test_sequencer_needs_soft_reset(tmp_path):
    """ABORT ends a running call by SOFT_RESET: in a kernel without op_soft_reset nothing
    ends it and the sequencer would poll for ever, so such a bitstream is refused."""
    import argparse

    from agentsparse.harness.operator.build_options import add_build_options, build_options

    ap = argparse.ArgumentParser()
    add_build_options(ap)
    ap.add_argument("--soft-reset", action="store_true")
    with pytest.raises(SystemExit, match="--soft-reset"):
        build_options(ap.parse_args(["--sequencer"]))
    build_options(ap.parse_args(["--sequencer", "--soft-reset"]))
    with pytest.raises(ValueError, match="soft_reset"):
        build.prepare(tmp_path / "no_sr", units=BASE, sequencer=True)
    assert build.prepare(tmp_path / "sr", units=BASE, sequencer=True, soft_reset=True)


@needs_verilator
@pytest.mark.parametrize("kw", [{}, {"soft_reset": True}, {"engines": {"op_dense_small": 2}},
                                {"engines": {"op_dense_small": 4}, "soft_reset": True}],
                         ids=["plain", "soft_reset", "engines2", "engines4_sr"])
def test_sequencer_kernels_lint_clean(tmp_path, kw):
    g = kernel.write_build(tmp_path, BASE, sequencer=True, **kw)
    incs = [g["include_dir"], *lib.include_dirs(g["sources"])]
    cmd = [tool_path("verilator"), "--lint-only", "-Wall", "--top-module", "op_krnl",
           *map(str, lib.verilator_config(g["sources"])), *(f"+incdir+{i}" for i in incs),
           *map(str, g["sources"])]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, (r.stdout + r.stderr)[-3000:]


@needs_verilator
def test_sequencer_modules_follow_the_house_style():
    from agentsparse import lint

    rep = lint.lint_files([kernel.RTL_DIR / f"{m}.sv" for m in seq_tb.RTL],
                          include_dirs=[kernel.RTL_DIR / "gen"])
    # The package's RTL is not bound to hardware-style v1.3 yet (a later
    # round binds the shell); its findings are pinned, so a new one fails: a
    # whole-array copy of a next state written at an address (S9 (e)). op_seq_fetch's
    # record buffer is read whole, so since v1.4 (A3) its copy is exempt.
    hard = {(v.file.rsplit("/", 1)[-1], v.line, v.rule) for v in rep.violations
            if not getattr(v, "advisory", False)}
    assert hard == {("op_seq_regs.sv", 207, "S9")}, \
        rep.violations


# ── module testbenches and properties ────────────────────────────────────────────────────

POINTS = [("op_seq", {"N_ENG": 0}), ("op_seq_bus", {}), ("op_seq_hostgate", {}),
          ("op_seq_regs", {}), ("op_seq_wait", {}), ("op_seq_walk", {"N_ENG": 0}),
          ("op_seq_tokens", {}), ("op_cfg_hash", {"N_WORDS": 19}), ("op_seq_xbar", {})]
WIDE = [("op_seq", {"N_ENG": 2}), ("op_seq", {"N_ENG": 4}), ("op_seq_walk", {"N_ENG": 4}),
        ("op_cfg_hash", {"N_WORDS": 55})]


@needs_cocotb
@pytest.mark.sim
@pytest.mark.parametrize(("module", "params"), POINTS, ids=[m for m, _ in POINTS])
def test_module_testbench(module, params, tmp_path):
    r = seq_tb.run_seq_tb(module, tmp_path, params)
    assert r["ok"], r.get("log_tail") or r


# the engine-array branch (N_ENG > 0) of op_seq and op_seq_walk, one point each, in the
# merge tier; the rest nightly
WIDE_MERGE = {("op_seq", 2), ("op_seq_walk", 4)}


@needs_cocotb
@pytest.mark.parametrize(("module", "params"), [
    pytest.param(m, p, marks=pytest.mark.sim if (m, list(p.values())[0]) in WIDE_MERGE
                 else pytest.mark.slow_sim) for m, p in WIDE],
    ids=[f"{m}-{list(p.values())[0]}" for m, p in WIDE])
def test_module_testbench_wide(module, params, tmp_path):
    r = seq_tb.run_seq_tb(module, tmp_path, params)
    assert r["ok"], r.get("log_tail") or r


def test_every_sequencer_module_has_a_bench_and_a_walkthrough_section():
    walk = (kernel.RTL_DIR.parent / "walkthrough.md").read_text()
    tested = {m for m, _ in POINTS}
    for m in seq_tb.RTL:
        assert f"## {m}\n" in walk, m
        head = (kernel.RTL_DIR / f"{m}.sv").read_text()
        assert m in tested or re.search(r"// Testbench:\s+tb/op_seq\b", head), m


@needs_sby
@pytest.mark.parametrize("module", ["op_seq_bus", "op_seq_hostgate", "op_seq_wait",
                                    "op_seq_regs", "op_seq_step", "op_seq_compare",
                                    "op_seq_issue"])
def test_sequencer_handshakes_are_proven(module, tmp_path):
    out = prove.run(harness="operator", module=module, echo=None, workdir=tmp_path,
                    timeout=300)
    assert out["ok"] and not out["unknown"], out
    assert {p["status"] for p in out["proofs"]} == {"proven"}


HOSTPATH_PROOF_S = 900  # the proof's sby timeout (its property file's `// prove:` line)


@needs_sby
@pytest.mark.load_scaled(cap_s=HOSTPATH_PROOF_S + 120)  # prove's own bound on the sby run
def test_host_writes_never_reach_the_shell_while_a_program_runs(tmp_path):
    """The composed proof (fv/op_seq_hostpath_props.sv): gate, crossbar and register
    block as the kernel joins them; abc pdr takes about 160 s on this host (package SQ4,
    item 6; its mutants in test_operator_hostpath_proof.py). CPU-bound: its tier bound
    grows with the host's load (2026-11-27: it ran past 300 s in loaded gates and passed
    alone; tests/conftest.py, load_scaled_extra)."""
    out = prove.run(harness="operator", module="op_seq_hostpath", echo=None,
                    workdir=tmp_path, timeout=HOSTPATH_PROOF_S)
    assert out["ok"] and not out["unknown"], out
    assert [p["status"] for p in out["proofs"]] == ["proven"]


# ── the runtime's programs ───────────────────────────────────────────────────────────────


def _ds_program(n_tokens: int = 1, n_in: int = 64):
    rng = np.random.default_rng(3)
    s = runtime.open("golden", "op_dense_small", params={"N_IN": n_in})
    w = s.load("w", rng.integers(-128, 128, (32, n_in), dtype=np.int8))
    b = s.to(rng.integers(-1000, 1000, 32).astype(np.int32), layout="row")
    xs = [rng.integers(-128, 128, (f, n_in), dtype=np.int8) for f in (3, 2, 1)]
    if n_tokens > 1:  # per token, the next rows of one stream, the next slots of one output
        xs = [rng.integers(-128, 128, (2 * n_tokens, n_in), dtype=np.int8)]
    with s.program() as prog:
        outs = [s.call(xs[0][:2] if n_tokens > 1 else xs[0], w, b)]
        if n_tokens == 1:
            outs += [s.call(xs[1], w), s.call(xs[2], w, b)]
    return s, prog, xs, (w, b), outs


def test_recorded_program_equals_the_calls():
    s, prog, xs, (w, b), outs = _ds_program()
    comp = prog.compile(units=BASE)
    assert [r.op for r in comp.records] == [S.OP_CALL] * 3 + [S.OP_HALT]
    assert "CALL  op_dense_small" in prog.listing()
    g = prog.golden()
    direct = [s.call(xs[0], w, b), s.call(xs[1], w), s.call(xs[2], w, b)]
    assert g["regions"] == [y.astype("<i4").tobytes() for y in direct]
    assert all(isinstance(o, runtime.CardTensor) for o in outs)  # recorded: not run
    assert len(g["hashes"]) == 3 and g["hash_acc"] == S.hash_chain(g["hashes"])
    walk = prog.walk()
    assert [w_[0] for w_ in walk.writes].count(csr.CTRL) == 3
    with pytest.raises(runtime.RuntimeCallError):
        prog.compile(units=["op_passthrough"])  # op_dense_small is not in that kernel
    s.close()


def test_program_capture_round_trip(tmp_path):
    s, prog, *_ = _ds_program()
    prog.compile(units=BASE)
    opprogram.write(tmp_path / "p", prog, sources=[{"note": "random"}] * 3)
    cap = opprogram.read(tmp_path / "p")
    assert cap.units == BASE and cap.writes() == prog.writes()
    assert cap.expected() == prog.golden()["regions"]
    assert dict(cap.image()) == dict(prog.image())
    assert cap.manifest["hashes"] == prog.golden()["hashes"]
    s.close()


def test_card_program_run_protocol():
    """run_card's register protocol on a stand-in card: the program's writes in order,
    STATUS polled until halted, the trace read, the shadow cleared."""
    s, prog, *_ = _ds_program()
    prog.compile(units=BASE)

    class Card:
        xclbin = None

        def __init__(self):
            self.writes, self.regs, self.calls_seen = [], {1: 2}, 0
            self.rf = S.RegisterFile()

        def write(self, off, v):
            self.writes.append((off, v))
            self.rf.write(off, v)

        def read(self, off):
            if off == S.STATUS:
                return S.DONE | (3 << S.PC_SHIFT)
            if off == S.TRACE_COUNT:
                return 1
            if off == S.MAGIC:
                return S.MAGIC_VALUE
            if off == csr.STATUS:
                return 5 << csr.CALLS_SHIFT
            return self.rf.read(off, trace=[7, 1, 2, 3])

    card = Card()

    class Backend:
        name = "card"

    be = Backend()
    be.card = card
    fake = type("Sess", (), {"backend": be})()
    import json
    import tempfile
    from pathlib import Path

    d = Path(tempfile.mkdtemp())
    (d / "build.json").write_text(json.dumps({"sequencer": {"rec_aw": 9}}))
    card.xclbin = d / "op_krnl.xclbin"
    with pytest.raises(runtime.RuntimeCallError, match="soft reset"):
        prog.run_card(fake)  # ABORT needs op_soft_reset
    (d / "build.json").write_text(json.dumps({"sequencer": {"rec_aw": 9, "trace_aw": 9},
                                              "soft_reset": True}))
    pushed = []
    for b in prog.buffers():  # nothing is pushed from host mirrors
        b.sync_to_device = lambda n, b=b: pushed.append(b.address)
    out = prog.run_card(fake)
    assert card.writes[:len(prog.writes())] == prog.writes()
    assert out["status"]["done"] and out["trace"][0]["call"] == 7
    assert card.regs == {} and card.calls_seen == 5 and pushed == []
    assert out["loaded"] and set(out["chain"]) >= {"equal", "expected", "starts_hashed"}
    # the program stays loaded: START again with new token values, no record written
    card.writes.clear()
    again = prog.run_card(fake, load=False, v_init=[64, 0, 0, 0])
    c = prog.compiled
    sw = S.start_writes(c.n_tokens, 0, [64, 0, 0, 0], c.v_stride)
    assert card.writes[:len(sw)] == sw  # then the trace's address only
    assert all(off != S.PROG_ADDR for off, _ in card.writes)
    assert not again["loaded"] and (S.PROG_DATA, S.encode(c.records[0])[0]) not in card.writes
    other = _ds_program()[1]
    other.compile(units=BASE)
    with pytest.raises(runtime.RuntimeCallError, match="not the one last loaded"):
        other.run_card(fake, load=False)
    # a program that never halts: ABORT written, and the shadow is cleared all the same
    card.regs, card.calls_seen = {1: 2}, 0
    card.read_status = card.read
    card.read = lambda off: (S.BUSY if off == S.STATUS else card.read_status(off))
    with pytest.raises(runtime.RuntimeCallError, match="did not halt"):
        prog.run_card(fake, timeout_s=0.01)
    assert (S.CTRL, S.ABORT) in card.writes and card.regs == {} and card.calls_seen == 5
    s.close()


@needs_fast
@pytest.mark.sim
def test_fastsim_program_seq_equals_host_and_golden(tmp_path):
    """One program of three op_dense_small calls: sequencer-driven and host-driven on the
    kernel with the sequencer, byte-identical outputs, the same configuration hash at
    every START, both the golden program's; the sequencer's trace holds every call."""
    s, prog, *_ = _ds_program()
    prog.compile(units=BASE)
    g = prog.golden()
    runs = {m: prog.run_fastsim(m, build_dir=tmp_path) for m in ("seq", "host")}
    for m, out in runs.items():
        assert out["ok"], (m, out.get("error"), out.get("log_tail"))
        assert out["regions"] == g["regions"], m
        assert out["hash_list"] == g["hashes"], m
        assert out["reads"]["hash_acc"] == g["hash_acc"]
        assert len(out["timeline"]["gaps"]) == 2 and out["timeline"]["gap_min"] > 0
    tr = S.parse_trace(runs["seq"]["trace"])
    assert [e["hash"] for e in tr] == g["hashes"] and [e["call"] for e in tr] == [0, 1, 2]
    st = S.status_fields(runs["seq"]["reads"]["seq_status"])
    assert st["done"] and not st["error"] and runs["seq"]["reads"]["seq_calls"] == 3
    s.close()


@needs_fast
@pytest.mark.sim
def test_fastsim_program_token_loop(tmp_path):
    """A LOOP over 4 tokens with the stream and the output bound to token values: the
    sequencer-driven run equals the golden program token for token."""
    rng = np.random.default_rng(5)
    s = runtime.open("golden", "op_dense_small", params={"N_IN": 64})
    w = s.load("w", rng.integers(-128, 128, (32, 64), dtype=np.int8))
    x = s.to(rng.integers(-128, 128, (8, 64), dtype=np.int8), layout="row")  # 4 x 2 rows
    y = s.empty((8, 32), np.int32)  # 4 tokens x 2 output rows
    x0 = s.to(np.asarray(x.cpu()[:2]), layout="row")
    y0 = s.empty((2, 32), np.int32)
    with s.program() as prog:
        s.call(x0, w, out=y0)
    # rebind the recorded call onto token-strided views of x and y: base + t * stride
    rc = prog.calls[0]
    rc.plan.entries[0] = (x._buf, 2 * 64)
    rc.plan.out = y._buf
    rc.bind = {"stream": 0, "out": 1}
    comp = prog.compile(units=BASE, n_tokens=4, v_stride=[128, 256, 0, 0])
    assert comp.records[-2].op == S.OP_LOOP
    g = prog.golden()
    out = prog.run_fastsim("seq", build_dir=tmp_path)
    assert out["ok"], out.get("log_tail")
    assert out["regions"] == g["regions"] and len(g["regions"]) == 4
    assert out["hash_list"] == g["hashes"] and len(set(g["hashes"])) == 4
    xs = np.asarray(x.cpu())
    for t in range(4):
        want = (xs[2 * t:2 * t + 2].astype(np.int32) @ np.asarray(w.cpu()).astype(np.int32).T)
        assert g["regions"][t] == want.astype("<i4").tobytes()
    s.close()


def _shared_out_loop():
    """A LOOP over 4 tokens, the stream bound to the token, every token's output into ONE
    tensor: only a per-call comparison sees tokens 0..2 (package SQ3, item 5)."""
    rng = np.random.default_rng(6)
    s = runtime.open("golden", "op_dense_small", params={"N_IN": 64})
    w = s.load("w", rng.integers(-128, 128, (32, 64), dtype=np.int8))
    x = s.to(rng.integers(-128, 128, (8, 64), dtype=np.int8), layout="row")
    x0 = s.to(np.asarray(x.cpu()[:2]), layout="row")
    y0 = s.empty((2, 32), np.int32)
    with s.program() as prog:
        s.call(x0, w, out=y0)
    rc = prog.calls[0]
    rc.plan.entries[0] = (x._buf, 2 * 64)
    rc.bind = {"stream": 0}
    prog.compile(units=BASE, n_tokens=4, v_stride=[128, 0, 0, 0])
    xs, wm = np.asarray(x.cpu()).astype(np.int32), np.asarray(w.cpu()).astype(np.int32)
    want = [(xs[2 * t:2 * t + 2] @ wm.T).astype("<i4").tobytes() for t in range(4)]
    prog.keep_alive = (x, w, x0, y0)  # the program's tensors live while it runs
    return s, prog, want


def test_a_write_to_ctrl_is_refused():
    """A WRITE record that STARTs the shell: fastsim showed the next CALL's START not taken
    and the WRITE's call taken for the CALL's (ERR_RESULT; no error when the RESULT bytes
    agree), while the golden walk says done (package SQ3, item 3)."""
    with pytest.raises(ValueError, match="CTRL"):
        S.encode(S.Record(S.OP_WRITE, offset=csr.CTRL, value=1))
    assert S.encode(S.Record(S.OP_WRITE, offset=csr.USER, value=1))[1] == csr.USER


def test_golden_program_regions_are_per_call():
    s, prog, want = _shared_out_loop()
    g = prog.golden()
    assert g["regions"] == want  # each token's own output
    assert g["final_regions"] == [want[3]] * 4  # what is left after the program
    s.close()


@needs_fast
@pytest.mark.sim
def test_fastsim_program_compares_call_by_call(tmp_path):
    s, prog, want = _shared_out_loop()
    g = prog.golden()
    for mode in ("seq", "host"):
        out = prog.run_fastsim(mode, build_dir=tmp_path)
        assert out["ok"], (mode, out.get("log_tail"))
        assert out["regions"] == g["regions"] == want, mode
        assert out["final_regions"] == g["final_regions"], mode
    s.close()


def test_asp_seq_listings(tmp_path, capsys):
    """``asp seq dis`` lists a capture's records; ``asp seq trace`` a run's trace with the
    gaps (from parsed entries, as run_card returns them, or raw words, as fastsim)."""
    import json

    from agentsparse.cli import main

    s, prog, *_ = _ds_program()
    prog.compile(units=BASE)
    opprogram.write(tmp_path / "p", prog)
    assert main(["seq", "dis", str(tmp_path / "p")]) == 0
    out = capsys.readouterr().out
    assert "CALL  op_dense_small" in out and "HALT" in out and "units ['op_passthrough'" in out
    words = (S.trace_entry(0, 1, 0, 10, 500, 0xAB) + S.trace_entry(1, 1, 0, 560, 900, 0xCD)
             + S.trace_entry(2, 1, S.ERR_RESULT, 970, 990, 0))
    (tmp_path / "raw.json").write_text(json.dumps({"trace": words, "units": BASE}))
    (tmp_path / "run.json").write_text(json.dumps({"trace": S.parse_trace(words),
                                                   "clk_mhz": 300}))
    assert main(["seq", "trace", str(tmp_path / "raw.json")]) == 0
    out = capsys.readouterr().out
    assert "op_dense_small" in out and "RESULT differs" in out
    assert "median 70" in out and "min 60" in out and "max 70" in out
    assert main(["seq", "trace", str(tmp_path / "run.json"), "--units", "a,b"]) == 0
    out = capsys.readouterr().out
    assert " b " in out and "(0.233 us)" in out
    (tmp_path / "none.json").write_text("{}")
    assert main(["seq", "trace", str(tmp_path / "none.json")]) == 2
    s.close()


# ── package SQ4: protected writes, long programs, a program that stays loaded ────────────


def _raw_writes(monkeypatch):
    """The encoder refuses protected WRITEs: their words as they are (old-behaviour probes)."""
    enc = S.encode

    def raw(rec):
        if rec.op == S.OP_WRITE:
            return [S.OP_WRITE, rec.offset, rec.value, 0, 0, 0, 0, 0]
        return enc(rec)

    monkeypatch.setattr(S, "encode", raw)


@needs_fast
@pytest.mark.sim
def test_fastsim_protected_write_halts(tmp_path, monkeypatch):
    """The card's case (package SQ3): two calls of the same size, a WRITE CTRL=1 between
    them. The RTL before SQ4 halted "done, no error" with the second output not written
    by its own call (the probe's own log, kept outside the repository); now ERR_PROT at the
    record, the first call done, the second never started; the golden walk agrees."""
    _raw_writes(monkeypatch)
    rng = np.random.default_rng(2)
    s = runtime.open("golden", "op_dense_small", params={"N_IN": 64})
    w = s.load("w", rng.integers(-128, 128, (32, 64), dtype=np.int8))
    xa, xb = (s.to(rng.integers(-128, 128, (2, 64), dtype=np.int8), layout="row")
              for _ in range(2))
    ya, yb = s.empty((2, 32), np.int32), s.empty((2, 32), np.int32)
    with s.program() as prog:
        s.call(xa, w, out=ya)
        s.call(xb, w, out=yb)
    comp = prog.compile(units=BASE)
    want = prog.golden()["regions"]
    for off in (csr.CTRL, csr.SOFT_RESET, S.N_TOKENS):
        comp.records = [comp.records[0], S.Record(S.OP_WRITE, offset=off, value=7),
                        *comp.records[1:]]
        comp.call_records = [0, 2]
        walk = prog.walk()
        assert (walk.err, walk.pc, len(walk.calls)) == (S.ERR_PROT, 1, 1)
        out = prog.run_fastsim("seq", build_dir=tmp_path)
        assert out["ok"], out.get("log_tail")
        st = S.status_fields(out["reads"]["seq_status"])
        assert (st["code"], st["pc"], st["done"]) == (S.ERR_PROT, 1, 0), (hex(off), st)
        assert out["reads"]["seq_calls"] == 1 and len(out["starts"]) == 1
        assert out["regions"] == want[:1]
        comp.records = [comp.records[0], *comp.records[2:]]
    s.close()


def _loop_program(n_tokens: int, n_calls: int = 3, n_in: int = 64, rows: int = 1):
    """``n_calls`` op_dense_small calls per token, each token's input rows and output slot
    in one tensor per call (Program.loop): token t reads rows [t*rows, (t+1)*rows)."""
    rng = np.random.default_rng(11)
    s = runtime.open("golden", "op_dense_small", params={"N_IN": n_in})
    w = s.load("w", rng.integers(-128, 128, (32, n_in), dtype=np.int8))
    xs = [rng.integers(-128, 128, (n_tokens * rows, n_in), dtype=np.int8)
          for _ in range(n_calls)]
    big_x = [s.to(x, layout="row") for x in xs]
    big_y = [s.empty((n_tokens * rows, 32), np.int32) for _ in range(n_calls)]
    with s.program() as prog:
        for k in range(n_calls):
            s.call(xs[k][:rows], w)
    strides = prog.loop(n_tokens, stream=dict(enumerate(big_x)), out=dict(enumerate(big_y)))
    prog.keep_alive = w  # the program keeps what it staged and was given in loop(), not w
    wm = np.asarray(w.cpu()).astype(np.int32)
    want = [(xs[k][t * rows:(t + 1) * rows].astype(np.int32) @ wm.T).astype("<i4").tobytes()
            for t in range(n_tokens) for k in range(n_calls)]
    return s, prog, strides, want, big_y


def test_program_loop_golden():
    """Program.loop: one token's calls, N tokens, each token's stream and output slot at
    base + t * stride; the golden program gives every token's own output."""
    s, prog, strides, want, big_y = _loop_program(5, rows=2)
    assert strides == [2 * 64, 2 * 32 * 4, 0, 0]
    comp = prog.compile(units=BASE)
    assert comp.n_tokens == 5 and comp.v_stride == strides
    assert [r.op for r in comp.records] == [S.OP_CALL] * 3 + [S.OP_LOOP, S.OP_HALT]
    assert all(r.bind == {"stream": 0, "out": 1} for r in comp.records[:3])
    g = prog.golden()
    assert g["regions"] == want and len(g["hashes"]) == 15
    assert S.hash_chain(g["hashes"][7:], S.hash_chain(g["hashes"][:7])) == g["hash_acc"]
    with pytest.raises(runtime.RuntimeCallError, match="split"):
        prog.loop(3, stream={0: s.to(np.zeros((5, 64), np.int8), layout="row")})
    with pytest.raises(runtime.RuntimeCallError, match="needs"):
        prog.loop(4, stream={0: s.to(np.zeros((4, 64), np.int8), layout="row")})
    with pytest.raises(runtime.RuntimeCallError, match="calls"):
        prog.loop(2, out={7: big_y[0]})
    s.close()


@needs_fast
@pytest.mark.sim
def test_fastsim_program_longer_than_the_trace(tmp_path):
    """600 calls (3 per token, 200 tokens) against a 512-entry trace: the trace keeps
    the last 512 (oldest first, from where it wrapped), op_cfg_hash's chain covers all
    600 (HASH_ACC from reset equals the golden chain, HASH_COUNT 600), and every call's
    output is its token's."""
    s, prog, _, want, _ = _loop_program(200)
    prog.compile(units=BASE)
    g = prog.golden()
    assert g["regions"] == want and len(want) == 600
    out = prog.run_fastsim("seq", build_dir=tmp_path)
    assert out["ok"], out.get("log_tail")
    assert out["regions"] == want
    assert out["reads"]["hash_count"] == 600 and out["reads"]["hash_acc"] == g["hash_acc"]
    tr = S.parse_trace(out["trace"])
    size = 1 << S.PARAMS["SEQ_TRACE_AW"]
    assert out["trace_first"] == 600 - size and len(tr) == size
    assert [e["call"] for e in tr] == list(range(600 - size, 600))
    assert [e["hash"] for e in tr] == g["hashes"][600 - size:]
    from agentsparse.runtime.program import chain_check

    st = S.status_fields(out["reads"]["seq_status"])
    assert chain_check(g["hashes"], 0, 0, out["reads"]["hash_acc"], 600, st)["equal"]
    s.close()


def test_chain_check():
    from agentsparse.runtime.program import chain_check

    hs = [0x11, 0x22, 0x33]
    acc0 = S.hash_chain([7, 8])
    ok = chain_check(hs, acc0, 2, S.hash_chain([7, 8, *hs]), 5, {"overrun": 0})
    assert ok["equal"] and ok["expected"] == S.hash_chain(hs, acc0)
    assert not chain_check(hs, acc0, 2, S.hash_chain([7, 8, 0x11, 0x23, 0x33]), 5, {})["equal"]
    assert not chain_check(hs, acc0, 2, S.hash_chain([7, 8, 0x11, 0x22]), 4, {})["equal"]
    assert not chain_check(hs, acc0, 2, ok["after"], 5, {"overrun": 1})["equal"]
    # HASH_COUNT wraps at 2^32
    assert chain_check(hs, acc0, 0xFFFF_FFFE, ok["after"], 1, {})["equal"]


def test_loop_output_bursts_stay_in_their_page():
    """A token's output slot at base + t * stride: with 17 rows of op_dense_small (2,176
    bytes, 68 beats) token 1's fourth burst crosses a 4 KiB page, which mp_drain (it takes
    the base as page aligned) would write as an illegal burst: refused at compile
    (fastsim's AXI monitor caught the same on the tok3072 program, stride 4,224 B)."""
    s, prog, strides, *_ = _loop_program(2, n_calls=1, rows=17)
    assert strides[1] == 17 * 32 * 4
    with pytest.raises(runtime.RuntimeCallError, match="crosses a 4096-byte page"):
        prog.compile(units=BASE)
    s.close()
    s, prog, *_ = _loop_program(8, n_calls=1, rows=4)  # 512 B a token: every burst aligned
    prog.compile(units=BASE)
    s.close()
