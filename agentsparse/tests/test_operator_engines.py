"""Engine arrays in the operator kernel (``harness/operator/engines.py``): N copies of a
unit, each on an AXI master of its own, fed by the call's frames in rotation and drained
in frame order; per-engine operand tables and counters in ``op_eng_regs``; an optional
write port (``op_wr_adapter``) for KV append between frames.

Opt-in: without ``engines`` the generated kernel files are byte-identical to those of
the framework before this change (digests below, computed on the two commits before it;
an engine study's ``op_spa`` kernel, as linked, was checked the same way by hand: its top
``1620294008679b38...`` with soft reset, as its running link has it)."""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path

import numpy as np
import pytest

from agentsparse.harness import lib
from agentsparse.harness.lib import cocotb_run
from agentsparse.harness.operator import engine_sim, engines, fastsim, kernel, units
from agentsparse.harness.operator.fpga import build
from agentsparse.harness.operator.model import config
from agentsparse.hwtools.site import tool_path

DATA = Path(__file__).parent / "data" / "op_kv_append"
KV_SRC = DATA / "op_kv_append.sv"
FAST, WHY = fastsim.available()
COCOTB, WHY_C = cocotb_run.available()
needs_fast = pytest.mark.skipif(not FAST, reason=f"verilator absent: {WHY}")
needs_both = pytest.mark.skipif(not (FAST and COCOTB), reason=f"simulator absent: {WHY_C}")
P = config.params()
BB = P["BEAT_BYTES"]

# sha256 of the generated files on next before engines existed (see the module docstring)
HEADERS = {"gen/op_params.svh": "6412e6f8b9c9878ab5682be0bf2db05ff57e890e7934f7f700dd9e6252e007d9",
           "gen/mp_params.svh": "b3e3efc38d7de66a236957d40d4b62a5842489c64b9307bd30496b3fe17e4fec",
           "kernel.xml": "f553ea1e73e371ea8fa64fec4cda0e3284c46d3f49bb7a2a5e8aa3338571a771",
           "link.cfg": "5380e02704a82d8bfbce17e0257b8361f40fba2b593de7467842b78bab200f49"}
# kv_append: a plain kernel holding a unit with a write port. Until 2026-11-24 its top
# left the unit's wr_* unconnected (e54016bc..., which Verilator refused: PINMISSING);
# since, op_wr_adapter connects them on m_axi_res (tests/test_operator_write_port.py).
# 2026-11-24 evening: soft_reset was 0310372e... (op_soft_reset
# now carries the request payload and its idle output is drain_idle_sr); kv_append was
# e4885d1b... (STATUS waits for the writer's acknowledgements: wr_idle). default unchanged.
TOPS = {"default": "d6088a5ee9ddcab4dc1bfa633afb767c5045ac1dd4593dba5dfc51adcf19837d",
        "soft_reset": "be3af00dd78c164e923e2886b35d18c3a71919dcffb06a5b75280599550eac22",
        "kv_append": "72c934c06ca615cc1c6f09167a0e42fa98bb8dbf27fecee7780b2fc59d20fc98"}


def _digests(tmp: Path, unit_list: list[str], **kw) -> dict[str, str]:
    build.prepare(tmp, units=unit_list, **kw)
    return {rel: hashlib.sha256((tmp / rel).read_bytes()).hexdigest()
            for rel in ("gen/op_krnl.sv", *HEADERS)}


def test_default_kernel_files_are_unchanged(tmp_path):
    base = list(kernel.BUILTIN_UNITS)
    for key, unit_list, kw in (("default", base, {}), ("soft_reset", base, {"soft_reset": True}),
                               ("kv_append", [*base, "op_kv_append"],
                                {"extra_sources": [KV_SRC]})):
        d = _digests(tmp_path / key, unit_list, **kw)
        assert d.pop("gen/op_krnl.sv") == TOPS[key], key
        assert d == HEADERS, key
        assert not (tmp_path / key / "gen" / "op_krnl_eng.sv").exists()


# ── golden models and refusals ───────────────────────────────────────────────────────────


def test_rotation_golden():
    for frames in range(0, 20):
        for n in (1, 2, 4, 8, 16):
            counts = engines.frame_counts(frames, n)
            assert sum(counts) == frames and max(counts) - min(counts) <= 1
            items = list(range(frames))
            per = engines.dispatch(items, n)
            assert [len(x) for x in per] == counts
            assert engines.collect(per) == items


def test_register_bank_golden():
    bank = engines.RegisterBank(4, 1)
    regs = engines.table_registers([[(0x8000_0000 + k, 100 + k), (0x9000_0000, 7)]
                                    for k in range(4)])
    for off, v in regs.items():
        bank.write(off, v)
    assert bank.read(engines.ENG_MAGIC) == engines.ENG_MAGIC_VALUE
    assert bank.read(engines.ENG_INFO) == 4 | (1 << 8)
    assert bank.read(engines.table_offset(2, 1)) == 0x8000_0002
    assert bank.read(engines.table_offset(2, 1) + 8) == 102
    assert bank.read(engines.table_offset(3, 2) + 4) == 0
    bank.write(engines.ENG_BASE + engines.ENG_STRIDE * 5, 1)  # engine 5 of 4: dropped
    assert bank.read(engines.ENG_BASE + engines.ENG_STRIDE * 5) == 0
    raw = {"e0_beats": 9, "e0_active": 11, "e0_requests_occ": 3 | (5 << 32) | (2 << 48)}
    assert engines.decode_counters(raw, 1) == [{"res_beats_delivered": 9,
                                                "res_active_cycles": 11, "res_requests": 3,
                                                "res_occ_max": 5, "wr_acks": 2}]


def test_engine_spec_refusals():
    u = ["op_passthrough", "op_dense_small"]
    with pytest.raises(ValueError, match="power of two"):
        engines.spec_for(u, {"op_dense_small": 3})
    with pytest.raises(ValueError, match="HBM"):
        engines.spec_for(u, {"op_dense_small": {"n": 2, "pcs": [4, 9]}})
    with pytest.raises(ValueError, match="baseline"):
        engines.spec_for(u, {"op_passthrough": 2})
    s = engines.spec_for(u, {"op_dense_small": 4})
    assert s.pcs == [8, 9, 10, 11] and s.slot == 1
    # soft reset with engines is built (tests/test_operator_engine_soft_reset.py), with a
    # write port too since 2026-11-24 (one op_wr_sr_gate per engine)
    w = engines.spec_for(u, {"op_dense_small": 2}, wr_units=["op_dense_small"])
    assert kernel.generate_top("op_krnl", u, P, soft_reset=True, engines=w).count(
        "op_wr_sr_gate u_e") == 2


def test_prepare_with_engines_writes_masters_and_bindings(tmp_path):
    prep = build.prepare(tmp_path, units=["op_passthrough", "op_dense_small"],
                         engines={"op_dense_small": {"n": 2, "pcs": [12, 14]}})
    cfg = (tmp_path / "link.cfg").read_text()
    assert "sp=op_krnl_1.e0_mem:HBM[12]" in cfg and "sp=op_krnl_1.e1_mem:HBM[14]" in cfg
    xml = (tmp_path / "kernel.xml").read_text()
    assert 'port name="m_axi_e1"' in xml and 'name="e1_mem"' in xml
    assert prep["engines"] == {"unit": "op_dense_small", "n": 2, "slot": 1, "pcs": [12, 14],
                               "wr": False}
    assert (tmp_path / "gen" / "op_krnl_eng.sv").is_file()


@pytest.mark.eda
@pytest.mark.skipif(not tool_path("verilator"), reason="verilator absent")
def test_engine_kernels_lint_clean(tmp_path):
    for n, extra, unit_list in ((1, [], ["op_passthrough", "op_dense_small"]),
                                (4, [], ["op_passthrough", "op_dense_small"]),
                                (2, [KV_SRC], ["op_passthrough", "op_kv_append"])):
        g = kernel.write_build(tmp_path / str(n), unit_list, extra_sources=extra,
                               engines={unit_list[-1]: n})
        incs = [g["include_dir"], *lib.include_dirs(g["sources"])]
        cmd = [tool_path("verilator"), "--lint-only", "-Wall", "--top-module", "op_krnl",
               *map(str, lib.verilator_config(g["sources"])),
               *(f"+incdir+{i}" for i in incs), *map(str, g["sources"])]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        assert r.returncode == 0, (r.stdout + r.stderr)[-3000:]


# ── simulation: op_dense_small as the engine (two resident operands per engine) ─────────


def _ds_call(n: int, frames: int, n_in: int = 128, seed: int = 0):
    rng = np.random.default_rng(seed)
    x = rng.integers(-128, 128, (frames, n_in), dtype=np.int8)
    images = [[rng.integers(-128, 128, (32, n_in), dtype=np.int8),
               rng.integers(-2**20, 2**20, (32,), dtype=np.int32)] for _ in range(n)]
    return x, images


@pytest.mark.sim
@needs_fast
@pytest.mark.parametrize("n", [2, 4])
def test_dense_small_engines_bit_exact_on_fastsim(tmp_path, n):
    x, images = _ds_call(n, 7)
    r = engine_sim.run("op_dense_small", n, x, images, params={"N_IN": 128},
                       build_dir=tmp_path)
    assert r["bit_exact"], r
    w_beats = 128 * 32 // BB  # column layout: one beat per input element (32 lanes)
    for k, e in enumerate(r["engines"]):
        frames_k = engines.frame_counts(7, n)[k]
        assert e["res_beats_delivered"] >= frames_k * w_beats
        assert e["res_active_cycles"] >= e["res_beats_delivered"]
    # an engine reading another engine's weights would give other numbers: swap two
    bad = engine_sim.run("op_dense_small", n, x, [images[1], images[0], *images[2:]],
                         params={"N_IN": 128}, build_dir=tmp_path)
    assert bad["bit_exact"]  # the golden follows the swap ...
    y0 = engines.per_engine_golden(units.get("op_dense_small").golden, x, images, n,
                                   **units.get("op_dense_small").params({"N_IN": 128,
                                                                         }))
    y1 = engines.per_engine_golden(units.get("op_dense_small").golden, x,
                                   [images[1], images[0], *images[2:]], n,
                                   **units.get("op_dense_small").params({"N_IN": 128,
                                                                         }))
    assert not np.array_equal(y0, y1)  # ... and the frames do depend on their engine


@pytest.mark.slow_sim
@needs_both
def test_engines_cocotb_equals_fastsim(tmp_path):
    x, images = _ds_call(2, 5, n_in=64, seed=3)
    kw = {"params": {"N_IN": 64}}
    a = engine_sim.run("op_dense_small", 2, x, images, backend="fastsim",
                       build_dir=tmp_path / "f", **kw)
    b = engine_sim.run("op_dense_small", 2, x, images, backend="sim",
                       build_dir=tmp_path / "s", **kw)
    assert a["bit_exact"] and b["bit_exact"]
    assert a["busy_cycles"] == b["busy_cycles"] and a["engines"] == b["engines"]
    assert a["counters"] == b["counters"]


# ── the write port: append between frames ───────────────────────────────────────────────


def kv_golden(x: np.ndarray, img: np.ndarray, **_: object) -> np.ndarray:
    """Golden of tests/data/op_kv_append/op_kv_append.sv over one engine's frames."""
    mem = np.array(img, dtype=np.uint8).copy()
    out = []
    for row in np.asarray(x, dtype=np.uint8):
        op, i, n = row[0] & 1, int(row[4:8].view("<u4")[0]), int(row[8]) & 31
        if op == 0:
            mem[i * BB:(i + 1) * BB] = row[BB:2 * BB]
            out.append(row[BB:2 * BB].copy())
        else:
            s = np.zeros(BB // 4, dtype=np.uint32)
            for b in range(n):
                s += mem[(i + b) * BB:(i + b + 1) * BB].view("<u4")
            out.append(s.view(np.uint8))
    return np.stack(out)


def _kv_unit() -> units.OperatorUnit:
    sig = {"unit": "op_kv_append", "golden": "tests:kv_golden",
           "operands": [{"name": "x", "role": "stream", "opnd": 0, "dtype": "uint8",
                         "shape": ["frames", 2 * BB], "layout": "row"},
                        {"name": "img", "role": "resident", "opnd": 1, "dtype": "uint8",
                         "shape": ["n"], "layout": "row"}],
           "out": {"name": "y", "role": "out", "dtype": "uint8", "shape": ["frames", BB],
                   "layout": "row"}}
    return units.OperatorUnit(name="op_kv_append", signature=sig, golden=kv_golden,
                              param_defaults={}, cfg_user=lambda up, sp, present: 0,
                              sources=[KV_SRC])


def _kv_frame(op: int, i: int, n: int = 1, data: bytes = b"") -> np.ndarray:
    row = np.zeros(2 * BB, dtype=np.uint8)
    row[0] = op
    row[4:8] = np.frombuffer(np.uint32(i).tobytes(), dtype=np.uint8)
    row[8] = n
    row[BB:BB + len(data)] = np.frombuffer(data, dtype=np.uint8)
    return row


@pytest.mark.sim
@needs_fast
def test_unit_append_is_seen_by_a_later_frame(tmp_path):
    n = 2
    rng = np.random.default_rng(5)
    images = [[rng.integers(0, 256, 64 * BB, dtype=np.uint8)] for _ in range(n)]
    tok = [rng.integers(0, 256, BB, dtype=np.uint8).tobytes() for _ in range(2)]
    # frames alternate engines: f -> f mod 2; per engine: read 4 beats at 40, append at
    # 42, read again (the append inside the range), read elsewhere
    rows = []
    for step in ([1, 40, 4, b""], [0, 42, 1, None], [1, 40, 4, b""], [1, 0, 16, b""]):
        for k in range(n):
            op, i, cnt, data = step
            rows.append(_kv_frame(op, i, cnt, tok[k] if data is None else data))
    x = np.stack(rows)
    r = engine_sim.run(_kv_unit(), n, x, images, build_dir=tmp_path)
    assert r["bit_exact"], r
    assert [e["wr_acks"] for e in r["engines"]] == [1, 1]
    y = kv_golden(x[0::2], images[0][0])
    assert not np.array_equal(y[0], y[2])  # the second read saw the appended beat


# ── fastsim backend: resident images are not rewritten on every call ──────────────────


@pytest.mark.sim
@needs_fast
def test_fastsim_backend_writes_an_unchanged_resident_tensor_once(tmp_path, monkeypatch):
    from agentsparse import runtime

    written: list[int] = []
    orig = fastsim._Images.path

    def path(self, blob):
        before = set(self.known.values())
        p = orig(self, blob)
        if p not in before:
            written.append(len(blob))
        return p

    monkeypatch.setattr(fastsim._Images, "path", path)
    rng = np.random.default_rng(0)
    with runtime.open("fastsim", "op_dense_small", params={"N_IN": 256},
                      build_dir=tmp_path) as sess:
        w = sess.load("w", rng.integers(-128, 128, (32, 256), dtype=np.int8))
        per_call = []
        for _ in range(3):
            written.clear()
            sess.call(rng.integers(-128, 128, (4, 256), dtype=np.int8), w)
            per_call.append(list(written))
        assert 8192 in per_call[0]  # the weight, once
        assert all(8192 not in c for c in per_call[1:]), per_call
        w.write(rng.integers(-128, 128, (32, 4), dtype=np.int8), at=0)  # changed: rewritten
        written.clear()
        y = sess.call(rng.integers(-128, 128, (4, 256), dtype=np.int8), w)
        assert 8192 in written and y.shape == (4, 32)
        images = list((Path(sess.backend._seq_runner.batch) / "images").glob("*.bin"))
        assert len(images) == 3  # this call's stream, weight and output region only


@pytest.mark.eda
@pytest.mark.skipif(not tool_path("verilator"), reason="verilator absent")
def test_dense_small_does_not_elaborate_at_a_beat_width_its_lanes_do_not_fill(tmp_path):
    """The Python check is skipped for a kernel without op_dense_small (BEAT_W = 512
    builds); the RTL guards itself when such headers reach it."""
    from agentsparse.harness.operator.model import config as op_config
    from agentsparse.hwtools import launch

    rtl = Path(kernel.__file__).parent / "rtl"
    srcs = [str(rtl / f) for f in ("op_ds_fetch.sv", "op_ds_mac.sv", "op_dense_small.sv")]
    lib = Path(kernel.__file__).parents[1] / "lib" / "rtl"
    for beat_w, ok in ((256, True), (512, False)):
        gen = tmp_path / str(beat_w)
        op_config.emit(gen, {"BEAT_W": beat_w})
        p = launch.tool("verilator", ["--lint-only", "-Wno-fatal", "-Wno-lint", "-Wno-style",
                                      f"-I{gen}", "-y", str(lib), "--top-module",
                                      "op_dense_small", *srcs],
                        exe=tool_path("verilator"), timeout=300)
        said = "DS_LANES * 8 must equal BEAT_W" in (p.stderr or "") + (p.stdout or "")
        assert said is not ok, (beat_w, (p.stderr or "")[-2000:])


# ── least-loaded dispatch: frames to idle engines, returned in order ─────────────────────


def test_least_loaded_golden_balances_a_period_that_matches_the_engines():
    """Frame costs with period 4 (one dear frame, three cheap ones): rotation gives every
    dear frame to engine 0; least-loaded spreads them."""
    costs = [3000, 300, 300, 300] * 8
    rot = [sum(c for f, c in enumerate(costs) if f % 4 == k) for k in range(4)]
    order = engines.dispatch_least_loaded(costs, 4)
    ll = [sum(c for c, k in zip(costs, order, strict=True) if k == j) for j in range(4)]
    assert max(rot) / min(rot) == 10 and max(ll) / min(ll) < 1.5
    per = [[f for f, k in enumerate(order) if k == j] for j in range(4)]
    assert engines.collect_ordered(per, order) == list(range(32))


def test_least_loaded_refusals_and_files(tmp_path):
    with pytest.raises(ValueError, match="dispatch 'random'"):
        engines.EngineSpec("op_dense_small", 2, 1, dispatch="random")
    with pytest.raises(ValueError, match="rotation only"):
        engines.EngineSpec("op_kv_append", 2, 1, wr=True, dispatch="least-loaded")
    ll = engines.EngineSpec("op_dense_small", 4, 1, dispatch="least-loaded")
    text = engines.generate_array("op_krnl", ll)
    assert "op_eng_lldispatch" in text and ".start(u_start[3])" in text
    assert "op_eng_dispatch" not in text and ll.to_json()["dispatch"] == "least-loaded"
    assert "dispatch" not in engines.EngineSpec("op_dense_small", 4, 1).to_json()
    assert ".OBUF(256)" in text and ".IBUF(32)" in text
    with pytest.raises(ValueError, match="obuf = 100"):
        engines.EngineSpec("op_dense_small", 2, 1, dispatch="least-loaded", obuf=100)
    x, images = _ds_call(2, 3)
    with pytest.raises(ValueError, match="same resident operands"):
        engine_sim.run("op_dense_small", 2, x, images, params={"N_IN": 128},
                       build_dir=tmp_path, dispatch="least-loaded")


@pytest.mark.eda
@pytest.mark.skipif(not tool_path("verilator"), reason="verilator absent")
def test_least_loaded_engine_kernel_lints_clean(tmp_path):
    from agentsparse import lint

    g = kernel.write_build(tmp_path, ["op_passthrough", "op_dense_small"],
                           engines={"op_dense_small": {"n": 4, "dispatch": "least-loaded"}})
    incs = [g["include_dir"], *lib.include_dirs(g["sources"])]
    cmd = [tool_path("verilator"), "--lint-only", "-Wall", "--top-module", "op_krnl",
           *map(str, lib.verilator_config(g["sources"])),
           *(f"+incdir+{i}" for i in incs), *map(str, g["sources"])]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, (r.stdout + r.stderr)[-3000:]
    rtl = Path(kernel.__file__).parent / "rtl"
    rep = lint.lint_files([rtl / "op_eng_lldispatch.sv", rtl / "op_eng_llcollect.sv"],
                          include_dirs=[g["include_dir"]])
    # as the rotation's modules: only S11 (verible's formatting) may remain
    assert {v.rule for v in rep.violations} <= {"S11"}, rep.violations


@pytest.mark.sim
@needs_fast
@pytest.mark.parametrize("n", [2, 4])
def test_least_loaded_dense_small_bit_exact_on_fastsim(tmp_path, n):
    x, images = _ds_call(1, 9, seed=4)
    r = engine_sim.run("op_dense_small", n, x, images * n, params={"N_IN": 128},
                       build_dir=tmp_path, dispatch="least-loaded")
    assert r["bit_exact"], r
    assert sum(e["res_beats_delivered"] for e in r["engines"]) >= 9 * 128 * 32 // BB


@pytest.mark.slow_sim
@needs_both
def test_least_loaded_cocotb_equals_fastsim(tmp_path):
    x, images = _ds_call(1, 5, n_in=64, seed=3)
    kw = {"params": {"N_IN": 64}, "dispatch": "least-loaded"}
    a = engine_sim.run("op_dense_small", 2, x, images * 2, backend="fastsim",
                       build_dir=tmp_path / "f", **kw)
    b = engine_sim.run("op_dense_small", 2, x, images * 2, backend="sim",
                       build_dir=tmp_path / "s", **kw)
    assert a["bit_exact"] and b["bit_exact"]
    assert a["busy_cycles"] == b["busy_cycles"] and a["engines"] == b["engines"]
    assert a["counters"] == b["counters"]
