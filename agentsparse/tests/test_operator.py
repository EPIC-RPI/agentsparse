"""The operator harness and runtime without a simulator: golden models, header mirror,
the generated kernel top and build files, layouts, and the runtime's golden backend
(card tensors, operand signatures, pooled staging, chaining, errors)."""

import subprocess

import numpy as np
import pytest

from agentsparse import runtime
from agentsparse.harness.operator import kernel
from agentsparse.harness.operator.fpga import build
from agentsparse.harness.operator.host import memory
from agentsparse.harness.operator.model import dense_small as ds
from agentsparse.harness.operator.model.test_models import *  # noqa: F403
from agentsparse.hwtools.site import tool_path
from agentsparse.runtime import layout

RNG = np.random.default_rng(11)


def test_generated_top_and_build_files(tmp_path):
    prep = build.prepare(tmp_path, units=["op_passthrough", "op_dense_small"])
    top = (tmp_path / "gen" / "op_krnl.sv").read_text()
    assert "GENERATED" in top.splitlines()[0]
    for port in ("m_axi_in_arvalid", "m_axi_res_rdata", "m_axi_out_wlast"):
        assert port in top
    names = [p.split("/")[-1] for p in prep["sources"]]
    assert "asp_ram_sdp.sv" not in names and "asp_fifo.sv" in names  # library by use
    cfg = (tmp_path / "link.cfg").read_text()
    assert cfg.count("HBM[0:7]") == 3 and "op_krnl_1.res_mem" in cfg
    xml = (tmp_path / "kernel.xml").read_text()
    assert xml.count('mode="master"') == 3 and 'offset="0x810"' in xml
    with pytest.raises(ValueError):
        kernel.write_build(tmp_path, ["op_dense_small"])


def test_memory_topology_parse():
    doc = {"mem_topology": {"m_mem_data": [
        {"m_type": "MEM_DRAM", "m_used": "1", "m_sizeKB": "0x40000", "m_tag": "HBM[0]",
         "m_base_address": "0x0"},
        {"m_type": "MEM_DRAM", "m_used": "0", "m_sizeKB": "0x40000", "m_tag": "HBM[1]",
         "m_base_address": "0x10000000"}]}}
    banks = memory.parse_topology(doc)
    assert memory.channel(banks, 0) == {"index": 0, "base": 0, "size": 256 << 20,
                                        "used": True, "type": "MEM_DRAM"}
    with pytest.raises(ValueError):
        memory.channel(banks, 1)
    with pytest.raises(ValueError):
        memory.channel(banks, 9)


@pytest.mark.parametrize(("shape", "dtype", "lay"), [
    ((3, 64), np.int8, "row"), ((3, 40), np.int8, "row"), ((32,), np.int32, "row"),
    ((32, 96), np.int8, "column"), ((20, 7), np.int16, "column"), ((5, 9), np.int32, "row")])
def test_layout_round_trip(shape, dtype, lay):
    a = RNG.integers(-100, 100, shape).astype(dtype)
    blob = layout.to_bytes(a, lay, 32)
    assert len(blob) == layout.nbytes(shape, dtype, lay, 32) and len(blob) % 32 == 0
    assert np.array_equal(layout.unpack(blob, shape, dtype, lay, 32), a)
    if lay == "column" and shape[0] * np.dtype(dtype).itemsize % 32 == 0:
        assert blob == a.T.tobytes()  # section 4: one column contiguous


def _golden_session(**kw):
    return runtime.open("golden", "op_dense_small", params={"N_IN": 64}, **kw)


def test_golden_backend_calls_and_tensors():
    w = RNG.integers(-128, 128, (32, 64), dtype=np.int8)
    b = RNG.integers(-2**20, 2**20, 32).astype(np.int32)
    x = RNG.integers(-128, 128, (5, 64), dtype=np.int8)
    with _golden_session() as s:
        wt = s.load("w", w)
        assert s.load("w", w) is wt and wt.layout == "column"
        assert np.array_equal(wt.cpu(), w)
        bt = s.to(b, name="b")
        assert bt.channel != wt.channel  # resident operands spread over channels
        assert np.array_equal(s.call(x, wt), ds.dense_small(x, w))
        assert np.array_equal(s.call(x, resident=wt), ds.dense_small(x, w))
        assert np.array_equal(s.call(x, wt, bt), ds.dense_small(x, w, b))
        assert set(s.last_timing) == {"host_s"}
        xt = s.to(x, name="x", layout="x")
        on_card = s.call(xt, wt, bt, out="card")
        assert isinstance(on_card, runtime.CardTensor)
        assert np.array_equal(on_card.cpu(), ds.dense_small(x, w, b))
        out = s.empty((5, 32), np.int32)
        assert s.call(x, wt, out=out) is out
        assert np.array_equal(out.cpu(), ds.dense_small(x, w))
        wt.free()
        with pytest.raises(runtime.RuntimeCallError, match="freed"):
            s.call(x, wt)


def test_golden_backend_refuses_bad_calls():
    w = RNG.integers(-128, 128, (32, 64), dtype=np.int8)
    x = RNG.integers(-128, 128, (2, 64), dtype=np.int8)
    with _golden_session() as s:
        wt = s.load("w", w)
        with pytest.raises(runtime.RuntimeCallError, match="N_IN is 64"):
            s.call(x[:, :32], wt)
        with pytest.raises(runtime.RuntimeCallError, match="expected int8"):
            s.call(x.astype(np.int16), wt)
        with pytest.raises(runtime.RuntimeCallError, match="takes 2..3"):
            s.call(x)
        with pytest.raises(ValueError, match="unknown cfg"):
            s.call(x, wt, cfg={"K": 3})
        row = s.to(w, layout="row")
        with pytest.raises(runtime.RuntimeCallError, match="layout"):
            s.call(x, row)
        with pytest.raises(ValueError):
            s.load("w", w[:, :32])
    with pytest.raises(ValueError, match="unknown parameters"):
        runtime.open("golden", "op_dense_small", params={"LANES": 32})
    with pytest.raises(ValueError):
        runtime.open("bogus")


def test_passthrough_chain_and_pool_growth():
    with runtime.open("golden", "op_passthrough", params={"N": 40}) as s:
        for frames in (1, 7, 200, 3, 1, 7):  # pools grow; cached plans follow them
            x = RNG.integers(-128, 128, (frames, 40), dtype=np.int8)
            y = s.call(s.call(x, out="card"))
            assert np.array_equal(y, x)


def test_unit_info():
    info = runtime.unit_info("op_dense_small")
    assert info["params"] == {"N_IN": 64, "N_OUT": 32}
    assert info["golden"].endswith("dense_small:dense_small")
    assert [o["role"] for o in info["signature"]["operands"]] == ["stream", "resident",
                                                                  "resident"]


def test_card_backend_refuses_without_xrt(monkeypatch):
    monkeypatch.delenv("XILINX_XRT", raising=False)
    with pytest.raises(runtime.RuntimeCallError, match="XILINX_XRT"):
        runtime.open("card", "op_dense_small")


@pytest.mark.parametrize("binary", sorted({p for p in (tool_path("yosys"),
                                                        tool_path("yosys_asic")) if p}))
def test_operator_kernel_elaborates_in_yosys(binary, tmp_path):
    """The ASAP7 front end accepts the whole operator kernel (yosys rejects some
    SystemVerilog that Verilator and Vivado accept)."""
    gen = kernel.write_build(tmp_path, ["op_passthrough", "op_dense_small"])
    srcs = " ".join(str(s) for s in gen["sources"])
    out = subprocess.run([binary, "-q", "-p", f"read_verilog -sv -I {gen['include_dir']} "
                          f"{srcs}; hierarchy -check -top op_krnl; proc"],
                         capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stderr[-2000:]


def _block_unit():
    """An attention-shaped unit whose shapes depend on the cache length: free symbols
    (n_blk, bound by the operands) and a product (keys has 16 n_blk rows)."""
    from agentsparse.harness.operator import units

    def golden(q, meta, keys, **_):
        k = keys.astype(np.int64).reshape(meta.shape[0], 16, -1).sum(axis=1)
        return (q.astype(np.int64) @ k.T).astype(np.int32)

    sig = {"unit": "op_blocks", "golden": "x:golden", "operands": [
        {"name": "q", "role": "stream", "opnd": 0, "dtype": "int8|int16",
         "shape": ["frames", "D"], "layout": "row"},
        {"name": "meta", "role": "resident", "opnd": 1, "dtype": "int8",
         "shape": ["n_blk", "MW"], "layout": "row"},
        {"name": "keys", "role": "resident", "opnd": 2, "dtype": "int8",
         "shape": ["16*n_blk", "D"], "layout": "row"}],
        "out": {"name": "s", "role": "out", "dtype": "int32", "shape": ["frames", "n_blk"],
                "layout": "row"}}
    return units.OperatorUnit("op_blocks", sig, golden, {"D": 32}, lambda *a: 0,
                              derive=lambda p: {**p, "MW": 8})


def test_free_shape_symbols_bound_per_call():
    u = _block_unit()
    with runtime.open("golden", u) as s:
        for n_blk in (3, 5):  # the cache length changes between calls of one session
            meta = RNG.integers(-5, 5, (n_blk, 8), dtype=np.int8)
            keys = RNG.integers(-5, 5, (16 * n_blk, 32), dtype=np.int8)
            q = RNG.integers(-5, 5, (2, 32)).astype(np.int16)
            y = s.call(q, s.to(meta), s.to(keys))
            assert y.shape == (2, n_blk)
            assert np.array_equal(y, u.golden(q, meta, keys))
        with pytest.raises(runtime.RuntimeCallError, match="16"):
            s.call(q, meta, keys[:-16])  # keys of 4 blocks, meta of 5
        with pytest.raises(runtime.RuntimeCallError, match="MW is 8"):
            s.call(q, meta[:, :4], keys)
        with pytest.raises(runtime.RuntimeCallError, match="expected int8"):
            s.call(q, meta.astype(np.int16), keys)


def test_two_units_share_card_tensors():
    """Sessions of two units in one process: a tensor one unit wrote on the card is the
    stream operand of the other's call."""
    x = RNG.integers(-128, 128, (3, 64), dtype=np.int8)
    w = RNG.integers(-128, 128, (32, 64), dtype=np.int8)
    with runtime.open("golden", "op_passthrough", params={"N": 64}) as a, \
            runtime.open("golden", "op_dense_small", params={"N_IN": 64}) as b:
        t = a.call(x, out="card")
        assert np.array_equal(b.call(t, b.load("w", w)), ds.dense_small(x, w))


def test_topk_matvec_registered_with_its_layouts():
    """The reference unit by name: its golden function, its weight layout equals the
    package's weight_image, its input words equal stream_words, per-call K/DENSE."""
    from agentsparse.harness.operator.units.topk_matvec.model import tkm

    info = runtime.unit_info("topk_matvec")
    assert info["unit"] == "op_topk_matvec" and info["params"]["N_IN"] == 5632
    p = tkm.params({"N_IN": 64, "N_OUT": 128})
    w = RNG.integers(-128, 128, (128, 64), dtype=np.int8)
    x = RNG.integers(-128, 128, (3, 64), dtype=np.int8)
    assert layout.to_bytes(w, "column", 32) == tkm.weight_image(w, p)
    words = tkm.stream_words(x, p)
    blob = layout.to_bytes(x, "row", 32)
    assert [int.from_bytes(blob[i:i + 32], "little") for i in range(0, len(blob), 32)] == words
    for k, d in ((8, 0), (0, 0), (5, 1)):
        with runtime.open("golden", "topk_matvec", params={"N_IN": 64, "N_OUT": 128,
                                                            "K": k, "DENSE": d}) as s:
            y = s.call(x, s.load("w", w))
            assert y.dtype == np.int32
            assert np.array_equal(y, tkm.topk_matvec(x, w, K=k, DENSE=d)["out"])
