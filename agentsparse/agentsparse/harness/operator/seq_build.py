"""The on-card call sequencer in the generated kernel top (opt-in:
``kernel.write_build(..., sequencer=True)``, ``asp deploy build --sequencer``).

With the option the kernel's AXI-Lite port no longer goes straight to the shell's
registers: the host's port passes ``op_seq_hostgate`` (host writes to the shell are
dropped while a program runs), then ``op_seq_xbar`` (the vendored PULP ``axi_lite_xbar``)
joins it with the sequencer's own master (``op_seq``); the xbar's first slave is the
shell's register bus, unchanged (``op_csr``, ``op_eng_regs`` and ``op_soft_reset`` watch it
as they watched the host's port), its second the sequencer's window 0xE00..0xEFF.
``op_cfg_hash`` hashes the shell's configuration at every unit start
(``model/seq.py::cfg_words``). Without the option nothing here is used and every generated
file is byte for byte as before (``tests/test_operator_seq.py``).
"""

from __future__ import annotations

from typing import Any

from .model import seq as seq_model
from .tb import seq as seq_tb

MODULES = seq_tb.RTL  # the sequencer's sources, dependency order
LITE = (("awvalid", 1), ("awready", 1), ("awaddr", "`MP_AXIL_ADDR_W"), ("wvalid", 1),
        ("wready", 1), ("wdata", "`MP_AXIL_DATA_W"), ("wstrb", "`MP_AXIL_STRB_W"),
        ("bvalid", 1), ("bready", 1), ("bresp", "`MP_AXI_RESP_W"), ("arvalid", 1),
        ("arready", 1), ("araddr", "`MP_AXIL_ADDR_W"), ("rvalid", 1), ("rready", 1),
        ("rdata", "`MP_AXIL_DATA_W"), ("rresp", "`MP_AXI_RESP_W"))
BUS = "sh_axi_"  # the shell's register bus in a kernel with the sequencer


def spec(n_units: int, engines: Any = None, overrides: dict[str, int] | None = None
         ) -> dict[str, Any]:
    """What ``build.json`` records of the sequencer (``"sequencer"``)."""
    p = seq_model.params(overrides)
    return {"rec_aw": p["SEQ_REC_AW"], "tab_aw": p["SEQ_TAB_AW"],
            "trace_aw": p["SEQ_TRACE_AW"], "n_units": n_units,
            "n_eng": engines.n if engines is not None else 0, "window": [p["SEQ_BASE"],
                                                                         p["SEQ_END"]]}


def _decl(prefix: str) -> list[str]:
    return [f"  logic {'' if w == 1 else f'[{w}-1:0] '}{prefix}{n};" for n, w in LITE]


def _conns(port: str, net: str) -> list[str]:
    return [f"      .{port}{n}({net}{n})" for n, _ in LITE]


def cfg_words(p: dict[str, Any], engines: Any = None) -> list[str]:
    """The configuration words op_cfg_hash takes, as expressions on the top's nets, in
    ``model/seq.py::cfg_words``' order."""
    words = ["32'(unit_sel)", "cfg_frames", "frame_bytes", "cfg_user", "out_base[31:0]",
             "out_base[63:32]", "out_bytes"]
    for k in range(p["N_OPND"]):
        words += [f"cfg_opnd_base[{64 * k}+:32]", f"cfg_opnd_base[{64 * k + 32}+:32]",
                  f"cfg_opnd_bytes[{32 * k}+:32]"]
    for e in range(engines.n if engines is not None else 0):
        for j in range(3):
            x = 3 * e + j
            words += [f"e_opnd_base[{64 * x}+:32]", f"e_opnd_base[{64 * x + 32}+:32]",
                      f"e_opnd_bytes[{32 * x}+:32]"]
    return words


def add_to_top(top: str, p: dict[str, Any], n_units: int, engines: Any = None,
               overrides: dict[str, int] | None = None) -> str:
    """The generated top ``top`` with the sequencer: every use of the kernel's AXI-Lite
    port behind the port list moves to the shell's bus ``sh_axi_*``, which the
    sequencer's crossbar drives; the gate, crossbar, sequencer and hash are added."""
    q = seq_model.params(overrides)
    head, sep, body = top.partition("\n);\n")
    if not sep or "s_axi_control_" not in body:
        raise ValueError("not a generated operator kernel top")
    body = body.replace("s_axi_control_", BUS)
    decl = ["", "  // the sequencer (model/seq.py, seq_build.py): the host's port through",
            "  // op_seq_hostgate and op_seq's master onto the shell's register bus sh_axi_*",
            *_decl(BUS), *_decl("hg_"), *_decl("sq_"), *_decl("sr_"),
            "  logic seq_busy, seq_drop, hash_busy, hash_overrun;",
            "  logic [31:0] cfg_hash, cfg_hash_acc, cfg_hash_n;", ""]
    words = cfg_words(p, engines)
    n_eng = engines.n if engines is not None else 0
    inst = ["  op_seq_hostgate u_seq_gate (", "      .clk,", "      .rst_n,",
            *(c + "," for c in _conns("s_", "s_axi_control_")),
            *(c + "," for c in _conns("m_", "hg_")),
            "      .busy(seq_busy),", "      .dropped(seq_drop)", "  );", "",
            "  op_seq_xbar u_seq_xbar (", "      .clk,", "      .rst_n,", "      .rst_ni,",
            *(c + "," for c in _conns("s0_", "hg_")), *(c + "," for c in _conns("s1_", "sq_")),
            *(c + "," for c in _conns("m0_", BUS)), *_join(_conns("m1_", "sr_")), "  );", "",
            "  op_seq #(", f"      .REC_AW({q['SEQ_REC_AW']}),",
            f"      .TAB_AW({q['SEQ_TAB_AW']}),",
            f"      .TRACE_AW({q['SEQ_TRACE_AW']}),", f"      .N_ENG({n_eng}),",
            f"      .N_UNITS({n_units})", "  ) u_seq (", "      .clk,", "      .rst_n,",
            *(c + "," for c in _conns("s_", "sr_")), *(c + "," for c in _conns("m_", "sq_")),
            "      .busy(seq_busy),", "      .host_drop(seq_drop),", "      .hash(cfg_hash),",
            "      .hash_acc(cfg_hash_acc),", "      .hash_count(cfg_hash_n),",
            "      .overrun(hash_overrun)", "  );", "",
            "  op_cfg_hash #(", f"      .N_WORDS({len(words)})", "  ) u_cfg_hash (",
            "      .clk,", "      .rst_n,", "      .start,",
            "      .cfg({" + ", ".join(reversed(words)) + "}),",
            "      .hash(cfg_hash),", "      .acc(cfg_hash_acc),", "      .count(cfg_hash_n),",
            "      .busy(hash_busy),", "      .overrun(hash_overrun)", "  );", ""]
    anchor = "  assign clk = ap_clk;\n"
    if anchor not in body or "  logic unused;\n" not in body:
        raise ValueError("generated top without its clock assign or unused list")
    body = body.replace(anchor, anchor + "\n".join(decl) + "\n", 1)
    body = body.replace("  logic unused;\n", "\n".join(inst) + "\n  logic unused;\n", 1)
    body = body.replace("assign unused = &{1'b0, run,", "assign unused = &{1'b0, run, hash_busy,",
                        1)
    return head + sep + body


def _join(lines: list[str]) -> list[str]:
    return [x + "," for x in lines[:-1]] + lines[-1:]
