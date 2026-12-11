"""The decode kernel's streams, word layouts and enumerations as data: the source of
``hw/streams.toml`` (``asp kernel streams check``; contract 2.2, 2.3, 3.2, 3.3, 3.9).

``python model/dk_streams.py`` writes the layout file; ``model/test_dk_streams.py`` checks
that the committed file is what this module writes, that the framework accepts it at every
point (toy-B, toy-D, l1b), and that it agrees with ``dk_graph`` (the units, the streams with
their producer and consumer, which streams are one word and which framed, the stub marks).
Pure Python (no NumPy, no framework), like ``dk_graph``.

Formats are the contract's 3.2 word layouts. The attention engine's words (S22 to S27) are
those of ``asp export rtl op_spa --wrap tapa`` (contract 3.2): S22's descriptor beats are
the unit's ``pack_frame`` (``spa_frame.DESC_FIELDS``); the request and response words
(S23 to S26) and the output words (S27) are given as one field each, their bit order being
the wrap's generated header, which the contract does not restate.
"""

from __future__ import annotations

from pathlib import Path

PARAMS = {"W_E": 16, "BEAT_W": 256, "HEAD_DIM": 64, "N_KV": 2, "E": 2, "P": 3}
POINTS = {  # the kernel's configurations (dk_config), as layout parameters
    "toy-B": {"W_E": 16, "BEAT_W": 256, "HEAD_DIM": 16, "N_KV": 2, "E": 1, "P": 2},
    "toy-D": {"W_E": 16, "BEAT_W": 256, "HEAD_DIM": 64, "N_KV": 2, "E": 2, "P": 3},
    "l1b": {"W_E": 16, "BEAT_W": 256, "HEAD_DIM": 64, "N_KV": 8, "E": 2, "P": 22},
}

#: HADQ (dk_config, 2026-11-28): d_quant is dk-elem's d_hadq (same id 4, same ports
#: but S7 in place of S38): its site 3 is the fixed-point Hadamard fused with the quantiser;
#: d_had (id 20, now unused) and S38 leave the graph. ``HADQ = False`` writes the float graph.
HADQ = True

UNIT_ID = {"dk_seq": 0, "d_embed": 1, "d_state": 2, "d_norm": 3, "d_quant": 4, "lin4": 5,
           "w_rd": 6, "d_rscale": 7, "d_rope": 8, "d_qkv": 9, "kv_app": 10, "kv_mem": 11,
           "attn": 12, "attn_rmux": 13, "d_anorm": 14, "d_swiglu": 15, "d_argmax": 16,
           "d_probe": 17, "g_rd": 18, "r_rd": 19, "d_had": 20, "e_rd": 21, "t_rd": 22,
           "sb_rd": 23, "sb_rw": 24}
if HADQ:
    del UNIT_ID["d_had"]
#: tasks with no unit id (no command stream, no done token): each small-buffer master is an
#: arbiter (with the clients) and a server (sb_rd / sb_rw, which own the AXI master and keep
#: ids 23 / 24), joined by S45 to S48 (2026-11-28; dk-mem sbsplit 9c1642d)
TASKS_NO_ID = ["sb_arb_rd", "sb_arb_rw"]
UNITS = list(UNIT_ID) + TASKS_NO_ID

OPCODES = {
    "d_embed": {"EMBED": 1}, "d_state": {"LOAD": 1, "EMIT": 2, "ADD": 3}, "d_norm": {"NORM": 1},
    "d_quant": {"QUANT": 1}, "lin4": {"LOADX": 1, "RUN": 2}, "w_rd": {"STREAM": 1},
    "d_rscale": {"SCALE": 1}, "d_rope": {"ROPE": 1}, "d_qkv": {"BUILD": 1, "DRAIN": 2},
    "kv_app": {"APPEND": 1}, "d_anorm": {"ANORM": 1, "DRAIN": 2}, "d_swiglu": {"SWIGLU": 1},
    **({} if HADQ else {"d_had": {"HAD": 1}}), "d_argmax": {"ARGMAX": 1},
    "d_probe": {"TOKIN": 1, "BLOCK_IN": 2, "TAP": 3, "QCODES": 4, "TOKEN": 5},
    "g_rd": {"ROW": 1}, "r_rd": {"ROW": 1}, "e_rd": {"EMBED": 1}, "t_rd": {"ROW": 1},
}
COMMANDED = list(OPCODES)
#: units that answer done tokens (w_rd answers none: lin4 RUN's token covers it)
ANSWERING = [u for u in COMMANDED if u != "w_rd"]

ENUMS = {
    "phase": (8, {"EMBED": 0, "ATTN": 1, "OPROJ": 2, "MLP": 3, "DOWN": 4, "HEAD": 5, "END": 15},
              "phase kinds (2.3)"),
    "unit": (8, UNIT_ID, "unit ids (2.3)"),
    "status": (8, {"OK": 0, "SCALARS": 1, "ROW_MISMATCH": 2, "NONFINITE": 3, "ORDER": 4,
                   "KV_WRITE": 5, "ENGINE": 6, "REFUSED": 7, "FRAMING": 8, "KV_READ": 9},
               "status codes (3.9)"),
    "matrix": (8, {"qkv": 0, "o": 1, "gu": 2, "down": 3, "head": 4},
               "matrix ids (3.3); lin4 RUN arg0"),
    "site": (16, {"attn_in": 0, "o_in": 1, "mlp_in": 2, "down_in": 3, "head_in": 4},
             "activation sites (3.2 S8); site s feeds matrix s"),
    "rscale_dest": (32, {"qkv": 0, "res": 1, "gu": 2, "logit": 3}, "d_rscale SCALE arg0 (3.2)"),
}
FLAGS = {"PROBE": 0, "A4": 1, "SPARSE": 2, "FORCED": 3, "VOID": 4}

#: the stub mark of every stream (contract 3.2 "Stubs", 3.9 point 9): "frame" (one word
#: with last, or a marked last word: see the format), or the one-word stream's mark
STUB_MARK = {"S9": "bit 63", "S18": "status != 0", "S28": "0xFFFFFFFF", "S32": "bit 255",
             "S33": "0xFFFFFFFF"}


def F(name, bits, **kw):
    return {"name": name, "bits": bits, **kw}


FORMATS = {
    "cmd": (128, None, "S1 command word (3.2)", [
        F("opcode", "7:0", doc="the unit's opcode (enum op_<unit>; END 0xFF)"),
        F("phase", "15:8", enum="phase"), F("layer", "23:16"),
        F("flags", "31:24", enum="cmd_flag"), F("step", "63:32"),
        F("arg0", "95:64"), F("arg1", "127:96")]),
    "done": (128, "zero", "S2 done token (3.2); END: value per counter, layer the counter index", [
        F("value", "63:0"), F("unit", "71:64", enum="unit"), F("status", "79:72", enum="status"),
        F("phase", "87:80", enum="phase"), F("layer", "95:88"), F("inst", "103:96")]),
    "vec": ("32*W_E", None, "a vector word: W_E binary32 lanes, element i at lane i % W_E of "
            "word i // W_E, the last word padded with +0; stub: every lane 0xFFFFFFFF", [
        F("lane", "31:0", type="f32", count="W_E")]),
    "xq_hdr": ("BEAT_W", "zero", "S8 xq word 0 (header); stub: n = 0 with last", [
        F("s_x", "31:0", type="f32", doc="informational"), F("z", "39:32"),
        F("a4", "40", type="flag"), F("site", "63:48", enum="site"), F("n", "95:64"),
        F("magic", "127:96", value=0x58510001)]),
    "xq_codes": ("BEAT_W", None, "S8 xq data word: code c at bits 8 (c % 32) of word c // 32", [
        F("code", "7:0", count="BEAT_W/8")]),
    "xs": (64, "zero", "S9 xs word", [
        F("s_x", "31:0", type="f32"), F("z", "39:32"), F("site", "47:40", enum="site_b"),
        F("stub", "63", type="flag", doc="the stub mark (3.2)")]),
    "wrow_hdr": ("BEAT_W", "zero", "S10 weight row header word (3.3)", [
        F("row", "31:0"), F("e", "39:32", type="int"), F("matrix", "47:40", enum="matrix"),
        F("layer", "55:48"), F("pad", "56", type="flag"), F("head", "57", type="flag"),
        F("m_row", "79:64"), F("magic", "95:80", value=0xD4C1), F("d_in", "111:96")]),
    "wrow_mant": ("BEAT_W", None, "S10 mantissa word: m[r, g] at bits 16 (g % 16)", [
        F("m", "15:0", count="BEAT_W/16")]),
    "wrow_codes": ("BEAT_W", None, "S10 code word: column c at bits 4 (c % 64)", [
        F("w", "3:0", count="BEAT_W/4")]),
    "lane": (128, "zero", "S11a lane_k row word (inside lin4)", [
        F("acc", "47:0", type="int"), F("e", "55:48", type="int"),
        F("matrix", "63:56", enum="matrix"), F("row", "95:64"), F("pad", "96", type="flag"),
        F("head", "97", type="flag"), F("hdr_err", "98", type="flag"),
        F("frm_err", "99", type="flag"), F("x_err", "100", type="flag"),
        F("cnt_err", "101", type="flag")]),
    "acc": (128, "zero", "S11 acc row word; rows ascending", [
        F("acc", "47:0", type="int"), F("e", "55:48", type="int"),
        F("matrix", "63:56", enum="matrix"), F("row", "95:64"),
        F("stub", "127", type="flag", doc="the stub mark on the last row (3.9 point 9)")]),
    "tok_hdr": ("BEAT_W", "zero", "S17 word 0", [
        F("page_addr", "31:0", doc="byte offset in port j's buffer, no port tag"),
        F("slot", "39:32"), F("sv", "55:40", doc="1 to 65535"), F("layer", "63:56"),
        F("step", "95:64")]),
    "tok_codes": ("BEAT_W", None, "S17 key or value words: int8 codes, channel c at bits "
                  "8 (c % 32) of word c // 32 (values two's complement)", [
        F("code", "7:0", type="int", count="BEAT_W/8")]),
    "tok_held": ("BEAT_W", None, "S17 last word: the held sv beat of the token's page", [
        F("sv", "15:0", count="BEAT_W/16")]),
    "ack": (32, None, "S18 kv_ack_j; a nonzero status is the stub", [
        F("status", "7:0", enum="status"), F("layer", "15:8"), F("step_lo", "31:16")]),
    "kvw_aw": (64, "zero", "S19 burst address word", [
        F("addr", "31:0"), F("beats_m1", "39:32"), F("end", "40", type="flag")]),
    "kvw_w": (289, None, "S20 burst data beat", [
        F("data", "255:0"), F("strb", "287:256"), F("last", "288", type="flag")]),
    "kvw_b": (8, "zero", "S21 write response", [F("bresp", "1:0")]),
    "frame_d0": ("BEAT_W", None, "S22 descriptor beat 0 (spa_frame.DESC_FIELDS bytes 0..31)", [
        F("cent_base", "31:0"), F("hdr_base", "63:32"), F("key_base", "95:64"),
        F("val_base", "127:96"), F("sink_base", "159:128"), F("tail_base", "191:160"),
        F("page_first", "207:192"), F("n_cand", "223:208"), F("n_tail", "239:224"),
        F("kappa_q", "255:240")]),
    "frame_d1": ("BEAT_W", "zero", "S22 descriptor beat 1 (bytes 32..63)", [
        F("kf", "7:0", type="int"), F("g", "15:8"), F("flags", "23:16"), F("n_tiers", "31:24"),
        F("tier", "31:0", count=4, offset=32, doc="(kb, vb, n u16) each")]),
    "frame_q": ("BEAT_W", None, "S22 query beats: code (g, c) at frame byte 64 + g HEAD_DIM + c", [
        F("code", "7:0", type="int", count="BEAT_W/8")]),
    "areq": (72, None, "S23 / S25 request (the wrap's req: addr 64, beats 5, tag 2, eoc 1)", [
        F("word", "71:0")]),
    "arsp": (259, None, "S24 / S26 response beat (the wrap's rsp: data 256, tag 2, last 1)", [
        F("word", "258:0")]),
    "aout": ("BEAT_W", None, "S27 output word (the wrap's out data)", [F("word", "255:0")]),
    "sbreq": ("BEAT_W", "zero", "S41 / S43 request word: a whole request to the small-buffer "
              "master; a write's data beats follow on the same stream, last on the final one", [
        F("offset", "31:0", doc="byte offset in the buffer (sba or sbb), a multiple of 32"),
        F("beats", "47:32", doc="1 .. 65,535"), F("write", "48:48"), F("eoc", "49:49",
                                                                      doc="the client's end of call")]),
    "sbxreq": (52, None, "S45 arbiter -> server request word (one a request): the client's "
               "request word's fields and the client", [
        F("offset", "31:0"), F("beats", "47:32"), F("write", "48:48"),
        F("eoc", "49:49", doc="the arbiter's end of call, after all three clients'"),
        F("client", "51:50", doc="the arbiter's client index")]),
    "sbxhdr": ("BEAT_W", "zero", "S47 arbiter -> server header word: S45's fields in [51:0]; "
               "a write's data beats follow, last on the final word", [
        F("offset", "31:0"), F("beats", "47:32"), F("write", "48:48"), F("eoc", "49:49"),
        F("client", "51:50")]),
    "sbdata": ("BEAT_W", None, "S41 / S43 / S47 write data, S42 / S44 / S46 / S48 read data: a beat", [
        F("word", "255:0")]),
    "sbstat": ("BEAT_W", "zero", "S42 / S44 status word ending every response (last)", [
        F("status", "7:0", doc="0, 8 (a write frame of another length), 9 (refused: outside the "
                               "client's regions, unaligned, zero beats)"),
        F("client", "23:16")]),
    "sigma": (32, None, "S28 asig: sigma[l, j]; stub 0xFFFFFFFF", [F("sigma", "31:0", type="f32")]),
    "prq": ("BEAT_W", None, "S31 pr_q: a frame's query codes, 32 a word", [
        F("code", "7:0", type="int", count="BEAT_W/8")]),
    "pr_tok": (256, "zero", "S32 pr_tok", [
        F("token", "31:0"), F("top1", "63:32", type="f32"), F("id1", "95:64"),
        F("top2", "127:96", type="f32"), F("id2", "159:128"),
        F("stub", "255", type="flag", doc="the stub mark (3.2)")]),
    "tokin": (32, None, "S33 pr_tokin: the step's input token; stub 0xFFFFFFFF", [
        F("token", "31:0")]),
    "emb_hdr": ("BEAT_W", "zero", "S39 emb_row word 0 (3.4)", [
        F("m", "15:0"), F("e", "23:16", type="int")]),
    "emb_codes": ("BEAT_W", None, "S39 code words: D_MODEL int8 codes, 32 a word", [
        F("code", "7:0", type="int", count="BEAT_W/8")]),
    "kvtab": ("BEAT_W", None, "S40 kvtab_rd: layer l's N_KV entries of 3.7 as stored", [
        F("byte", "7:0", count="BEAT_W/8")]),
}


def S(sid, name, producer, consumer, formats, last="sideband", frame="", count=None, doc=""):
    return {"id": sid, "name": name, "producer": producer, "consumer": consumer,
            "formats": formats, "last": last, "frame": frame, "count": count, "doc": doc}


VEC = ["vec"]
STREAMS = [
    S("S1", "cmd", "dk_seq", COMMANDED, ["cmd"], "none", "one word one command"),
    S("S2", "done", ANSWERING, "dk_seq", ["done"], "none", "one token a command"),
    S("S3", "emb_h", "d_embed", "d_state", VEC, frame="vector (D_MODEL)"),
    S("S4", "h", "d_state", "d_norm", VEC, frame="vector"),
    S("S5", "nq", "d_norm", "d_quant", VEC, frame="vector"),
    S("S6", "aq", "d_anorm", "d_quant", VEC, frame="vector (N_HEADS HEAD_DIM)"),
    S("S7", "mq", "d_swiglu", "d_quant" if HADQ else "d_had", VEC, frame="vector (D_FF)",
      doc="HADQ: read by d_quant's site 3 (d_hadq), the fixed-point Hadamard" if HADQ else ""),
    S("S8", "xq", "d_quant", "lin4", ["xq_hdr", "xq_codes"], frame="header, then codes"),
    S("S9", "xs", "d_quant", "d_rscale", ["xs"], "none", "one word a quantised vector"),
    S("S10", "wb", "w_rd", "lin4", ["wrow_hdr", "wrow_mant", "wrow_codes"], count="P",
      frame="the port's words as stored; last on a command's final beat"),
    S("S11a", "lane", "lin4", "lin4", ["lane"], count="P",
      frame="one word a row; last on the run's final row", doc="inside lin4"),
    S("S11", "acc", "lin4", "d_rscale", ["acc"], frame="one word a real row"),
    S("S12", "y_qkv", "d_rscale", "d_rope", VEC, frame="matrix rows"),
    S("S13", "y_res", "d_rscale", "d_state", VEC, frame="matrix rows"),
    S("S14", "y_gu", "d_rscale", "d_swiglu", VEC, frame="8 gate/up pairs a word (C5)"),
    S("S15", "y_logit", "d_rscale", "d_argmax", VEC, frame="16 logits a word"),
    S("S16", "qkv_r", "d_rope", "d_qkv", VEC, frame="group order (C4)"),
    S("S17", "kv_tok", "d_qkv", "kv_app", ["tok_hdr", "tok_codes", "tok_held"], count="N_KV",
      frame="2 + 2 ceil(HEAD_DIM / 32) words a token; a stub is one word"),
    S("S18", "kv_ack", "kv_app", "d_qkv", ["ack"], "none", "one word a token", count="N_KV"),
    S("S19", "kvw_aw", "kv_app", "kv_mem", ["kvw_aw"], "none", "one word a burst", count="N_KV"),
    S("S20", "kvw_w", "kv_app", "kv_mem", ["kvw_w"], "last", "beats of a burst", count="N_KV"),
    S("S21", "kvw_b", "kv_mem", "kv_app", ["kvw_b"], "none", "one word a burst", count="N_KV"),
    S("S22", "frame", "d_qkv", "attn", ["frame_d0", "frame_d1", "frame_q"], count="E",
      frame="2 descriptor beats, then the query beats; a stub is one beat"),
    S("S23", "areq", "attn", "attn_rmux", ["areq"], "none", "a request; eoc after the call",
      count="E"),
    S("S24", "arsp", "attn_rmux", "attn", ["arsp"], "none", "beats of a request, last in the word",
      count="E"),
    S("S25", "mreq", "attn_rmux", "kv_mem", ["areq"], "none", "as S23", count="N_KV"),
    S("S26", "mrsp", "kv_mem", "attn_rmux", ["arsp"], "none", "as S24", count="N_KV"),
    S("S27", "aout", "attn", "d_anorm", ["aout"], frame="17 G_Q beats a frame", count="E"),
    S("S28", "asig", "d_qkv", "d_anorm", ["sigma"], "none", "one word a frame"),
    S("S29", "pr_h", "d_state", "d_probe", VEC, frame="vector (probe >= 1)"),
    S("S30", "pr_tap", "d_quant", "d_probe", ["xq_hdr", "xq_codes"], frame="the site's S8 frame"),
    S("S31", "pr_q", "d_qkv", "d_probe", ["prq"], frame="a frame's query codes"),
    S("S32", "pr_tok", "d_argmax", "d_probe", ["pr_tok"], "none", "one word a step"),
    S("S33", "pr_tokin", "e_rd", "d_probe", ["tokin"], "none", "one word a step"),
    S("S34", "rdone", "attn_rmux", "dk_seq", ["done"], "none", "early status-9 token, END counters",
      count="E"),
    S("S35", "mdone", "kv_mem", "dk_seq", ["done"], "none", "END counters", count="N_KV"),
    S("S36", "gain_rd", "g_rd", "d_norm", VEC, frame="vector (D_MODEL)"),
    S("S37", "rope_rd", "r_rd", "d_rope", VEC, frame="vector (HEAD_DIM: cos then sin)"),
    *([] if HADQ else [S("S38", "mh", "d_had", "d_quant", VEC, frame="vector (D_FF)")]),
    S("S39", "emb_row", "e_rd", "d_embed", ["emb_hdr", "emb_codes"], frame="header, then codes"),
    S("S40", "kvtab_rd", "t_rd", "d_qkv", ["kvtab"], frame="N_KV KVTAB_STRIDE / 32 beats"),
    S("S41", "sba_req", ["e_rd", "g_rd", "t_rd"], "sb_arb_rd", ["sbreq", "sbdata"],
      frame="a request word (and a write's beats); one request outstanding a client",
      doc="a family: one stream a client, element c = client c of sb_rd (0 e_rd, 1 g_rd, 2 t_rd)"),
    S("S42", "sba_rsp", "sb_arb_rd", ["e_rd", "g_rd", "t_rd"], ["sbdata", "sbstat"],
      frame="a read's beats, then the status word", doc="a family: one stream a client"),
    S("S43", "sbb_req", ["r_rd", "d_probe", "dk_seq"], "sb_arb_rw", ["sbreq", "sbdata"],
      frame="a request word (and a write's beats); one request outstanding a client",
      doc="a family: one stream a client, element c = client c of sb_rw (0 r_rd, 1 d_probe, 2 dk_seq)"),
    S("S44", "sbb_rsp", "sb_arb_rw", ["r_rd", "d_probe", "dk_seq"], ["sbdata", "sbstat"],
      frame="a read's beats then the status word; a write's status word",
      doc="a family: one stream a client"),
    S("S45", "sba_xreq", "sb_arb_rd", "sb_rd", ["sbxreq"], "none", "one word a request",
      doc="the arbiter's link to the server (dk-mem sbsplit): a read request, tagged"),
    S("S46", "sba_xrsp", "sb_rd", "sb_arb_rd", ["sbdata", "sbstat"],
      frame="the S42 words of the request at the head",
      doc="the server's answer, which the arbiter forwards to the client it tagged"),
    S("S47", "sbb_xreq", "sb_arb_rw", "sb_rw", ["sbxhdr", "sbdata"],
      frame="a header word (and a write's beats), last on the final word",
      doc="the arbiter's link to the server: the tagged header and a write's data"),
    S("S48", "sbb_xrsp", "sb_rw", "sb_arb_rw", ["sbdata", "sbstat"],
      frame="the S44 words of the request at the head",
      doc="the server's answer, which the arbiter forwards to the client it tagged"),
]


def _q(v) -> str:
    if isinstance(v, str):
        return '"' + v.replace('"', '\\"') + '"'
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return f"0x{v:X}" if v > 0xFFFF else str(v)
    if isinstance(v, list):
        return "[" + ", ".join(_q(x) for x in v) + "]"
    raise TypeError(v)


def _table(d: dict) -> str:
    return "{ " + ", ".join(f"{k} = {_q(v)}" for k, v in d.items()) + " }"


def toml() -> str:
    out = ["# GENERATED by model/dk_streams.py (python model/dk_streams.py); do not edit.",
           "# The decode kernel's streams, word layouts and enumerations (contract 2.2, 2.3,",
           "# 3.2, 3.3, 3.9), checked by asp kernel streams check.", "",
           "[layouts]", 'kernel = "decode-kernel"', 'prefix = "DK"',
           "units  = " + _q(UNITS), "params = " + _table(PARAMS), ""]
    for name, (w, vals, doc) in ENUMS.items():
        out += [f"[enum.{name}]", f"width  = {w}", "values = " + _table(vals), f"doc    = {_q(doc)}", ""]
    out += ["[enum.site_b]", "width  = 8", "values = " + _table(ENUMS["site"][1]),
            'doc    = "activation sites in a byte (3.2 S9)"', ""]
    out += ["[enum.cmd_flag]", "bits   = true", "values = " + _table(FLAGS),
            'doc    = "bits of the command\'s flags byte (3.2 S1; VOID = 16, 3.9)"', ""]
    for u, ops in OPCODES.items():
        out += [f"[enum.op_{u}]", f'unit   = "{u}"', "width  = 8",
                "values = " + _table({**ops, "END": 0xFF}), f'doc    = "{u} opcodes (3.2 S1)"', ""]
    for name, (w, rest, doc, fields) in FORMATS.items():
        out += [f"[format.{name}]", f"width = {_q(w)}"]
        if rest:
            out.append(f'rest  = "{rest}"')
        out.append(f"doc   = {_q(doc)}")
        out.append("field = [")
        for f in fields:
            f = dict(f)
            off = f.pop("offset", None)
            if off is not None:       # tiers: four 32-bit elements from bit 32
                n = f.pop("count")
                for i in range(n):
                    lo = off + 32 * i
                    out.append("  " + _table({**f, "name": f"{f['name']}{i}",
                                              "bits": f"{lo + 31}:{lo}"}) + ",")
                continue
            out.append("  " + _table(f) + ",")
        out += ["]", ""]
    for s in STREAMS:
        out += ["[[stream]]", f'name     = "{s["name"]}"', f'id       = "{s["id"]}"',
                f"producer = {_q(s['producer'])}", f"consumer = {_q(s['consumer'])}",
                f"formats  = {_q(s['formats'])}", f'last     = "{s["last"]}"']
        if s["count"]:
            out.append(f'count    = "{s["count"]}"')
        if s["frame"]:
            out.append(f"frame    = {_q(s['frame'])}")
        mark = STUB_MARK.get(s["id"], "frame")
        out.append(f"doc      = {_q(((s['doc'] + '; ') if s['doc'] else '') + 'stub: ' + mark)}")
        out.append("")
    return "\n".join(out)


def write(path: Path | None = None) -> Path:
    p = path or Path(__file__).resolve().parents[1] / "hw" / "streams.toml"
    p.write_text(toml())
    return p


if __name__ == "__main__":
    print(write())
