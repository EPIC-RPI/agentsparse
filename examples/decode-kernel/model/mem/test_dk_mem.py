"""Tests of the memory tasks' golden model (model/dk_mem.py), against the kernel
contract's worked examples and the kernel's own goldens; they define correctness before
any hardware."""

import dk_mem as M
import kernel_src
import mem_cases as C
import numpy as np
import pytest
from config import PARAMS

T, D = PARAMS["PAGE_T"], PARAMS["HEAD_DIM"]


def _kv():
    return kernel_src.modules()[2]


def test_cmd_word_fields_round_trip():
    w = M.cmd_word(1, phase=2, layer=3, flags=8, step=0xDEADBEEF, arg0=7, arg1=2**32 - 1)
    assert M.cmd_fields(w) == {"opcode": 1, "phase": 2, "layer": 3, "flags": 8,
                               "step": 0xDEADBEEF, "arg0": 7, "arg1": 2**32 - 1}


def test_w_rd_stream_and_refusal():
    img = b"".join(bytes([i]) * 32 for i in range(8))
    j = M.w_rd_job(img, [M.cmd_word(1, arg0=3, arg1=2), M.cmd_word(1, arg0=1, arg1=0),
                         M.cmd_word(9), M.cmd_word(M.OP_END)])
    assert j["ra"] == [3, 4]
    b3, b4 = int.from_bytes(bytes([3]) * 32, "little"), int.from_bytes(bytes([4]) * 32, "little")
    # last on the command's final beat; a refused STREAM is one zero beat with last;
    # an opcode w_rd does not have moves nothing
    assert j["wb"] == [b3, b4 | 1 << 256, 1 << 256]


def test_contract_append_example_1_3_d():
    """Contract 1.3 (d): pos0 1000, boundary 960, step 3: tail token 43, page 2, slot 11;
    page at tail_base + 4,160; keys at + 736 (two beats), values at + 1,760."""
    t = 1000 + 1 - 960 + 3 - 1
    assert (t, t // T, t % T) == (43, 2, 11)
    word = np.arange(1 + 2 * D) % 100 - 50
    word[0] = 1234                                # sv
    bursts = _kv().append_bursts(0, t, word, T, D, None)
    assert [(a, len(d)) for a, d, _ in bursts] == [(4160, 32), (4160 + 736, 64),
                                                     (4160 + 1760, 64)]
    words = M.kv_tok_words(t, word, 4160, 0, 3, None, T, D, _kv())
    assert words[0] & 0xFFFFFFFF == 4160 and words[0] >> 32 & 0xFF == 11
    assert len(words) == 6


def test_first_4k_crossing_is_split_lower_part_first():
    """Contract 3.5: tail token 1,039's value write starts at 135,136 = 33 x 4,096 - 32
    and is two one-beat bursts."""
    word = np.zeros(1 + 2 * D, dtype=np.int64)
    bursts = _kv().append_bursts(0, 1039, word, T, D, None)
    assert [(a, len(d)) for a, d, _ in bursts][-2:] == [(135136, 32), (135168, 32)]


def test_value_bytes_are_twos_complement():
    """Contract 3.1 as revised in K1 (c9c7eee): raw-page values two's complement."""
    word = np.zeros(1 + 2 * D, dtype=np.int64)
    word[1 + D:1 + D + 3] = [-5, -127, 127]
    w = M.kv_tok_words(0, word, 0, 0, 0, None, T, D, _kv())
    assert w[3] & 0xFFFFFF == 0x7F81FB


def test_kv_req_ok_rules():
    big = 2**20
    assert M.kv_req_ok(0, 16, big) and M.kv_req_ok(4096 - 32, 1, big)
    assert not M.kv_req_ok(0, 17, big)          # more than KV_MAX_BEATS
    assert not M.kv_req_ok(0, 0, big)           # no beats
    assert not M.kv_req_ok(40, 1, big)          # not beat aligned
    assert not M.kv_req_ok(4096 - 32, 2, big)   # across 4 KiB


def test_kv_mem_refused_read_answers_its_count_of_zero_beats():
    img = bytes(range(256)) * 4
    j, _ = M.kv_mem_job(img, [(0, 17, 2), (32, 1, 1)], [], len(img))
    assert len(j["mrsp"]) == 18 and all(w & (2**256 - 1) == 0 for w in j["mrsp"][:17])
    assert j["mrsp"][16] >> 258 == 1 and j["mrsp"][16] >> 256 & 3 == 2
    assert j["ra"] == [1]
    assert j["mdone"][2] >> 72 & 0xFF == M.ST_REFUSED


def test_kv_mem_burst_read_to_last():
    """A burst whose last comes before or after its count is read to its last, at most
    its count of beats written, answered SLVERR (contract 3.9: frames end at last)."""
    img = bytes(1024)
    j, after = M.kv_mem_job(img, [], [(0, [1], [0xFFFFFFFF], 2),
                                      (64, [2, 3, 4], [0xFFFFFFFF] * 3, 2)], len(img))
    assert j["b"] == [2, 2] and j["wa"] == [0, 2, 3]
    assert after[96:128] == (3).to_bytes(32, "little")
    assert after[128:160] == bytes(32)             # the beat past the count is not written


def test_rmux_route_bound_and_tags():
    """Contract C10 as revised in K1: port addr[30:28], refused for j >= N_KV, a bit above
    30, or addr[27:0] + 32 beats > kv_bytes."""
    kvb = 6240
    assert M.rmux_route((1 << 28) | 64, 2, 0, kvb) == (True, 1)
    assert not M.rmux_route((2 << 28) | 64, 2, 0, kvb)[0]
    assert not M.rmux_route((1 << 31) | 64, 1, 0, kvb)[0]
    assert not M.rmux_route(kvb - 32, 2, 0, kvb)[0]
    assert M.rmux_route(kvb - 32, 1, 0, kvb)[0]


def test_row_rd_words():
    table = np.arange(64, dtype="<f4").tobytes()       # 4 rows of 16 float32
    j = M.row_rd_job(table, [M.cmd_word(1, arg0=1, arg1=16), M.cmd_word(1, arg0=9, arg1=16),
                             M.cmd_word(1, arg0=0, arg1=8), M.cmd_word(M.OP_END)],
                     "g_rd", 16, False, 4)
    assert j["ra"] == [2, 3]
    assert j["out"][0] == int.from_bytes(table[64:128], "little") | 1 << 512
    assert j["out"][1:] == [1 << 512, 1 << 512]       # zeros: row out of range; a stub
    assert [w >> 72 & 0xFF for w in j["done"]] == [0, 7, 7, 7]


def test_e_rd_forced_token():
    rb = 1 + PARAMS["D_MODEL"] // 32
    emb = bytes(32 * rb * 4)
    j = M.e_rd_job(emb, [9, 2], [M.cmd_word(1, step=1, arg0=0, flags=M.FLAG_FORCED),
                                 M.cmd_word(M.OP_END)])
    assert j["ta"] == [1] and j["tokin"] == [2] and j["ra"][0] == 2 * rb


@pytest.mark.parametrize("name", ["kvmem_l0h1", "kvmem_4k"])
def test_appends_leave_the_packers_image(name):
    """The appends of the emulator's decode tokens, through kv_mem, leave exactly the
    image the kernel's packer writes for the longer prompt (asserted in the case
    builder; this runs it)."""
    case = C.kvmem_cases()[name]
    assert case[2]["mem_after"] != case[2]["mem"]


def test_kv_wr_ok_rules():
    assert M.kv_wr_ok(4064, 1, 2**20) and not M.kv_wr_ok(4064, 2, 2**20)
    assert not M.kv_wr_ok(40, 1, 2**20)


def test_done_word_fields():
    d = M.done_word(13, 9, 15, 2, 7)
    assert d & (2**64 - 1) == 7 and d >> 64 & 0xFF == 13 and d >> 72 & 0xFF == 9
    assert d >> 80 & 0xFF == 15 and d >> 88 & 0xFF == 2


def test_kv_app_job_bursts_and_ack():
    """One append at slot 0 of a new page: three bursts (sv beat, keys, values), every
    strobe set, one response each, then the ack and the done token; END: the end word and
    one token with the bursts written."""
    word = np.zeros(1 + 2 * D, dtype=np.int64)
    word[0] = 7
    j = M.kv_app_job([{"t": 16, "word": word, "tail_base": 0, "layer": 1, "step": 3,
                       "held": None}], _kv(), T, D, kv_bytes=8192)
    assert [w & 0xFFFFFFFF for w in j["aw"][:-1]] == [2080, 2112, 3136]
    assert j["aw"][-1] == 1 << 40 and len(j["w"]) == 1 + 2 * D // 32
    assert j["ack"] == [0 | 1 << 8 | 3 << 16]
    assert j["done"][-1] & 0xFF == 3


def test_p_layout_rec_bytes_match_contract_3_8_at_l1b():
    """Contract 3.8: REC_BYTES = 32, 139,296, 405,568 at levels 0, 1, 2 (l1b)."""
    saved = dict(PARAMS)
    try:
        PARAMS.update(N_LAYERS=16, D_MODEL=2048, D_FF=8192, N_HEADS=32, N_KV=8, G_Q=4)
        assert [M.p_layout(p)[1] for p in (0, 1, 2)] == [32, 139296, 405568]
    finally:
        PARAMS.clear()
        PARAMS.update(saved)


def test_p_wr_job_word0_and_refusal():
    cmds = [M.cmd_word(1, step=0), M.cmd_word(5, step=0), M.cmd_word(2, layer=0, step=0),
            M.cmd_word(M.OP_END)]
    frames = {"pr_tokin": [77], "pr_tok": [5 | 0x3F800000 << 32 | 9 << 64],
              "pr_h": [[1, 2]], "pr_tap": [], "pr_q": []}
    j, img = M.p_wr_job(cmds, frames, 0, 1)
    w0 = int.from_bytes(img[:32], "little")
    assert w0 & 0xFFFFFFFF == 5 and w0 >> 32 & 0xFFFFFFFF == 77
    assert w0 >> 224 == M.PROBE_MAGIC
    assert [w >> 72 & 0xFF for w in j["done"]] == [0, 0, 7, 7]  # BLOCK_IN: no room at 0
    assert len(j["pr_h"]) == 2                                    # its frame still read


def test_t_rd_job_layer_and_stub():
    nb = PARAMS["N_KV"] * (96 + 8 * PARAMS["HEAD_DIM"] + 32) // 32
    tab = bytes(range(256)) * (nb * 2 * 32 // 256)
    j = M.t_rd_job(tab, [M.cmd_word(1, arg0=1, arg1=nb), M.cmd_word(1, arg0=0, arg1=nb,
                                                                    flags=M.FLAG_VOID),
                         M.cmd_word(M.OP_END)])
    assert j["ra"] == list(range(nb, 2 * nb))
    assert j["tab"][-1] == 1 << 256 and j["tab"][nb - 1] >> 256 == 1
    assert [w >> 72 & 0xFF for w in j["done"]] == [0, 0, 0]  # a void command answers 0


def test_append_at_a_base_not_4k_aligned_is_cut_at_4k():
    """A review: the tail starts 2,080 bytes after a 4 KiB aligned POS region; a
    two-beat write starting at 4,064 mod 4,096 is two bursts."""
    word = np.zeros(1 + 2 * D, dtype=np.int64)
    word[0] = 1
    b = M.append_bursts_at(6176, 1054, word, T, D, None, _kv())
    assert [(a, len(d)) for a, d, _ in b][2:4] == [(143328, 32), (143360, 32)]  # the values


def test_rmux_refusal_is_its_count_of_zero_valued_beats():
    """The attention unit routes responses by count: a refused request is answered with
    exactly `beats` beats of zero data, its tag, last on the final one (never an empty
    response); a count of 0 gets one beat. And the early status-9 token comes first."""
    img = bytes(range(256)) * 32
    reqs = [(1 << 28 | 64, 2, 1), ((2 << 28) | 64, 5, 3), (len(img), 0, 2), (1 << 28 | 0, 1, 0)]
    j, _ = M.rmux_job(reqs, [img, img], 0, len(img))
    rsp = j["arsp"]
    assert len(rsp) == 2 + 5 + 1 + 1
    refused = rsp[2:8]
    assert all(w & (2**256 - 1) == 0 for w in refused)
    assert [w >> 258 for w in refused] == [0, 0, 0, 0, 1, 1]
    assert [w >> 256 & 3 for w in refused] == [3] * 5 + [2]
    assert j["rdone"][0] == M.done_word(M.UNIT["rmux"], M.ST_BOUND, 0, 0, 2)


def test_rmux_refuses_every_shape_kv_mem_would():
    """a review: a request kv_mem could not serve (unaligned, across 4 KiB, 0 or more
    than KV_MAX_BEATS beats) is refused by attn_rmux itself, so it carries the early
    status-9 token; nothing reaches the port, and kv_mem sees no refusal."""
    img = bytes(8192)
    for addr, beats in ((0x50, 2), (4096 - 32, 2), (64, 0), (64, M.PARAMS["KV_MAX_BEATS"] + 1)):
        ok, _ = M.rmux_route((1 << 28) | addr, beats, 0, len(img))
        assert not ok and not M.kv_req_shape(addr, beats)
        j, mems = M.rmux_job([((1 << 28) | addr, beats, 1)], [img, img], 0, len(img))
        assert j["rdone"][0] == M.done_word(M.UNIT["rmux"], M.ST_BOUND, 0, 0, 1)
        assert len(j["arsp"]) == max(beats, 1) and all(w & (2**256 - 1) == 0 for w in j["arsp"])
        assert all(m["mreq"][:-1] == [] for m in mems)            # only the eoc word
        assert all(m["mdone"][2] >> 72 & 0xFF == 0 for m in mems)  # kv_mem refused nothing


def test_append_past_the_buffer_is_refused_and_writes_nothing():
    """a review: kv_mem bounds every write burst by kv_bytes (KV_BOUND or not, the
    backstop); kv_app refuses the tagged append itself before any burst (status 5, the
    case builder asserts no burst and the image unchanged)."""
    assert not M.kv_wr_ok((1 << 28) | 64, 1, 8192)
    assert not M.kv_wr_ok(8192 - 32, 2, 8192) and M.kv_wr_ok(8192 - 64, 2, 8192)
    import mem_cases as C
    _, job, _, _ = C.kvjoin_oob(kernel_src.modules()[2])
    assert [w >> 72 & 0xFF for w in job["done"]][:3] == [0, M.ST_WRITE, 0]


def test_an_append_whose_page_passes_kv_bytes_is_refused_whole():
    """Contract 3.9 at edc092d (dk_kv.token_fits): kv_app refuses, before any burst, an
    append whose page passes kv_bytes, answering 5 on its ack and done token; a bound per
    burst alone would let the sv beat land and the values not. The case kvjoin_edge has a
    page that straddles kv_bytes (a 4 KiB multiple) with its sv beat inside."""
    import mem_cases as C
    dk_kv = kernel_src.modules()[2]
    name, job, imgs, meta = C.kvjoin_edge(dk_kv)
    st = [w >> 72 & 0xFF for w in job["done"][:-1]]
    assert 0 in st and M.ST_WRITE in st and st == sorted(st)   # the fitting ones, then 5s
    assert job["done"][-1] >> 72 & 0xFF == M.ST_WRITE
    assert [a & 0xFF for a in job["ack"]] == st
    assert meta["kv_bytes"] % 4096 == 0


def test_sb_words():
    """Contract 3.10's request and status words."""
    w = M.sb_req_word(0x1234, 17)
    assert w & 0xFFFFFFFF == 0x1234 and w >> 32 & 0xFFFF == 17 and w >> 256 == 1
    assert M.sb_req_word(64, 2, write=True) >> 48 & 1 == 1 and M.sb_req_word(64, 2, True) >> 256 == 0
    assert M.sb_req_word(0, 0, eoc=True) >> 49 & 1 == 1
    assert M.sb_status_word(9, 2) == 9 | 2 << 16 | 1 << 256


def test_sb_region_rules():
    """Contract 3.10: a request wholly inside one of its client's regions, beat aligned,
    at least one beat; a request across two regions of one client is refused."""
    P = M.PARAMS
    e, t = P["SBA_EMB_BASE"], P["SBA_TOK_BASE"]
    assert M.sb_region_ok(0, 0, e, 1) and M.sb_region_ok(0, 0, t, 1)
    assert not M.sb_region_ok(0, 0, t - 32, 2)          # across emb and tokin
    assert not M.sb_region_ok(0, 0, e + 16, 1)          # not beat aligned
    assert not M.sb_region_ok(0, 0, e, 0)               # zero beats
    assert not M.sb_region_ok(0, 1, e, 1)               # another client's region
    assert not M.sb_region_ok(1, 1, P["SBB_STAT_BASE"], 1) and M.sb_region_ok(1, 2, P["SBB_STAT_BASE"], 1)


def test_sb_mux_answers_and_refusals():
    """A refused read is exactly `beats` zero beats and status 9 (0 beats: the status word
    alone); a write frame not `beats` long is 8 with the words within `beats` written; a
    write to sba is 9 with nothing written; clients served round-robin from 0."""
    P = M.PARAMS
    img = bytes(range(256)) * (P["SBB_DUMP_BASE"] // 256 + 64)
    du, st = P["SBB_DUMP_BASE"], P["SBB_STAT_BASE"]
    reqs = [[{"off": 0, "beats": 2, "write": False}],
            [{"off": du, "beats": 3, "write": True, "data": [7, 8]},
             {"off": st, "beats": 2, "write": False}],
            [{"off": st, "beats": 0, "write": False}]]
    j, after = M.sb_mux_job(1, reqs, img)
    assert j["rsp1"] == [M.sb_status_word(8, 1), 0, 0, M.sb_status_word(9, 1)]
    assert after[du:du + 64] == (7).to_bytes(32, "little") + (8).to_bytes(32, "little")
    assert j["rsp2"] == [M.sb_status_word(9, 2)]
    assert j["wa"] == [du // 32, du // 32 + 1] and j["ra"] == [0, 1]
    j, after = M.sb_mux_job(0, [[], [{"off": P["SBA_GAIN_BASE"], "beats": 1, "write": True,
                                      "data": [5]}], []], img)
    assert j["rsp1"] == [M.sb_status_word(9, 1)] and after == img and j["wa"] == []


# ---- the split masters (2026-11-28): arbiter sb_arb_rd / sb_arb_rw above, server sb_rd / sb_rw below


def _sb_cases():
    return {n: c for n, c in C.sb_cases().items() if c[0] in ("sb_rd", "sb_rw")}


@pytest.mark.parametrize("name", sorted(_sb_cases()))
def test_split_composes_to_the_mux(name):
    """Arbiter and server composed give the mux's words on every client stream and memory
    channel, and its image (every mux case, and the split's own: interleaved clients, a
    refused request between two good ones, a client ending first, the stalled-consumer
    case); C.sb_case asserts it when it builds the case, this test again from the words."""
    task, job, mems, _ = _sb_cases()[name]
    m = 0 if task == "sb_rd" else 1
    s, after = M.sb_split_job(m, [job[f"req{c}"] for c in range(M.SB_CLIENTS)], mems["mem"])
    for st in ("rsp0", "rsp1", "rsp2", "ra", "rd", "wa", "wd", "wr"):
        assert s[st] == job[st], st
    assert bytes(after) == mems.get("mem_after", mems["mem"])
    assert s["xreq"] == job[C.XQ[m]] and s["xrsp"] == job["xrsp"]


def test_sbx_word_widths_and_tag():
    """The tagged request: the client's [49:0], the client at [51:50]; sba 52 bits with no
    last, sbb last at bit 256 (0 when a write's data follow)."""
    h = M.sb_req_word(0x12340, 513)
    a = M.sbx_req_word(0, h, 2)
    assert a < 1 << 52 and M.sbx_fields(0, a) == {"off": 0x12340, "beats": 513, "write": 0,
                                                   "eoc": 0, "client": 2, "last": 1}
    b = M.sbx_req_word(1, M.sb_req_word(64, 3, write=True), 1, last=False)
    assert M.sbx_fields(1, b)["last"] == 0 and M.sbx_fields(1, b)["client"] == 1
    assert b >> 52 & ((1 << 204) - 1) == 0


def test_arbiter_order_is_round_robin_one_whole_request_at_a_time():
    """Round-robin from client 0, the next search from the client after the one granted;
    an ended client is skipped; one end-of-call word after all three ended."""
    R = lambda off, n: M.sb_req_word(off, n)  # noqa: E731
    E = M.sb_req_word(0, 0, eoc=True)
    req = [[R(0, 1), R(32, 1), E], [R(64, 1), E], [E]]
    xreq, grants = M.sb_arb_grant(0, req)
    assert grants == [0, 1, 0]
    assert [M.sbx_fields(0, w)["off"] for w in xreq[:-1]] == [0, 64, 32]
    assert M.sbx_fields(0, xreq[-1])["eoc"] == 1 and len(xreq) == 4


def test_arbiter_forwards_sbb_write_frames_and_drops_sba_ones():
    """sbb: a write's header then its data words to last on xreq, as sent; sba: the data
    words are read and dropped, the header alone goes (the server refuses it, 9)."""
    E = M.sb_req_word(0, 0, eoc=True)
    P = M.PARAMS
    hdr = M.sb_req_word(P["SBB_DUMP_BASE"], 2, write=True)
    frame = [hdr, 5, 6 | 1 << 256]
    xb, _ = M.sb_arb_grant(1, [[E], frame + [E], [E]])
    assert xb[:3] == [M.sbx_req_word(1, hdr, 1, last=False), 5, 6 | 1 << 256]
    xa, _ = M.sb_arb_grant(0, [[E], frame + [E], [E]])
    assert len(xa) == 2 and M.sbx_fields(0, xa[0])["write"] == 1
    j, _ = M.sb_srv_job(0, xa, bytes(64))
    assert j["xrsp"] == [M.sb_status_word(9, 1)] and j["wa"] == []


def test_server_checks_the_region_of_the_tagged_client():
    """The region check is the tag's client: a gain-region read tagged client 1 is served,
    the same read tagged client 0 is refused with that client's count of zero beats."""
    P = M.PARAMS
    img = bytes(range(256)) * (P["SBA_TAB_BASE"] // 256 + 64)
    h = M.sb_req_word(P["SBA_GAIN_BASE"], 2)
    eoc = M.sbx_req_word(0, M.sb_req_word(0, 0, eoc=True), 0)
    good, _ = M.sb_srv_job(0, [M.sbx_req_word(0, h, 1), eoc], img)
    bad, _ = M.sb_srv_job(0, [M.sbx_req_word(0, h, 0), eoc], img)
    assert good["xrsp"][-1] == M.sb_status_word(0, 1) and len(good["ra"]) == 2
    assert bad["xrsp"] == [0, 0, M.sb_status_word(9, 0)] and bad["ra"] == []


def test_a_client_never_sees_another_clients_words():
    """Routing: each client's stream holds exactly its own requests' answers, in its
    request order (sbrd_inter: nine requests of three clients, interleaved)."""
    task, job, mems, _ = C.sb_cases()["sbrd_inter"]
    xreq, grants = M.sb_arb_grant(0, [job[f"req{c}"] for c in range(3)])
    assert grants == [0, 1, 2, 0, 1, 2, 0, 1]
    for c in range(3):
        sts = [w for w in job[f"rsp{c}"] if w >> 256 & 1]
        assert sts and all(w >> 16 & 0xFF == c for w in sts)
        assert len(sts) == grants.count(c)
