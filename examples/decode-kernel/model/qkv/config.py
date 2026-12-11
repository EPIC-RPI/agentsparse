"""Parameters of d_qkv: the only place a parameter is defined.

The package renders PARAMS into hw/hls/gen/params.h (committed, never edited) and checks it
on every `asp regress`; a one-run override goes through `--set NAME=V` or ASP_PARAMS. Names
follow the kernel contract (decode-kernel/contract.md section 4). The default point is
toy-D; toy-B is `--set HEAD_DIM=16 G_Q=2 N_ENG=1`; l1b `--set N_KV=8 L_MAX=16`.
"""

import struct

import numpy as np

PARAMS: dict[str, int] = {
    "W_E": 16,  # f32 lanes in a vector word (S16)
    "HEAD_DIM": 64,  # toy-D and l1b; toy-B 16
    "G_Q": 4,  # query heads per KV head; toy-B 2
    "N_KV": 2,  # KV heads; l1b 8
    "N_ENG": 2,  # attention engines E (frame j to engine j % E); toy-B 1
    "PAGE_T": 16,  # tokens a raw page (the unit's T)
    "L_MAX": 2,  # layers whose held sv beats the task keeps; l1b 16
    "FMUL_OWN": 1,  # the own integer float multiply of dk-elem's dk_fp.h (1; 0 the operator)
    "FADD_OWN": 1,  # the own float add (dk_fp.h; d_qkv adds no floats, the header needs it)
    "DEFECT": 0,  # planted negative control (the study's design log): 0 none, 1 values sign-magnitude,
    #               2 held beat not seeded at step 0, 3 ack status ignored, 4 n_tail not
    #               advanced, 5 keys scaled by s_k instead of inv_s_k
    "QKV_LANES": 2,  # rows a cycle through each quantiser pass (d_qkv.h head_pass): divides W_E
    #                  and HEAD_DIM; every value gives the same bits
    "TB_BENCH": 0,  # vectors only: 1 writes one BUILD of the point's length (cycles a command)
    "QKV_ROWS": 768,  # derived: (G_Q + 2) HEAD_DIM N_KV
    "KVT_WORDS": 40,  # derived: N_KV (96 + 8 HEAD_DIM + 32) / 32, the S40 words of a layer
    "CODE_WORDS": 2,  # derived: ceil(HEAD_DIM / 32), words of HEAD_DIM int8 codes
    "Q_BEATS": 8,  # derived: ceil(G_Q HEAD_DIM / 32), the query beats of a frame
    "RAW_PAGE": 2080,  # derived: 2 PAGE_T + 2 PAGE_T HEAD_DIM bytes
    "KAPPA_C_BITS": 0x3E38AA3B,  # derived: f32(log2(e) / sqrt(HEAD_DIM)) as bits
}


def derive(p: dict[str, int]) -> dict[str, int]:
    hd, gq, kv = p["HEAD_DIM"], p["G_Q"], p["N_KV"]
    kc = struct.unpack("<I", struct.pack("<f", np.float32(np.log2(np.e) / np.sqrt(hd))))[0]
    return {"QKV_ROWS": (gq + 2) * hd * kv, "KVT_WORDS": kv * (96 + 8 * hd + 32) // 32,
            "CODE_WORDS": -(-hd // 32), "Q_BEATS": -(-gq * hd // 32),
            "RAW_PAGE": 2 * p["PAGE_T"] + 2 * p["PAGE_T"] * hd, "KAPPA_C_BITS": kc}


from agentsparse.flow.params import finalize

finalize(globals())
