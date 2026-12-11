"""Inputs of the software-simulated kernel (the TAPA hosts under sim/tapa/; first written for the study's threaded kernel kernel_sim.cpp, not in this snapshot) for one call, from the kernel
emulator (vendored under kernel/): its tensors as the kernel's tables, the prompt's K/V
history after the emulator's prefill, the call's scalars, and the trace of d_qkv's inputs and
outputs that the d_qkv stand-in replays (taken from the command-level kernel
`model/dk_cmdsim.py`, which equals the emulator's forward pass: model/test_cmdsim.py).
Also writes ref.json: the emulator's own tokens and probes for the comparison.

    python sim/make_inputs.py CONFIG OUT_DIR [--steps N] [--probe P] [--forced] [--seed S]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

STUDY = Path(__file__).resolve().parents[1]
for p in (STUDY / "model" / "seq", STUDY / "model"):
    sys.path.insert(0, str(p))

import numpy as np  # noqa: E402

import dk_cmdsim as K  # noqa: E402
import dk_fp as F  # noqa: E402
import dk_run  # noqa: E402
import dk_seq as S  # noqa: E402
import seq_table as T  # noqa: E402
from agentsparse.bridge.system import manifest as mf  # noqa: E402
from agentsparse.bridge.system.emulator import load_class  # noqa: E402

MANIFESTS = {"toy-B": "system_toyB.toml", "toy-D": "system_toyD.toml",
             "toy-D-unit": "system_toyD_unit.toml",  # DkEmulatorUnit: the unit's attention
             "toy-D1-unit": "system_toyD_unit.toml",  # the same kernel built with E = 1
             # the sparse long-context call (DkEmulatorSparse: a 1,610-token prompt image of
             # positional pages behind a sink, 99 candidates, budget B70, room for 64 tokens)
             "toy-D-sparse": "system_toyD_sparse.toml",
             # the kernel's edge point (dk_emu.edge_tensors: sigma not a power of two,
             # embedding codes of -128, the head's rows in equal pairs so every token is a
             # logit tie): what the toys lack and a real export has
             "toy-B-edge": "system_toyB_edge.toml",
             "toy-D-edge-unit": "system_toyD_unit_edge.toml"}
B4K = 4096


def emulator(cfgname):
    m = mf.load(STUDY / "model" / "systems" / MANIFESTS[cfgname])
    cls, _, _ = load_class(m.emulator, m.root)
    return cls(m)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("config", choices=list(MANIFESTS))
    ap.add_argument("out", type=Path)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--probe", type=int, default=2)
    ap.add_argument("--forced", action="store_true")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--fault", default=None,
                    help="the real attention path only: injected errors (FAULTS), one name "
                         "or several joined by '+', checked by check_fault.py")
    a = ap.parse_args(argv)
    faults = a.fault.split("+") if a.fault else []
    assert all(f in FAULTS for f in faults), f"--fault: {sorted(FAULTS)}"
    if "e_rd" in faults:
        a.forced = True
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    emu = emulator(a.config)
    sparse = getattr(emu, "sparse", None) if a.config.endswith("-sparse") else None
    unit = a.config.endswith("-unit") or sparse is not None
    edge = "-edge" in a.config
    cfg = S.config(a.config.removesuffix("-unit").removesuffix("-sparse").removesuffix("-edge"))
    t = emu.t
    st = emu.prefill(dk_run.prompt_tokens(a.seed, cfg.VOCAB,
                                          sparse["n_prompt"] if sparse else None))
    dk_run.write_state(out / "prompt_state.npz", st)
    mode = (T.MODE_FORCED if a.forced else 0) | (T.MODE_SPARSE if sparse else 0)
    sc = S.Scalars(a.steps, int(st["position"]), int(st["token"]), mode=mode,
                   probe=a.probe).filled(cfg)
    rng = np.random.default_rng([a.seed, 0xF0])
    forced = [int(x) for x in rng.integers(0, cfg.VOCAB, a.steps)] if a.forced else None
    forced_in = list(forced) if forced else None  # the tokens the kernel reads (tokin)
    if "e_rd" in faults:
        forced_in[1] = cfg.VOCAB    # e_rd refuses a token not below VOCAB (the reference and
        #                             the trace stay the clean twin's: a fault run is checked
        #                             against dk_graph and the twin, sim/check_fault.py)

    def w(name, arr, dt):
        np.ascontiguousarray(np.asarray(arr).astype(dt)).tofile(out / name)

    # HADQ: the scalars hq_f0..3 from the tensors' per-layer F (kernel dk_pack.hq_f_scalars)
    import dk_pack
    hq_words = (dk_pack.hq_f_scalars(t["hq_f"]) if T.hadq(cfg) and "hq_f" in t
                else [0, 0, 0, 0])
    pb = cfg.port_beats()
    # kv_cap: the packer's capacity (kv_images; a sparse call's is its manifest's)
    n0_cap = sparse["capacity"] if sparse else int(st["position"]) + a.steps
    assert int(st["position"]) + a.steps <= n0_cap, "the call is longer than its K/V images"
    dims = dict(L=cfg.L, D=cfg.D_MODEL, FF=cfg.D_FF, NH=cfg.N_HEADS, KV=cfg.N_KV,
                HD=cfg.HEAD_DIM, GQ=cfg.G_Q, V=cfg.VOCAB, P=cfg.P, E=cfg.E, QKV=cfg.QKV_ROWS,
                MAXPOS=cfg.MAX_POS, N0=int(st["position"]), NSTEPS=sc.n_steps,
                POS0=sc.pos0, TOK0=sc.tok0, MODE=sc.mode, PROBE=sc.probe, EOS=sc.eos,
                AFRAMES=sc.attn_frames, ADENSE=sc.attn_dense, KVCAP=n0_cap,
                **{f"HQF{i}": v for i, v in enumerate(hq_words)},
                **{f"PB_{k}": pb[k] for k in ("qkv", "o", "gu", "down", "head")})
    (out / "dims.txt").write_text("".join(f"{k} {v}\n" for k, v in dims.items()))
    w("emb_codes.i8", t["emb"], np.int8)
    w("emb_m.u16", t["m_emb"], np.uint16)
    w("emb_e.i8", t["e_emb"], np.int8)
    w("gain.f32", t["gain"], np.float32)
    w("rope.f32", t["rope"], np.float32)
    w("sigma.f32", t["sigma"], np.float32)
    w("forced.i32", forced_in if forced_in else [0] * a.steps, np.int32)
    n0 = int(st["position"])
    w("exp2.i64", F.EXP2, np.int64)
    for ly in range(cfg.L):
        for name, *_ in cfg.matrices():
            w(f"w_{name}{ly}.i8", t[f"w_{name}{ly}"], np.int8)
            w(f"m_{name}{ly}.u16", t[f"m_{name}{ly}"], np.uint16)
            w(f"e_{name}{ly}.i8", t[f"e_{name}{ly}"], np.int8)
    w("head_hi.i8", t["w_head_hi"], np.int8)
    w("head_lo.u8", t["w_head_lo"], np.uint8)
    w("m_head.u16", t["m_head"], np.uint16)
    w("e_head.i8", t["e_head"], np.int8)
    m = emu.manifest
    hk = {p.name: np.asarray(st[m.history_key(p)]) for p in m.histories()}
    for ly in range(cfg.L):
        for j in range(cfg.N_KV):
            w(f"hk_{ly}_{j}.i8", hk["k_new"][ly][:, j], np.int8)
            w(f"hv_{ly}_{j}.i8", hk["v_new"][ly][:, j], np.int8)
            w(f"hsv_{ly}_{j}.u16", hk["sv_new"][ly][:, j], np.uint16)

    # the packed images the real memory tasks read (the kernel's packer, vendored): the
    # weight ports, the embedding table, the gains, and the rotary rows of this call (row s
    # holds position pos0 + s, contract 3.4)
    import dk_pack
    images, _ = dk_pack.pack(t, cfg)   # _: the weight rows' (port, offset) index
    for k in range(cfg.P):
        (out / f"img_w_port{k}.bin").write_bytes(images[f"w_port{k}"])
    for name in ("emb", "gains"):
        (out / f"img_{name}.bin").write_bytes(images[name])
    rb = cfg.HEAD_DIM * 4
    (out / "img_rope.bin").write_bytes(images["rope"][sc.pos0 * rb:(sc.pos0 + sc.n_steps) * rb])

    if sparse:
        KV_STRIDE[0] = kv_images_paged(out, cfg, st, images, sparse)
    elif unit:
        KV_STRIDE[0] = kv_images(out, cfg, st, images, a.steps)
    for f in faults:
        inject(out, cfg, f, images, _)
    (out / "fault.txt").write_text(a.fault or "")
    # the d_qkv trace, from the command-level kernel (step-major, layer-minor calls); not
    # for a sparse call (no graph with a replaying d_qkv runs it, and the command-level
    # kernel's attend is the dense one or the tail-only unit's)
    kern = K.Kernel(emu, cfg, st, forced=forced) if not sparse else None
    real_qkv = kern.ops.qkv if kern is not None else None
    calls = [0]

    def traced(y, ly):
        s = calls[0] // cfg.L
        calls[0] += 1
        appends, frames, sig, qc = real_qkv(y, ly)
        w(f"tr_y_{s}_{ly}.f32", y, np.float32)
        w(f"tr_kc_{s}_{ly}.i8", [ap["k_new"] for ap in appends], np.int8)
        w(f"tr_vc_{s}_{ly}.i8", [ap["v_new"] for ap in appends], np.int8)
        w(f"tr_sv_{s}_{ly}.u16", [ap["sv_new"] for ap in appends], np.uint16)
        w(f"tr_qc_{s}_{ly}.i8", np.asarray(qc), np.int8)
        kk = [F.kappa_fixed(np.float32(fr[1])) for fr in frames]
        w(f"tr_kq_{s}_{ly}.u16", [k[0] for k in kk], np.uint16)
        w(f"tr_kf_{s}_{ly}.i8", [k[1] for k in kk], np.int8)
        return appends, frames, sig, qc

    if kern is not None:
        kern.ops.qkv = traced
        assert kern.call(sc) is None
    ref = K.reference(emu, st, sc, forced=forced)
    js = {"token": ref["token"], "token_fed": ref["token_fed"],
          "top2": [[list(map(int, ids)), [int(np.float32(v).view(np.uint32)) for v in vals]]
                   for ids, vals in ref["top2"]],
          "block_in": {f"{s}_{ly}": np.asarray(v, dtype=np.float32).view(np.uint32).tolist()
                       for (s, ly), v in ref["block_in"].items()},
          "taps": {f"{site}_{s}_{ly}": [np.asarray(c).astype(int).tolist(), int(z)]
                   for (site, s, ly), (c, z) in ref["taps"].items()},
          "kv": {f"{ly}_{j}": [[int(ref["hist"][ly]["sv_new"][n, j])]
                               + np.asarray(ref["hist"][ly]["k_new"][n, j]).astype(int).tolist()
                               + np.asarray(ref["hist"][ly]["v_new"][n, j]).astype(int).tolist()
                               for n in range(int(st["position"]), len(ref["hist"][ly]["sv_new"]))]
                 for ly in range(cfg.L) for j in range(cfg.N_KV)},
          "scalars": dims, "forced": forced, "manifest": MANIFESTS[a.config],
          "config": a.config.removesuffix("-unit").removesuffix("-sparse").removesuffix("-edge"),
          "reference": type(emu).__name__}
    if edge:        # the tie must be in this call, or the run does not exercise the rule
        tied = [s for s, (ids, vals) in enumerate(js["top2"]) if vals[0] == vals[1]]
        assert tied, "edge: no step of this call holds a logit tie"
        js["edge"] = {"tie_steps": tied, "sigma": np.asarray(t["sigma"]).ravel().tolist(),
                      "emb_m128": int((np.asarray(t["emb"]) == -128).sum())}
    (out / "ref.json").write_text(json.dumps(js))
    print(f"wrote {out}: {a.config} ({type(emu).__name__}), {a.steps} steps from position {sc.pos0}, tokens "
          f"{ref['token']}")
    return 0


# --------------------------------------------------------------- the attention path's bytes
def kv_images(out, cfg, st, images, steps):
    """The K/V ports ``img_kv_port{j}.bin`` and ``img_kvtab.bin`` (3.7: the descriptor
    templates and the held-beat seeds), all the kernel packer's bytes (``dk_pack.kv_ports``,
    ``pack_kv``, ``kv_img_stride``; contract 3.5), for tails with room for this call."""
    import dk_pack
    import dk_standin
    hist = dk_standin.words_from_state(st)   # [L, n, N_KV, 1 + 2 HD], as the stand-in packs
    cap = int(st["position"]) + steps
    ports, kv_bytes = dk_pack.kv_ports(hist, cfg, cap)
    for j in range(cfg.N_KV):
        (out / f"img_kv_port{j}.bin").write_bytes(ports[f"kv_{j}"])
    (out / "img_kvtab.bin").write_bytes(dk_pack.pack_kv(hist, cfg, cap, images["kvtab"])["kvtab"])
    stride = dk_pack.kv_img_stride(cfg, cap)
    with open(out / "dims.txt", "a") as f:
        f.write(f"KVSTRIDE {stride}\nKVBYTES {kv_bytes}\nUNIT 1\n")
    return stride


def kv_images_paged(out, cfg, st, images, sparse):
    """A sparse call's K/V ports and kvtab, the kernel packer's bytes (`dk_pack.pack_kv_paged`:
    each layer's prompt image of pages, centroids, sink and raw tail at ``l KV_IMG_STRIDE``;
    the paged descriptor templates). dims.txt gets where the raw tail is, for the host's
    read-back of the appends: ``TAILBASE`` (the tail's offset in a layer's image) and
    ``BOUNDARY`` (the position of its first token)."""
    import dk_pack
    import dk_standin
    hist = dk_standin.words_from_state(st)
    kv, kv_bytes = dk_pack.pack_kv_paged(hist, cfg, sparse["capacity"], sparse["tiers"],
                                         images["kvtab"])
    for j in range(cfg.N_KV):
        (out / f"img_kv_port{j}.bin").write_bytes(kv[f"kv_{j}"])
    (out / "img_kvtab.bin").write_bytes(kv["kvtab"])
    stride = kv_bytes // cfg.L
    imgs = [dk_pack.kv_image(hist[ly, :, j], cfg) for ly in range(cfg.L) for j in range(cfg.N_KV)]
    tb, bd = {im.tail_base for im in imgs}, {im.boundary for im in imgs}
    assert len(tb) == 1 and bd == {sparse["boundary"]}, (tb, bd)
    with open(out / "dims.txt", "a") as f:
        f.write(f"KVSTRIDE {stride}\nKVBYTES {kv_bytes}\nUNIT 1\nTAILBASE {tb.pop()}\n"
                f"BOUNDARY {sparse['boundary']}\n")
    # the call this run declares (the kernel study's the kernel study's question log, F24: its emulator refuses a
    # run directory whose call.json is not its own call)
    (out / "call.json").write_text(json.dumps(
        {"n_prompt": sparse["n_prompt"], "boundary": sparse["boundary"],
         "tiers": sparse["tiers"], "capacity": sparse["capacity"], "kv_bytes": kv_bytes,
         "mode_sparse": 1, "attn_dense": 0}, indent=1) + "\n")
    return stride


KV_STRIDE = [0]   # the call's KV_IMG_STRIDE, set in main


# --------------------------------------------------------------------- injected errors
# one per unit class, each on the input bytes or scalars a real unit checks; the expected
# record (dk_graph's fault) is in sim/check_fault.py
FAULTS = {
    "scalars": "attn_frames one short: status 1 before any command, DRAIN, END",
    "kv_cap": "kv_cap one position short of the call: status 1 (the same path)",
    "e_rd": "forced token VOCAB at step 1: e_rd refuses its EMBED (7)",
    "d_norm": "layer 1's attention gain channel 0 = +inf: d_norm's result non-finite (3)",
    "lin4": "the magic of layer 1's first o row on port 0 broken: lin4 RUN (2)",
    "kv_app": "kv_desc[1, 1] tail_base + 16 (not beat aligned): kv_app[1] APPEND (2)",
    "attn_rmux": "attn_rmux's kv_bytes = one layer's image: layer 1's reads refused (9)",
    "kv_bytes": "the kv_bytes scalar = one layer's image (two errors: layer 1's appends are "
                "refused, 5 at kv_app, and its reads, 9 at attn_rmux)",
    "attn": "kv_desc[1, 0] tier 0 key bits 3 (not a width): the unit refuses, d_anorm (6)",
}


def inject(out, cfg, fault, images, index):
    def patch(name, at, data):
        p = out / name
        b = bytearray(p.read_bytes())
        b[at:at + len(data)] = data
        p.write_bytes(bytes(b))
    ent = lambda ly, j: (ly * cfg.N_KV + j) * cfg.KVTAB_STRIDE   # noqa: E731
    with open(out / "dims.txt", "a") as f:
        if fault == "scalars":
            f.write("AF_DELTA -1\n")
        elif fault == "kv_cap":
            f.write("KVCAP_DELTA -1\n")
        elif fault == "attn_rmux":
            f.write(f"KVB_RMUX {KV_STRIDE[0]}\n")
        elif fault == "kv_bytes":
            f.write(f"KVB {KV_STRIDE[0]}\n")
    if fault == "d_norm":
        patch("img_gains.bin", 4 * (2 * 1) * cfg.D_MODEL, np.float32(np.inf).tobytes())
    elif fault == "lin4":
        k, off = index[("o", 1, 0)]
        b = (out / f"img_w_port{k}.bin").read_bytes()[off + 10:off + 12]   # [95:80] magic
        patch(f"img_w_port{k}.bin", off + 10, bytes([b[0] ^ 0xFF, b[1] ^ 0xFF]))
    elif fault == "kv_app":
        o = ent(1, 1) + 20
        tb = int.from_bytes((out / "img_kvtab.bin").read_bytes()[o:o + 4], "little") + 16
        patch("img_kvtab.bin", o, tb.to_bytes(4, "little"))
    elif fault == "attn":
        patch("img_kvtab.bin", ent(1, 0) + 36, bytes([3]))


if __name__ == "__main__":
    raise SystemExit(main())
