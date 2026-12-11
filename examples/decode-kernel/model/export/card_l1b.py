"""The host side of the first 1B card calls (the kernel's l1b point, P = 22, 32 HBM masters):
the packed export, the calls' buffers and scalars, and their reference run directories.

``python model/card_l1b.py runs --out DIR``
    reference runs from the GPU carrier (model/dk_fast_sparse.py, bit-exact to the kernel's
    NumPy emulator on its own checks): ``dense16`` (a 16-token WikiText-2 prompt, 8 steps, the
    unit's dense call on the tail-only image; manifest ``system_l1b_unit.toml``) and
    ``sparse2k`` (2,048 tokens, B70, 8 steps; ``system_l1b_sparse.toml``). Each is a
    ``system-run`` directory with the manifest's probes for every step and layer, its prompt
    state, and (sparse) its ``call.json``.
``python model/card_l1b.py images --runs DIR --out DIR``
    ``common/``: the 22 weight ports; ``sba.bin`` (the buffer up to kvtab's end: the
    embedding in the kernel's int8 rows and the gains at their regions, kvtab's scales);
    ``sbb_rope.bin`` (the whole rotary table, row ``p`` position ``p``: not uploaded as it
    is); ``calls/<name>/``: per call the K/V port buffers with the prompt, ``kvtab.bin``,
    ``tokin.bin`` (patches of ``sba``'s regions) and ``rope.bin`` (the table's rows ``pos0``
    to ``pos0 + n_steps - 1``, written at ``sbb`` offset 0: kernel contract 3.4, row = step;
    ``r_rd`` reads row ``step``), ``call.json`` (the kernel's scalars, ``sbb_bytes`` the size of
    ``sbb`` for the call): ``dense16`` and ``sparse2k`` (the reference runs' prompts), and
    ``sparse4k`` and ``sparse16k`` (WikiText-2 prompts, kvtab for B70 and for B140);
    ``MANIFEST.json``: every file's bytes, sha256, kernel argument, offset and region inside
    it, and HBM channel (``dk_pack.hbm_map``, ``dk_pack.small_regions``).
``python model/card_l1b.py manifest --out DIR``
    an images directory's per-call ``rope.bin`` from ``common/sbb_rope.bin`` and each
    ``call.json``, then its ``MANIFEST.json`` again (no GPU, no repacking).

Environment ``agentsparse`` (torch with CUDA, the framework for the run directories).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from dk_data import DATA  # noqa: E402
import dk_fast_sparse as FS  # noqa: E402
import dk_l1b  # noqa: E402

import dk_config as C  # noqa: E402
import dk_fp as F  # noqa: E402
import dk_pack  # noqa: E402

#: the kernel study's commit the images were packed at (its model files are this snapshot's model/)
KERNEL_COMMIT = "f23f9b9c845f11d140c875b56e08a4ea4dd0bdbd"
TENSORS = DATA / "export_cal" / "tensors_l1b_hq.npz"  # + hq_f (HADQ)
TOKENS = DATA / "eval" / "tokens_w2_8x2048.npy"
B70, B140 = dk_pack.BUDGETS["B70"], dk_pack.BUDGETS["B140"]
STEPS = 8
E = 2                                       # attention engines at the first l1b link
REC_BYTES = {0: 32, 1: 139_296, 2: 405_568}  # contract 3.8, a step's record at l1b
PROBE = 2


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def fast(device="cuda"):
    t = dk_l1b.load_tensors(TENSORS)
    import dk_fast as FA

    return t, FA.Fast(t, C.get("l1b"), device=device, hadamard=True, rsqrt_cpu=F.rsqrt)


def history(dec: FS.Decoder, n: int) -> np.ndarray:
    """``[L, n, N_KV, 1 + 2 HD]`` words ``[sv, k, v]`` of the decoder's cache."""
    out = []
    for ly in range(dec.L):
        k, v, sv = dec.codes(ly, n)
        out.append(np.concatenate([sv[..., None], k, v], axis=-1))
    return np.stack(out).astype(np.int64)


def top2(logits: np.ndarray) -> tuple[list[int], list[float]]:
    t = FS.pick(logits)
    rest = np.delete(np.arange(len(logits)), t)
    s = int(rest[FS.pick(logits[rest])])
    return [t, s], [float(logits[t]), float(logits[s])]


def make_run(name: str, f, toks: list[int], sparse: dict | None, manifest: str, out: Path):
    """The prompt's dense prefill, then STEPS decode rows fed the emulator's own tokens."""
    from agentsparse.bridge.system import manifest as mf
    from agentsparse.bridge.system import rundir

    m = mf.load(dk_l1b.KROOT / manifest)
    cfg = C.get("l1b")
    n = len(toks)
    cap = sparse["capacity"] if sparse else n + STEPS
    dec = FS.Decoder(f, n_prompt=n, tiers=sparse["tiers"] if sparse else B70, capacity=cap,
                     tail_only=sparse is None)
    o = dec.prefill(toks)
    tok = FS.pick(o["logits"])
    hist = history(dec, n)
    state = {"history.k_new": hist[..., 1:1 + cfg.HEAD_DIM].astype(np.int8),
             "history.v_new": hist[..., 1 + cfg.HEAD_DIM:].astype(np.int8),
             "history.sv_new": hist[..., 0].astype(np.uint16),
             "token": np.int64(tok), "position": np.int64(n)}
    out.mkdir(parents=True, exist_ok=True)
    sf = out / "prompt_state.npz"
    rundir.write_prompt_state(sf, state)
    req = [p for p in m.probes if not p.optional]
    arr = {p.name: np.zeros(m.array_shape(p, STEPS), dtype=p.dtype) for p in req}
    fed = tok
    for s in range(STEPS):
        r = dec.step(fed, keep=True)
        arr["block_in"][s] = r["block_in"]
        p = dec.n - 1
        for ly in range(cfg.L):
            k, v, sv = (x[p] for x in dec.codes(ly))
            arr["k_new"][s, ly], arr["v_new"][s, ly], arr["sv_new"][s, ly] = k, v, sv
        ids, vals = top2(r["logits"])
        arr["token"][s], arr["token_fed"][s] = ids[0], fed
        arr["top2_ids"][s], arr["top2_values"][s] = ids, vals
        fed = ids[0]
    guards = {}
    for g in m.guards:
        hp = next(p for p in m.histories() if p.region == g.region)
        guards[g.region] = np.asarray(state[m.history_key(hp)]).copy()
    run = rundir.write(out / "emu", m, executor="emulator", steps=STEPS, probes=arr,
                       prompt_state=sf, guards_after=guards,
                       kernel={"name": "dk-export dk_fast_sparse (GPU carrier of the kernel's "
                                       "DkEmulatorUnit)",
                               "sha256": sha256(HERE / "dk_fast_sparse.py")},
                       prompt_source=f"WikiText-2 evaluation tokens ({TOKENS.name})",
                       workload=f"card_l1b/{name}")
    call = {"n_prompt": n, "boundary": dec.boundary, "capacity": cap, "n_steps": STEPS,
            "tiers": [list(t) for t in sparse["tiers"]] if sparse else None,
            "mode_sparse": int(sparse is not None), "attn_dense": int(sparse is None)}
    (out / "emu" / "call.json").write_text(json.dumps(call, indent=1) + "\n")
    np.save(out / "prompt_tokens.npy", np.asarray(toks, dtype=np.int32))
    return run, hist, tok, [int(x) for x in arr["token_fed"]]


def runs(a) -> int:
    t, f = fast()
    w = np.load(TOKENS)
    sel = {"dense16": ([int(x) for x in w[0, :16]], None, "system_l1b_unit.toml"),
           "sparse2k": ([int(x) for x in w[1, :2048]],
                        {"n_prompt": 2048, "tiers": B70, "capacity": 2112},
                        "system_l1b_sparse.toml")}
    for name, (toks, sp, man) in sel.items():
        make_run(name, f, toks, sp, man, a.out / name)
        print(f"{name}: {len(toks)} prompt tokens, {STEPS} steps -> {a.out / name / 'emu'}",
              flush=True)
    return 0


def scalars(cfg, n: int, tok0: int, cap: int, kv_bytes: int, sparse: bool) -> dict:
    """The kernel's call scalars (contract 2.1) for a call of STEPS steps at probe PROBE."""
    sc = {"n_steps": STEPS, "pos0": n, "tok0": tok0, "mode": int(sparse), "probe": PROBE,
          "eos": 0, "attn_frames": STEPS * cfg.L * cfg.N_KV // E, "attn_dense": int(not sparse),
          "kv_bytes": kv_bytes, "kv_cap": cap}
    for e in range(4):
        sc[f"attn_opnd_base{e}"] = 0
        sc[f"attn_opnd_bytes{e}"] = (1 << 31) if e == 1 else 0
    for e in range(E):
        sc[f"rmux_eng{e}"] = e
    sc["dump_bytes"] = REC_BYTES[PROBE] * STEPS
    return sc


def write_files(d: Path, files: dict[str, bytes]) -> None:
    d.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        (d / name).write_bytes(data)


def rope_rows(table: bytes, cfg, pos0: int, n_steps: int) -> bytes:
    """A call's rope region (kernel contract 3.4 at 2026-11-28, row = step; the kernel's
    ``dk_pack.rope_rows``, after this study's pin): rows ``pos0`` to ``pos0 + n_steps - 1``
    of the whole table, for ``sbb`` offset 0."""
    rb = cfg.HEAD_DIM * 4
    assert len(table) == cfg.MAX_POS * rb and pos0 >= 0 and pos0 + n_steps <= cfg.MAX_POS
    return table[pos0 * rb:(pos0 + n_steps) * rb]


def manifest(a) -> int:
    """Every call's ``rope.bin`` from the common table and its ``call.json``, then
    ``MANIFEST.json`` (module docstring)."""
    cfg = C.get("l1b")
    table = (a.out / "common" / "sbb_rope.bin").read_bytes()
    for cj in sorted((a.out / "calls").glob("*/call.json")):
        sc = json.loads(cj.read_text())
        (cj.parent / "rope.bin").write_bytes(rope_rows(table, cfg, sc["pos0"], sc["n_steps"]))
    write_manifest(a.out, cfg)
    return 0


def write_manifest(out: Path, cfg) -> None:
    """``MANIFEST.json``: every file's bytes, sha256, kernel argument, offset and region, and
    HBM channel. A region file goes to its buffer at the region's base; ``common/sbb_rope.bin``
    is the whole table and goes nowhere as it is (argument null): a call uploads its own
    ``rope.bin``."""
    reg = dk_pack.small_regions(cfg, n_steps=0)
    hbm = dk_pack.hbm_map(cfg)
    man = {"config": "l1b", "P": cfg.P, "kernel_commit": KERNEL_COMMIT, "tensors_sha256": sha256(TENSORS),
        "rope": "row = step (kernel contract 3.4): each call writes its calls/<name>/rope.bin "
                "(the table's rows pos0 .. pos0 + n_steps - 1) at sbb offset 0; "
                "common/sbb_rope.bin is the whole table (row p = position p), not uploaded as is",
        "files": []}
    for p in sorted(out.rglob("*")):
        if p.is_dir() or p.name == "MANIFEST.json":
            continue
        stem = p.stem
        region = {"kvtab": "kvtab", "kvtab_B140": "kvtab", "kvtab_B70": "kvtab", "tokin": "tokin",
                  "rope": "rope"}.get(stem)
        if region:                                   # a region of sba or sbb
            arg, off = reg[region]["buffer"], reg[region]["base"]
        elif stem in ("call", "sbb_rope"):           # scalars; the whole table (a source)
            arg, off = None, None
            region = "rope_table" if stem == "sbb_rope" else None
        else:
            arg, off = stem, 0
        man["files"].append({"path": str(p.relative_to(out)), "bytes": p.stat().st_size,
                             "sha256": sha256(p), "argument": arg, "offset": off,
                             "region": region,
                             "hbm": f"HBM[{hbm[arg]}]" if arg in hbm else None})
    man["total_bytes"] = sum(x["bytes"] for x in man["files"])
    (out / "MANIFEST.json").write_text(json.dumps(man, indent=1) + "\n")
    print(f"{len(man['files'])} files, {man['total_bytes']} bytes -> {out}", flush=True)


def images(a) -> int:
    cfg = C.get("l1b")
    assert cfg.P == 22
    t, f = fast()
    imgs, _ = dk_pack.pack(t, cfg)
    reg = dk_pack.small_regions(cfg, n_steps=0)
    common = {f"w_{k}.bin": imgs[f"w_port{k}"] for k in range(cfg.P)}
    # sba: the embedding and the gains at their regions (tokin and kvtab are a call's)
    sba = bytearray(reg["kvtab"]["base"] + reg["kvtab"]["bytes"])
    for name, key in (("emb", "emb"), ("gains", "gains"), ("kvtab", "kvtab")):
        b = reg[name]["base"]
        sba[b:b + len(imgs[key])] = imgs[key]          # kvtab: the scales; a call patches it
    common["sba.bin"] = bytes(sba)
    # sbb: the whole rope table, the source of each call's rope.bin (stat and dump: the
    # call's, written by the kernel)
    common["sbb_rope.bin"] = imgs["rope"]
    write_files(a.out / "common", common)
    calls = {}
    # the reference runs' prompts
    for name, sparse in (("dense16", None), ("sparse2k", B70)):
        st = np.load(a.runs / name / "prompt_state.npz")
        hist = np.concatenate([st["history.sv_new"][..., None].astype(np.int64),
                               st["history.k_new"].astype(np.int64),
                               st["history.v_new"].astype(np.int64)], axis=-1)
        from agentsparse.bridge.system import rundir

        fed = [int(x) for x in rundir.open_run(a.runs / name / "emu").probe("token_fed")]
        calls[name] = (hist, int(st["token"]), sparse, fed)
    # longer prompts (WikiText-2), their prompt K/V from the GPU carrier's dense prefill
    w = np.load(TOKENS).reshape(-1)
    for name, n in (("sparse4k", 4096), ("sparse16k", 16384)):
        toks = [int(x) for x in w[:n]]
        dec = FS.Decoder(f, n_prompt=n, tiers=B70, capacity=n + STEPS)
        o = dec.prefill(toks)
        calls[name] = (history(dec, n), FS.pick(o["logits"]), B70, None)
        del dec
        torch.cuda.empty_cache()
    for name, (hist, tok0, sparse, fed) in calls.items():
        n = hist.shape[1]
        if name == "sparse2k":
            cap = 2112                       # the reference call's (DkEmulatorSparseL1b)
        else:
            cap = n + STEPS
        files = {}
        if sparse is None:
            ports, kv_bytes = dk_pack.kv_ports(hist, cfg, cap)
            tab = dk_pack.pack_kv(hist, cfg, cap, imgs["kvtab"])["kvtab"]
            files["kvtab.bin"] = tab
        else:
            ports, kv_bytes = dk_pack.pack_kv_paged(hist, cfg, cap, B70, imgs["kvtab"])
            files["kvtab.bin"] = ports.pop("kvtab")
            p140, _ = dk_pack.pack_kv_paged(hist, cfg, cap, B140, imgs["kvtab"])
            files["kvtab_B140.bin"] = p140["kvtab"]
        files.update({f"{k}.bin": v for k, v in ports.items()})
        forced = np.asarray(fed if fed else [tok0] * STEPS, dtype="<i4")
        files["tokin.bin"] = forced.tobytes()          # sba region tokin (a patch)
        files["rope.bin"] = rope_rows(imgs["rope"], cfg, n, STEPS)   # sbb region rope, row = step
        sc = scalars(cfg, n, tok0, cap, kv_bytes, sparse is not None)
        for i, w in enumerate(dk_pack.hq_f_scalars(t["hq_f"])):   # HADQ: F per layer
            sc[f"hq_f{i}"] = w
        sc["tiers"] = [list(x) for x in sparse] if sparse else None
        sc["boundary"] = dk_pack.sparse_boundary(n) if sparse else 0
        r = dk_pack.small_regions(cfg, n_steps=STEPS, probe=PROBE)
        sc["sbb_bytes"] = r["dump"]["base"] + r["dump"]["bytes"]  # rope, stat, this call's dump
        files["call.json"] = (json.dumps(sc, indent=1) + "\n").encode()
        write_files(a.out / "calls" / name, files)
        print(f"{name}: {n} prompt tokens, kv_bytes {kv_bytes}, {len(files)} files", flush=True)
    write_manifest(a.out, cfg)
    return 0


#: the long-context card calls (2026-11-28): name -> (kind, prompt length,
#: budget). The prompts are the WikiText-2 evaluation tokens the images of sparse4k / sparse16k
#: already use (the flat token file's first n), and sparse2k's (row 1) for the 2k pair, so each
#: dense call is its sparse partner's prompt.
LC_CALLS = {"sparse4k": ("sparse", 4096, "B70"), "sparse16k": ("sparse", 16384, "B70"),
            "sparse4k_B140": ("sparse", 4096, "B140"), "sparse16k_B140": ("sparse", 16384, "B140"),
            "dense2k": ("dense", 2048, None), "dense4k": ("dense", 4096, None),
            "dense16k": ("dense", 16384, None)}


def lc_tokens(n: int) -> list[int]:
    w = np.load(TOKENS)
    return [int(x) for x in (w[1, :2048] if n == 2048 else w.reshape(-1)[:n])]


def lc(a) -> int:
    """Reference runs (and, for the dense calls, the call's images) of the long-context card
    calls: runs/<name>/emu from the GPU carrier, 8 steps, probe 2. A sparse call's images exist
    already (``images``: calls/sparse4k, sparse16k, with kvtab.bin at B70 and kvtab_B140.bin):
    its B140 twin is a reference only (the card call takes --kvtab kvtab_B140.bin). A dense
    call is new: its images go to calls/<name>/ (tail-only, as dense16) and MANIFEST.json is
    written again (the existing calls' files unchanged). Existing directories are refused."""
    cfg = C.get("l1b")
    t, f = fast()
    imgs = None
    for name in a.calls:
        kind, n, bud = LC_CALLS[name]
        rd = a.out / "runs" / name
        if rd.exists():
            raise SystemExit(f"{rd} exists: not rewritten")
        toks = lc_tokens(n)
        cap = n + STEPS
        sp = {"n_prompt": n, "tiers": dk_pack.BUDGETS[bud], "capacity": cap} if kind == "sparse" else None
        # a sparse call's own manifest (lc/: the kernel's, bound to this prompt length and
        # budget, F24); a dense call: the unit manifest (tail-only, not bound to a length)
        man = (HERE.parent / "lc" / f"system_l1b_{name}.toml") if sp else "system_l1b_unit.toml"
        _, hist, tok, fed = make_run(name, f, toks, sp, man, rd)
        print(f"{name}: {n} prompt tokens, {bud or 'dense'}, {STEPS} steps -> {rd / 'emu'}", flush=True)
        torch.cuda.empty_cache()
        if kind == "dense":
            cd = a.out / "images" / "calls" / name
            if cd.exists():
                raise SystemExit(f"{cd} exists: not rewritten")
            if imgs is None:
                imgs, _ = dk_pack.pack(t, cfg)
            ports, kv_bytes = dk_pack.kv_ports(hist, cfg, cap)
            files = {"kvtab.bin": dk_pack.pack_kv(hist, cfg, cap, imgs["kvtab"])["kvtab"]}
            files.update({f"{k}.bin": v for k, v in ports.items()})
            files["tokin.bin"] = np.asarray([tok] * STEPS, dtype="<i4").tobytes()
            files["rope.bin"] = rope_rows(imgs["rope"], cfg, n, STEPS)
            sc = scalars(cfg, n, tok, cap, kv_bytes, False)
            for i, w in enumerate(dk_pack.hq_f_scalars(t["hq_f"])):
                sc[f"hq_f{i}"] = w
            sc["tiers"], sc["boundary"] = None, 0
            r = dk_pack.small_regions(cfg, n_steps=STEPS, probe=PROBE)
            sc["sbb_bytes"] = r["dump"]["base"] + r["dump"]["bytes"]
            files["call.json"] = (json.dumps(sc, indent=1) + "\n").encode()
            write_files(cd, files)
            print(f"{name}: images, kv_bytes {kv_bytes}, {len(files)} files", flush=True)
    write_manifest(a.out / "images", cfg)
    return 0


#: the broadened card evidence (2026-11-29): name -> (kind, prompt, budget,
#: steps, probe). Prompts: "w0_16" sparse/dense16's (row 0, 16 tokens), "w1_2048" sparse2k's,
#: "flat:<offset>:<n>" the flat WikiText-2 evaluation tokens from offset, "lc64k" four 16k
#: long-context items' ids (lc/items/niah_16384.jsonl, items 0-3) then the flat WikiText-2
#: tokens, cut to 65,528 (the rotary table's 65,536 less 8 steps): a constructed prompt for
#: the rate and the bits, not a natural text.
LC2_CALLS = {
    "dense16_256": ("dense", "w0_16", None, 256, 2),
    "sparse2k_256": ("sparse", "w1_2048", "B70", 256, 2),
    "sparse16k_256": ("sparse", "flat:0:16384", "B70", 256, 2),
    "dense16_2048": ("dense", "w0_16", None, 2048, 0),
    "sparse2k_2048": ("sparse", "w1_2048", "B70", 2048, 0),
    "sparse16k_2048": ("sparse", "flat:0:16384", "B70", 2048, 0),
    **{f"sparse4k_o{k}": ("sparse", f"flat:{1536 * k}:4096", "B70", 32, 2) for k in range(8)},
    **{f"dense4k_o{k}": ("dense", f"flat:{1536 * k}:4096", None, 32, 2) for k in range(8)},
    "sparse64k": ("sparse", "lc64k", "B70", 8, 2),
    "sparse64k_B140": ("sparse", "lc64k", "B140", 8, 2),
    "dense64k": ("dense", "lc64k", None, 8, 2),
    # short contexts: two generations of 1,024 steps from 164 and from 615 prompt tokens, and
    # the steady state near 200, 512, 1,024 tokens of context
    "dense164_1024": ("dense", "flat:0:164", None, 1024, 0),
    "dense615_1024": ("dense", "flat:0:615", None, 1024, 0),
    **{f"dense{n}": ("dense", f"flat:0:{n}", None, 8, 2) for n in (200, 512, 1024)},
    **{f"sparse{n}": ("sparse", f"flat:0:{n}", "B70", 8, 2) for n in (200, 512, 1024)},
}


def lc2_tokens(spec: str) -> list[int]:
    w = np.load(TOKENS)
    if spec == "w0_16":
        return [int(x) for x in w[0, :16]]
    if spec == "w1_2048":
        return [int(x) for x in w[1, :2048]]
    if spec.startswith("flat:"):
        _, off, n = spec.split(":")
        return [int(x) for x in w.reshape(-1)[int(off):int(off) + int(n)]]
    if spec == "lc64k":
        items = [json.loads(ln) for ln in (DATA / "lc" / "items"
                                           / "niah_16384.jsonl").read_text().splitlines()[:4]]
        ids = [i for it in items for i in it["ids"]] + [int(x) for x in w.reshape(-1)]
        return ids[:65528]
    raise ValueError(spec)


def lc2(a) -> int:
    """Reference runs and images of the broadened card calls (LC2_CALLS): for every call the
    GPU carrier's reference run (runs/<name>/emu, the call's steps) and its images
    (images/calls/<name>/: K/V ports packed with room for the call's steps, kvtab at B70 with
    kvtab_B140.bin beside for a sparse call, tokin, rope rows, call.json at the call's steps
    and probe level); MANIFEST.json written again. Existing directories are refused."""
    global STEPS, PROBE
    cfg = C.get("l1b")
    t, f = fast()
    imgs = None
    for name in a.calls:
        kind, spec, bud, steps, probe = LC2_CALLS[name]
        rd, cd = a.out / "runs" / name, a.out / "images" / "calls" / name
        for d in (rd, cd):
            if d.exists():
                raise SystemExit(f"{d} exists: not rewritten")
        STEPS, PROBE = steps, probe
        toks = lc2_tokens(spec)
        n = len(toks)
        cap = n + steps
        tiers = dk_pack.BUDGETS[bud] if bud else None
        sp = {"n_prompt": n, "tiers": tiers, "capacity": cap} if kind == "sparse" else None
        man = "system_l1b_sparse.toml" if sp else "system_l1b_unit.toml"
        _, hist, tok, fed = make_run(name, f, toks, sp, man, rd)
        torch.cuda.empty_cache()
        if imgs is None:
            imgs, _ = dk_pack.pack(t, cfg)
        files = {}
        if sp is None:
            ports, kv_bytes = dk_pack.kv_ports(hist, cfg, cap)
            files["kvtab.bin"] = dk_pack.pack_kv(hist, cfg, cap, imgs["kvtab"])["kvtab"]
        else:
            ports, kv_bytes = dk_pack.pack_kv_paged(hist, cfg, cap, dk_pack.BUDGETS["B70"], imgs["kvtab"])
            k70 = ports.pop("kvtab")
            p140, _ = dk_pack.pack_kv_paged(hist, cfg, cap, dk_pack.BUDGETS["B140"], imgs["kvtab"])
            files["kvtab.bin"], files["kvtab_B140.bin"] = k70, p140["kvtab"]
            if bud == "B140":              # the call's own budget as its kvtab.bin
                files["kvtab.bin"], files["kvtab_B70.bin"] = p140["kvtab"], k70
                del files["kvtab_B140.bin"]
        files.update({f"{k}.bin": v for k, v in ports.items()})
        files["tokin.bin"] = np.asarray([tok] * steps, dtype="<i4").tobytes()
        files["rope.bin"] = rope_rows(imgs["rope"], cfg, n, steps)
        sc = scalars(cfg, n, tok, cap, kv_bytes, sp is not None)
        for i, w in enumerate(dk_pack.hq_f_scalars(t["hq_f"])):
            sc[f"hq_f{i}"] = w
        sc["tiers"] = [list(x) for x in tiers] if tiers else None
        sc["boundary"] = dk_pack.sparse_boundary(n) if sp else 0
        r = dk_pack.small_regions(cfg, n_steps=steps, probe=probe)
        sc["sbb_bytes"] = r["dump"]["base"] + r["dump"]["bytes"]
        files["call.json"] = (json.dumps(sc, indent=1) + "\n").encode()
        write_files(cd, files)
        print(f"{name}: {n} prompt tokens, {bud or 'dense'}, {steps} steps, probe {probe}, "
              f"kv_bytes {kv_bytes} -> {rd / 'emu'}, {cd}", flush=True)
        del hist
    write_manifest(a.out / "images", cfg)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("runs")
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("images")
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("lc")
    p.add_argument("--out", type=Path, required=True, help="the card set (runs/, images/)")
    p.add_argument("calls", nargs="+", choices=sorted(LC_CALLS))
    p = sub.add_parser("lc2")
    p.add_argument("--out", type=Path, required=True, help="the card set (runs/, images/)")
    p.add_argument("calls", nargs="+", choices=sorted(LC2_CALLS))
    p = sub.add_parser("manifest")
    p.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    return {"runs": runs, "images": images, "manifest": manifest, "lc": lc, "lc2": lc2}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
