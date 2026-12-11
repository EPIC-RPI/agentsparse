"""Write the run directories of R1's system checks (outputs under
``<out>/runs/`` (``dk_run.OUT``: ``$DK_OUT``, else ``r1/`` in the study's build
directory), never in a tool repository).

``python model/dk_make_runs.py toya  [--seeds 1-4] [--steps 256]``
    per seed: the prompt state (dk_emu's prefill, checked equal to K0's), a run of the
    fixture's K0, a run of dk_emu at toy-A (the pair must be byte-equal) and a run of the
    fixture's stand-in K1 (checked against dk_emu under ``system.toml``);
``python model/dk_make_runs.py toyb  [--seeds 1-8] [--steps 256] [--a4]``
    per seed: the prompt state and a clean run of the stand-in kernel;
``python model/dk_make_runs.py toyd  [--seeds 1-8] [--steps 64]``
    per seed: the prompt state and a clean run of the stand-in kernel at toy-D;
``python model/dk_make_runs.py toyd-sparse [--seeds 1] [--steps 16]``
    per seed: the prompt state of a 1,610-token prompt (the dense prefill of
    ``DkEmulatorSparse``, the call of ``system_toyD_sparse.toml``) and a run of that emulator
    decoding on its own (executor ``emulator``; no kernel with the unit exists yet), plus
    the call's K/V port buffers and kvtab from ``dk_pack.pack_kv_paged`` (``host/``);
``python model/dk_make_runs.py edge [--seeds 1-2] [--steps 32]``
    the kernel's edge point (``dk_emu.edge_tensors``): per seed a stand-in run at toy-B
    (``system_toyB_edge.toml``: the stand-in kernel on the packed edge tensors) and an
    emulator run at toy-D with the unit's arithmetic (``system_toyD_unit_edge.toml``);
``python model/dk_make_runs.py check-call RUN [RUN ...]``
    the guard of the kernel study's question log, F24, before ``asp bridge system check system_toyD_sparse.toml RUN``:
    each run's declared sparse call (``call.json``) and prompt position must be
    ``DkEmulatorSparse``'s (the framework cannot pass them to the emulator);
``python model/dk_make_runs.py defects [--seed 1] [--steps 32] [--toyd]``
    one stand-in run per planted defect (names in :data:`DEFECTS`, :data:`DEFECTS_D`).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import dk_pack
import dk_run as R
import dk_standin as S

RUNS = R.OUT / "runs"


def seeds(spec: str) -> list[int]:
    a, _, b = spec.partition("-")
    return list(range(int(a), int(b or a) + 1))


def toya(args) -> None:
    m = R.manifest("system.toml")
    dk, k0 = R.emulator(m), R.fixture_k0_class()(m)
    k1 = R.fixture_k1_module().TinyDecK1(m)
    for sd in seeds(args.seeds):
        d = RUNS / "toyA" / f"seed{sd}"
        toks = R.prompt_tokens(sd, dk.cfg.VOCAB)
        st, st0 = dk.prefill(toks), k0.prefill(toks)
        same = all(np.array_equal(st[k], st0[k]) and st[k].dtype == st0[k].dtype for k in st)
        if not same:
            raise SystemExit(f"seed {sd}: dk_emu's prefill differs from K0's")
        sf = R.write_state(d / "prompt_state.npz", st)
        R.emulator_run(dk, m, sf, args.steps, d / "dk", kernel="dk_emu toy-A")
        R.emulator_run(k0, m, sf, args.steps, d / "k0", kernel="tinydec K0 (fixture)",
                       kernel_file=R.fixture_dir() / "model" / "tinydec_emu.py")
        R.emulator_run(k1, m, sf, args.steps, d / "k1", kernel="tinydec K1 (fixture)",
                       kernel_file=R.fixture_dir() / "kernel_k1.py")
        print(f"toy-A seed {sd}: {len(toks)} prompt tokens -> {d}")


def _setup(a4: bool, toyd: bool = False):
    m = R.manifest("system_toyD.toml" if toyd else
                   "system_toyB_a4.toml" if a4 else "system_toyB.toml")
    dk = R.emulator(m)
    images, index = dk_pack.pack(dk.t, dk.cfg)
    return m, dk, images, index


def toyb(args) -> None:
    toyd = getattr(args, "toyd", False)
    m, dk, images, _ = _setup(args.a4, toyd)
    tag = "toyD" if toyd else "toyB_a4" if args.a4 else "toyB"
    for sd in seeds(args.seeds):
        d = RUNS / tag / f"seed{sd}"
        toks = R.prompt_tokens(sd, dk.cfg.VOCAB)
        sf = R.write_state(d / "prompt_state.npz", dk.prefill(toks))
        S.write_run(images, dk.cfg, dk.bits, m, sf, args.steps, d / "si")
        print(f"{tag} seed {sd}: {len(toks)} prompt tokens, {args.steps} steps -> {d / 'si'}")


def lane_pick(dk, matrix: str, layer: int, row: int) -> tuple[int, int, int]:
    """The first row from ``row`` with two adjacent lanes holding different codes."""
    w = dk.t[f"w_{matrix}{layer}"]
    for r in range(row, len(w)):
        for a in range(0, w.shape[1] - 1, 2):
            if w[r, a] != w[r, a + 1]:
                return r, a, a + 1
    raise ValueError("no row with two different lanes")


#: name -> (what is planted, where the check must fail: (step, layer) or a judgment)
DEFECTS = {
    "lane_swap": "qkv of layer 1: two code lanes of one row swapped in the image",
    "round_trunc": "down_in_quant from step 3 at layer 1: truncation instead of rne",
    "round_half_away": "down_in_quant from step 3 at layer 1: half away instead of half even",
    "round_half_away_k": "k_quant at every step and layer: half away instead of half even",
    "half_away_model": "half away at down_in_quant (step 3, layer 1), rule vectors computed "
                       "from the declared rule and declared so (model)",
    "half_away_model_as_datapath": "half away at down_in_quant (step 3, layer 1), rule "
                                   "vectors computed from the declared rule but declared "
                                   "datapath (what the check cannot see)",
    "acc30": "block accumulators wrapped to 30 bits, head exact (the review's defect)",
    "drop_append": "the K/V append of step 5, layer 0 not written",
    "rope_shift": "rotary position + 1 from step 7",
    "corrupt_prompt": "one byte of the prompt's K/V region overwritten",
    "forced": "forced-token mode (teacher forcing), declared in run.json (forced_tokens)",
    "forced_undeclared": "forced-token mode, not declared in run.json",
    "no_had": "the online Hadamard before down_in_quant left out (A2)",
    "had_reverse": "the Hadamard's butterfly stages in reverse order, n/2 first (A2)",
}


#: toy-D's defects (a review)
DEFECTS_D = {
    "acc30": "block accumulators wrapped to 30 bits, head exact (passed at toy-B)",
    "acc34": "block accumulators wrapped to 34 bits, head exact",
    "acc35": "block accumulators wrapped to 35 bits, head exact",
    "acc36": "block accumulators wrapped to 36 bits, head exact",
    "acc30_head": "every accumulator, the head's included, wrapped to 30 bits",
    "pad_leak": "from step 2 at layer 1, o's padding row leaks into gu's row stream",
    "signmag_values": "raw-page value bytes in sign-magnitude, not two's complement",
    "sv_beat_not_held": "no held sv beat: each beat holds only its own token",
    "had_reverse": "the Hadamard's butterfly stages in reverse order, n/2 first (A2)",
}


def defects_d(args) -> None:
    m, dk, images, _ = _setup(False, True)
    d0 = RUNS / "toyD_defects" / f"seed{args.seed}"
    sf = R.write_state(d0 / "prompt_state.npz", dk.prefill(R.prompt_tokens(args.seed, 512)))
    plan = {f"acc{b}": S.Defects(acc_bits=b, acc_head=False) for b in (30, 34, 35, 36)}
    plan.update({"acc30_head": S.Defects(acc_bits=30),
            "pad_leak": S.Defects(pad_leak=(2, 1)), "signmag_values": S.Defects(signmag_values=True),
            "sv_beat_not_held": S.Defects(sv_beat_not_held=True),
            "had_reverse": S.Defects(had_reverse=True)})
    for name in (args.only.split(",") if args.only else list(plan)):
        out = d0 / name
        S.write_run(images, dk.cfg, 8, m, sf, args.steps, out, defects=plan[name])
        (out / "log" / "defect.json").write_text(json.dumps(
            {"defect": name, "what": DEFECTS_D[name], "spec": repr(plan[name])}, indent=1)
            + "\n")
        print(f"toy-D defect {name}: {DEFECTS_D[name]} -> {out}")


def defects(args) -> None:
    if args.toyd:
        return defects_d(args)
    m, dk, images, index = _setup(False)
    d0 = RUNS / "toyB_defects" / f"seed{args.seed}"
    toks = R.prompt_tokens(args.seed, dk.cfg.VOCAB)
    sf = R.write_state(d0 / "prompt_state.npz", dk.prefill(toks))
    rng = np.random.default_rng([args.seed, 0xF0])
    plan: dict[str, tuple[dict, S.Defects]] = {}
    r, a, b = lane_pick(dk, "qkv", 1, 5)
    plan["lane_swap"] = (dk_pack.swap_lanes(images, index, dk.cfg, "qkv", 1, r, a, b),
                         S.Defects(lane_swap=("qkv", 1, r, a, b)))
    plan["round_trunc"] = (images, S.Defects(round_mode=("down_in_quant", "trunc", 3, 1)))
    plan["round_half_away"] = (images, S.Defects(round_mode=("down_in_quant", "half_away",
                                                             3, 1)))
    plan["round_half_away_k"] = (images, S.Defects(round_mode=("k_quant", "half_away", 0,
                                                               None)))
    half = S.Defects(round_mode=("down_in_quant", "half_away", 3, 1))
    plan["half_away_model"] = (images, half)
    plan["half_away_model_as_datapath"] = (images, half)
    plan["acc30"] = (images, S.Defects(acc_bits=30, acc_head=False))
    plan["drop_append"] = (images, S.Defects(drop_append=(5, 0)))
    plan["rope_shift"] = (images, S.Defects(rope_shift=(7, 1)))
    plan["corrupt_prompt"] = (images, S.Defects(corrupt_prompt=True))
    forced = [int(t) for t in rng.integers(0, dk.cfg.VOCAB, size=args.steps)]
    plan["forced"] = (images, S.Defects(forced=forced))
    plan["forced_undeclared"] = (images, S.Defects(forced=forced))
    plan["no_had"] = (images, S.Defects(no_had=True))
    plan["had_reverse"] = (images, S.Defects(had_reverse=True))
    how = {"half_away_model": ("model", "model"),
           "half_away_model_as_datapath": ("model", "datapath")}
    which = args.only.split(",") if args.only else list(plan)
    for name in which:
        im, df = plan[name]
        out = d0 / name
        made, said = how.get(name, ("datapath", "datapath"))
        S.write_run(im, dk.cfg, 8, m, sf, args.steps, out, defects=df, rule_vectors=made,
                    rule_source=said, declare_forced=name != "forced_undeclared")
        (out / "log" / "defect.json").write_text(json.dumps(
            {"defect": name, "what": DEFECTS[name], "spec": repr(df)}, indent=1) + "\n")
        print(f"defect {name}: {DEFECTS[name]} ({df}) -> {out}")


def toyd_sparse(args) -> None:
    m = R.manifest("system_toyD_sparse.toml")
    emu = R.emulator(m)
    sp = emu.sparse
    if args.steps > sp["capacity"] - sp["n_prompt"]:
        raise SystemExit(f"--steps {args.steps}: the call has room for "
                         f"{sp['capacity'] - sp['n_prompt']} decode tokens")
    images, _ = dk_pack.pack(emu.t, emu.cfg)
    for sd in seeds(args.seeds):
        d = RUNS / "toyD_sparse" / f"seed{sd}"
        toks = R.prompt_tokens(sd, emu.cfg.VOCAB, sp["n_prompt"])
        st = emu.prefill(toks)
        sf = R.write_state(d / "prompt_state.npz", st)
        R.emulator_run(emu, m, sf, args.steps, d / "emu", kernel="dk_emu DkEmulatorSparse")
        hist = np.concatenate([st["history.sv_new"][..., None].astype(np.int64),
                               st["history.k_new"].astype(np.int64),
                               st["history.v_new"].astype(np.int64)], axis=-1)
        kv, kv_bytes = dk_pack.pack_kv_paged(hist, emu.cfg, sp["capacity"], sp["tiers"],
                                             images["kvtab"])
        (d / "host").mkdir(parents=True, exist_ok=True)
        for name, data in kv.items():
            (d / "host" / f"{name}.bin").write_bytes(data)
        call = json.dumps({"n_prompt": sp["n_prompt"], "boundary": sp["boundary"],
                           "tiers": sp["tiers"], "capacity": sp["capacity"],
                           "kv_bytes": kv_bytes, "mode_sparse": 1, "attn_dense": 0,
                           # HADQ: the per-layer F and the hq_f0..3 scalars (contract 2.1)
                           "hq_f": [int(v) for v in emu.t["hq_f"]],
                           "hq_f_scalars": dk_pack.hq_f_scalars(emu.t["hq_f"])},
                          indent=1) + "\n"
        (d / "host" / "call.json").write_text(call)
        (d / "emu" / "call.json").write_text(call)     # the run declares its call (F24)
        emu.check_call(d / "emu")
        print(f"toyD sparse seed {sd}: {len(toks)} prompt tokens, {args.steps} steps -> {d}")


def edge(args) -> None:
    mb = R.manifest("system_toyB_edge.toml")
    eb = R.emulator(mb)
    images, _ = dk_pack.pack(eb.t, eb.cfg)
    md = R.manifest("system_toyD_unit_edge.toml")
    ed = R.emulator(md)
    for sd in seeds(args.seeds):
        d = RUNS / "toyB_edge" / f"seed{sd}"
        sf = R.write_state(d / "prompt_state.npz", eb.prefill(R.prompt_tokens(sd, eb.cfg.VOCAB)))
        S.write_run(images, eb.cfg, eb.bits, mb, sf, args.steps, d / "si")
        d2 = RUNS / "toyD_unit_edge" / f"seed{sd}"
        sf2 = R.write_state(d2 / "prompt_state.npz",
                            ed.prefill(R.prompt_tokens(sd, ed.cfg.VOCAB)))
        R.emulator_run(ed, md, sf2, args.steps, d2 / "emu", kernel="dk_emu DkEmulatorUnitEdge")
        print(f"edge seed {sd}: {d / 'si'}, {d2 / 'emu'}")


def check_call(args) -> None:
    emu = R.emulator(R.manifest("system_toyD_sparse.toml"))
    for r in args.runs:
        emu.check_call(r)
        print(f"{r}: the call of system_toyD_sparse.toml")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="R1 run directories")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("toya")
    p.add_argument("--seeds", default="1-4")
    p.add_argument("--steps", type=int, default=256)
    p.set_defaults(func=toya)
    p = sub.add_parser("toyb")
    p.add_argument("--seeds", default="1-8")
    p.add_argument("--steps", type=int, default=256)
    p.add_argument("--a4", action="store_true")
    p.set_defaults(func=toyb)
    p = sub.add_parser("toyd")
    p.add_argument("--seeds", default="1-8")
    p.add_argument("--steps", type=int, default=64)
    p.set_defaults(func=toyb, a4=False, toyd=True)
    p = sub.add_parser("toyd-sparse")
    p.add_argument("--seeds", default="1")
    p.add_argument("--steps", type=int, default=16)
    p.set_defaults(func=toyd_sparse)
    p = sub.add_parser("edge")
    p.add_argument("--seeds", default="1-2")
    p.add_argument("--steps", type=int, default=32)
    p.set_defaults(func=edge)
    p = sub.add_parser("check-call")
    p.add_argument("runs", nargs="+", type=Path)
    p.set_defaults(func=check_call)
    p = sub.add_parser("defects")
    p.add_argument("--toyd", action="store_true")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--steps", type=int, default=32)
    p.add_argument("--only", default="")
    p.set_defaults(func=defects)
    a = ap.parse_args(argv)
    a.func(a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
