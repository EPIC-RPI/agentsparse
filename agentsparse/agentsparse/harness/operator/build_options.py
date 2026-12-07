"""``asp deploy build`` options of the operator kernel. Kept free of heavy imports: the
``asp`` parser is built from them without numpy (``tests/test_cli_integ.py``)."""

from __future__ import annotations

import argparse
from typing import Any


def add_build_options(b: argparse.ArgumentParser, *, package_only: bool = True) -> None:
    """``asp deploy build`` options of the operator kernel (all opt-in: without them the
    kernel files are those of every earlier bitstream); ``asp fit`` takes the same ones
    (``package_only=False``) and fits the kernel they make."""
    b.add_argument("--engines", metavar="UNIT=N",
                   help="EXPERIMENTAL, FROZEN (docs/ROADMAP.md): operator: N engines of UNIT (a "
                        "power of two), each on its own HBM pseudo-channel, fed by the call's "
                        "frames in rotation")
    b.add_argument("--dispatch", choices=("rotation", "least-loaded"), default=None,
                   help="experimental, frozen: operator, with --engines: rotation (default: "
                        "frame f to engine f mod N) or least-loaded (each frame to an idle "
                        "engine, started for it; for frames of unequal cost; every engine "
                        "must hold the same resident operands)")
    b.add_argument("--engine-pcs", metavar="C,C,...",
                   help="experimental, frozen: operator, with --engines: the engines' "
                        "pseudo-channels (default 8, 9, ...)")
    b.add_argument("--bind", action="append", metavar="PORT=MEM",
                   help="operator: bind a master to a memory at link time (repeatable): "
                        "PORT in, res, out or e<k> (an engine), MEM HBM[c], HBM[a:b] or "
                        "DDR[0], DDR[1]; default: the shell's three on HBM[0:7], engine k on "
                        "HBM[8+k] (memory_plan.py)")
    b.add_argument("--strategy", metavar="NAME", help="operator: Vivado implementation strategy")
    b.add_argument("--slr", choices=("SLR0", "SLR1", "SLR2"),
                   help="operator: the compute unit's SLR")
    b.add_argument("--profile", action="store_true",
                   help="operator: AXI performance monitors on every master")
    b.add_argument("--ila", action="store_true",
                   help="operator: a system ILA on the kernel's interfaces (link time)")
    b.add_argument("--phys-opt", action="store_true",
                   help="operator: post-route physical optimisation")
    b.add_argument("--no-dense-small", action="store_true",
                   help="operator: leave the built-in op_dense_small out of the kernel (by "
                        "default every kernel carries it beside the baseline)")
    b.add_argument("--sequencer", action="store_true",
                   help="EXPERIMENTAL, FROZEN, known defects (docs/ROADMAP.md): operator: "
                        "the on-card call sequencer (op_seq, registers 0xE00..0xEFF; "
                        "a program of calls run without the host between them)")
    if not package_only:
        return
    b.add_argument("--package-only", action="store_true",
                   help="operator: write and package the kernel (.xo, elaboration check), "
                        "print the link command, start no link")


def add_sim_engine_options(sim: argparse.ArgumentParser) -> None:
    """``asp harness sim`` options of the operator kernel: the unit as an engine array in
    simulation (as ``asp deploy build`` builds it), recorded like any kernel-level run."""
    sim.add_argument("--engines", metavar="UNIT=N",
                     help="EXPERIMENTAL, FROZEN (docs/ROADMAP.md): operator, kernel level: the "
                          "points of UNIT run on N engines of it "
                          "(a power of two), each on its own master and pseudo-channel, "
                          "frames in rotation (records carry params.engines)")
    sim.add_argument("--dispatch", choices=("rotation", "least-loaded"), default=None,
                     help="experimental, frozen: operator, with --engines: rotation (default) "
                          "or least-loaded")
    sim.add_argument("--engine-pcs", metavar="C,C,...",
                     help="experimental, frozen: operator, with --engines: the engines' channels "
                          "(default 8, 9, "
                          "...; 32 and 33 are DDR[0] and DDR[1], which engines may share)")
    sim.add_argument("--bind", action="append", metavar="PORT=MEM",
                     help="operator: a master bound to a memory, as asp deploy build --bind")


def build_options(args: argparse.Namespace) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """``(engines, link_options)`` from :func:`add_build_options`' arguments."""
    from .memory_plan import parse, parse_binds

    if getattr(args, "sequencer", False) and not getattr(args, "soft_reset", False):
        raise SystemExit("--sequencer needs --soft-reset: the sequencer's ABORT ends a running "
                         "call by SOFT_RESET, and without op_soft_reset it would wait for ever")
    engines = None
    spec = getattr(args, "engines", None)
    try:
        binds = parse_binds(getattr(args, "bind", None))
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
    eng_binds = {k: v for k, v in binds.items() if k not in ("in", "res", "out")}
    if spec:
        unit, _, n = spec.partition("=")
        if not unit or not n.isdigit():
            raise SystemExit(f"--engines {spec!r}: UNIT=N")
        pcs = [int(c) for c in (getattr(args, "engine_pcs", None) or "").split(",") if c]
        if eng_binds:  # --bind e<k>=MEM: engine k's channel (one bank)
            pcs = pcs or [8 + k for k in range(int(n))]
            for port, mem in eng_binds.items():
                k = int(port[1:]) if port[1:].isdigit() and port[0] == "e" else -1
                if not 0 <= k < len(pcs):
                    raise SystemExit(f"--bind {port}={mem}: engines are e0..e{len(pcs) - 1}")
                ch = parse(mem)
                if len(ch) != 1:
                    raise SystemExit(f"--bind {port}={mem}: an engine's master is bound to "
                                     "one bank, never a range")
                pcs[k] = ch[0]
        engines = {unit: {"n": int(n), "pcs": pcs}}
        if getattr(args, "dispatch", None):
            engines[unit]["dispatch"] = args.dispatch
    elif getattr(args, "engine_pcs", None) or getattr(args, "dispatch", None) or eng_binds:
        raise SystemExit("--engine-pcs, --dispatch and --bind e<k>=... need --engines")
    lopts = {"strategy": getattr(args, "strategy", None), "slr": getattr(args, "slr", None),
             "profile": getattr(args, "profile", False), "ila": getattr(args, "ila", False),
             "phys_opt": getattr(args, "phys_opt", False),
             "memory": {k: v for k, v in binds.items() if k in ("in", "res", "out")} or None}
    return engines, lopts
