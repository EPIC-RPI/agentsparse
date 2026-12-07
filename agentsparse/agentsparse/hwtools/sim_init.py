"""Random initial state for every Verilator run of the flow and the harnesses.

Verilator is a two-state simulator that, by default, starts every register and memory
word at zero and turns every ``'x`` into zero. A design whose reset is missing, or that
reads a memory word it never wrote, then simulates exactly like a correct one: in the
2026-11 mutation runs almost every surviving mutant removed or changed a reset. Every
cocotb run of the package is therefore compiled with ``--x-initial unique --x-assign
unique`` and run with ``+verilator+rand+reset+2 +verilator+seed+<seed>``: registers,
memories and ``'x`` assignments take seeded random values, and only logic that resets or
writes them behaves the same on every seed.

The seed is ``ASP_SEED`` (the same variable :mod:`agentsparse.verify.cases` reads; default
1), so ``ASP_SEED=<n> asp regress`` reproduces a failure, and every run reports it in a
note that the flow writes into the record. ``ASP_X_INIT=zero`` restores the old two-state
zero start for a demonstration of what it hides; the note then says so, and no regression
should run that way. The same seed drives the random payload ``flow.tb.Bench`` puts on
its input streams in reset and in gaps; ``ASP_TB_SCRAMBLE=0`` (also noted) holds them.
"""

from __future__ import annotations

import hashlib
import shutil
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

SEED_ENV = "ASP_SEED"
MODE_ENV = "ASP_X_INIT"
SCRAMBLE_ENV = "ASP_TB_SCRAMBLE"  # read by flow.tb.Bench; noted here so the record says it
DEFAULT_SEED = 1
MODES = ("random", "zero")

COMPILE_ARGS = {"random": ["--x-initial", "unique", "--x-assign", "unique"],
                "zero": ["--x-initial", "fast", "--x-assign", "fast"]}


def initial_state(env: Mapping[str, str]) -> dict[str, Any]:
    """The initial-state settings for one run, from ``ASP_SEED`` and ``ASP_X_INIT`` in
    ``env``: ``mode``, ``seed``, Verilator ``compile_args`` and runtime ``plusargs``, the
    ``make_vars`` for ``flow/data/cocotb.mk`` and the record ``note``.

    Verilator treats seed 0 as "pick one at random", which would make a run
    irreproducible, so a seed must be a positive integer."""
    mode = env.get(MODE_ENV, "random") or "random"
    if mode not in MODES:
        raise ValueError(f"{MODE_ENV}={mode!r}: use one of {MODES}")
    raw = env.get(SEED_ENV) or str(DEFAULT_SEED)
    try:
        seed = int(raw)
    except ValueError:
        raise ValueError(f"{SEED_ENV}={raw!r} is not an integer") from None
    if seed <= 0:
        raise ValueError(f"{SEED_ENV}={seed}: the simulation seed must be positive "
                         "(Verilator reads 0 as 'choose a random seed', not reproducible)")
    if mode == "random":
        plusargs = ["+verilator+rand+reset+2", f"+verilator+seed+{seed}"]
        note = (f"random initial state (registers, memories, 'x), sim seed {seed} "
                f"({SEED_ENV}={seed} reproduces)")
    else:
        plusargs = []
        note = (f"zero initial state ({MODE_ENV}=zero): a missing reset is invisible in "
                "this run")
    if env.get(SCRAMBLE_ENV, "1") == "0":  # flow.tb.Bench: inputs held in reset and gaps
        note += f"; bench inputs held at their idle values ({SCRAMBLE_ENV}=0)"
    return {"mode": mode, "seed": seed, "compile_args": COMPILE_ARGS[mode],
            "plusargs": plusargs, "note": note,
            "make_vars": [f"ASP_X_INIT={mode}", f"ASP_RAND_SEED={seed}"]}


def parse_seeds(spec: str | int | None) -> list[int]:
    """The seeds of ``asp regress --seeds``: ``N`` is seeds 1 to N, ``A-B`` a range,
    ``A,B,C`` a list (ranges allowed inside it). Every seed is a positive integer
    (Verilator reads 0 as "choose one"); duplicates are dropped, the order kept."""
    if spec is None or str(spec).strip() == "":
        return []
    text = str(spec).strip()
    out: list[int] = []
    try:
        if text.isdigit() and "," not in text:
            out = list(range(1, int(text) + 1))
        else:
            for part in text.split(","):
                part = part.strip()
                if "-" in part:
                    lo, hi = (int(x) for x in part.split("-", 1))
                    out += list(range(lo, hi + 1))
                else:
                    out.append(int(part))
    except ValueError:
        raise ValueError(f"--seeds {text!r}: N, A-B or A,B,C (positive integers)") from None
    if not out or any(s <= 0 for s in out):
        raise ValueError(f"--seeds {text!r}: every seed must be positive (Verilator reads 0 "
                         "as 'choose a random seed', not reproducible)")
    return list(dict.fromkeys(out))


def run_seeds(run_one: Callable[[dict[str, str]], dict[str, Any]],
              seeds: Sequence[int]) -> dict[str, Any]:
    """Run one testbench once per seed (``run_one(extra_env)`` with ``ASP_SEED`` set) and
    fold the verdicts: the first seed's result carries the metrics (the throughput and
    notes a single run at that seed records), ``ok`` only when every seed passed, the
    failures, counts and log of the first seed that failed a check (else of the first
    failing seed) in place of the first seed's, and
    ``seeds`` / ``failed_seeds`` beside them. Every seed runs, so the note lists all the
    seeds that fail, each reproduced with ``ASP_SEED=<seed>``."""
    runs = [(int(s), run_one({SEED_ENV: str(int(s))})) for s in seeds]
    if not runs:
        raise ValueError("run_seeds: no seed")
    out = dict(runs[0][1])
    failed = [(s, r) for s, r in runs if not r.get("ok")]
    out["seeds"] = [s for s, _ in runs]
    out["failed_seeds"] = [s for s, _ in failed]
    seeds_text = ", ".join(str(s) for s, _ in runs)
    notes = [n for n in out.get("notes") or [] if f"sim seed {runs[0][0]} " not in n]
    if failed:
        # the first seed whose failure is a failed check, else the first failing seed: a
        # bench error on one seed never hides a check another seed failed
        s, r = next(((s, r) for s, r in failed
                     if int(r.get("failed", 1) or 0) > int(r.get("errored", 0) or 0)),
                    failed[0])
        out.update(ok=False, failures=r.get("failures", []), failed=r.get("failed", 1),
                   errored=r.get("errored", 0), passed=r.get("passed", 0),
                   log_tail=r.get("log_tail", ""))
        if r.get("error"):
            out["error"] = f"seed {s}: {r['error']}"
        elif out.get("error"):
            out.pop("error")
        out["failures"] = [{**f, "test": f"{f.get('test', '')} [ASP_SEED={s}]"}
                           for f in out["failures"]]
        notes.append(f"random initial state on seeds {seeds_text}: FAILED on seed(s) "
                     + ", ".join(str(x) for x, _ in failed)
                     + f" ({SEED_ENV}=<seed> reproduces); metrics from seed {runs[0][0]}")
    else:
        notes.append(f"random initial state on seeds {seeds_text}: every seed passed "
                     f"({SEED_ENV}=<seed> reproduces one); metrics from seed {runs[0][0]}")
    out["notes"] = sorted(set(notes))
    return out


HEADER_SUFFIXES = (".svh", ".vh", ".h", ".v", ".sv")
MODEL = "Vtop"  # the simulation executable cocotb's Verilator makefile builds


def _file_digest(path: Path) -> str:
    try:
        return hashlib.sha1(path.read_bytes()).hexdigest()
    except OSError:
        return "<missing>"


def build_stamp(makefile: Path, init: Mapping[str, Any], sources: Sequence[Path] = (),
                include_dirs: Sequence[Path] = ()) -> str:
    """The stamp a compiled model is valid for: the makefile's text, the compile
    arguments, the ordered source list with each file's content hash, and the content of
    the headers (``HEADER_SUFFIXES``) directly inside each include directory."""
    h = hashlib.sha1(Path(makefile).read_bytes() + " ".join(init["compile_args"]).encode())
    for src in sources:
        p = Path(src).resolve()
        h.update(f"\0src {p} {_file_digest(p)}".encode())
    for inc in include_dirs:
        d = Path(inc).resolve()
        h.update(f"\0inc {d}".encode())
        files = sorted(f for f in d.iterdir() if f.suffix in HEADER_SUFFIXES) \
            if d.is_dir() else []
        for f in files:
            h.update(f"\0hdr {f.name} {_file_digest(f)}".encode())
    return h.hexdigest()


def invalidate_stale_build(sim_build: Path, makefile: Path, init: Mapping[str, Any],
                           sources: Sequence[Path] = (),
                           include_dirs: Sequence[Path] = ()) -> bool:
    """Remove ``sim_build`` when it was compiled under different flags or sources.

    Pitfalls encoded: cocotb rebuilds the Verilator model only when a listed source is
    newer than the model, not when a compile flag changes, a source leaves the list, or an
    included header changes, so a model compiled before the initial-state flags (or with
    the other ``ASP_X_INIT`` mode), from a longer source list, or against an older
    generated ``params.svh`` would silently keep its old behaviour. A stamp
    (:func:`build_stamp`: makefile text, compile arguments, source list and content,
    include-directory headers) sits in the build directory; a different stamp deletes the
    directory. So does a directory without the compiled model (``MODEL``) beside the stamp:
    a Verilator warning (fatal, S11) stops the build after it wrote its makefiles, and the
    next run, finding them newer than the sources, compiled them without running Verilator
    again and passed with the warning unseen. Returns whether it was removed."""
    stamp = build_stamp(makefile, init, sources, include_dirs)
    path = sim_build / ".asp_compile_flags"
    unfinished = sim_build.is_dir() and not (sim_build / MODEL).exists() and any(
        p.name != path.name for p in sim_build.iterdir())
    stale = sim_build.exists() and (not path.exists() or path.read_text() != stamp
                                    or unfinished)
    if stale:
        shutil.rmtree(sim_build)
    sim_build.mkdir(parents=True, exist_ok=True)
    path.write_text(stamp)
    return stale
