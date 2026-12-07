"""``asp prove``: property checks of a module with SymbiYosys (a thin wrapper; the provers
are sby's engines, not ours).

A module's properties live in one file beside the design, ``hw/fv/<module>_props.sv`` in a
study and ``harness/lib/fv/<module>_props.sv`` for the library modules. The file holds
``bind`` lines (and, when a property needs one, a small checker module of its own) that
attach checkers to the module. Ready-made checkers for the valid/ready stream contract are
in ``verify/props/``: ``asp_stream_in_chk`` and ``asp_stream_out_chk`` (one bind line per
stream) and ``asp_stream_order_chk`` (no element lost, duplicated, reordered or created
by an order-preserving stage, followed with a symbolic choice of element).
``asp prove --init MODULE`` writes a starting file from the module's ports, and
``--init MODULE --update`` rewrites the port list and bind line of an existing one after a
port change, keeping its body (:mod:`agentsparse.verify.propgen`).

``// prove: NAME=VALUE ...`` lines in the file name the parameter points a proof runs at
(none: the module's defaults and the study's generated header; an empty ``// prove:``
line is that point too). A name that is a study parameter (``model/config.py``) renders
the point's header as ``--set`` would; in a harness proof (``--harness operator``) a name
that is a harness parameter (``memory_path/model/config.py``, ``operator/model/config.py``)
renders the harness headers at it (a harness module may be
proven at a named, smaller point, the point always in the proof's name); any other
upper-case name sets a module parameter (``-G``). A wide counter cannot be driven to its
wrap within a proof's reach, so a study proves its counters at a narrow point as well
(``// prove: COUNT_W=8``).

**Budgets.** The lower-case keys of :data:`BUDGET_KEYS` are the proof's budget, not
parameters: ``depth`` (cycles of the bounded check and of k-induction), ``cover_depth``
(cycles the cover task searches; default ``depth``), ``timeout`` (seconds per sby task),
``engine`` (:data:`ENGINES`), ``clock`` and ``reset`` (the ports the reset assumption is
bound to; ``reset`` is the active-low reset, ``!rst`` for an active-high port). A
``// prove:`` line holding only budget keys sets them for every point of the file; on a
line with parameters they hold for that point. The same keys in ``study.toml [prove]``
hold for every file of the study (and ``jobs``, proofs run at once). Precedence: a flag of
``asp prove`` > the point's line > the file's budget line > ``study.toml [prove]`` > the
caller's default (``asp prove`` 300 s; the regress step 120 s, so a regression stays
short unless the study says otherwise). Every verdict names the budget it ran under.

For each point, the design is read through yosys's slang front end (``read_slang -D
FORMAL``) with the properties bound and a generated reset assumption (``asp_prove_reset``:
reset in the first cycle, free afterwards; a module with the cell reset ``rst_ni`` also
gets ``asp_prove_rst_ni``: ``rst_ni`` equal to the reset, as every shell and
``harness/reset.py::follow`` drive it). A variable part-select (``x[i*W +: W]``) that can
index past its vector becomes a yosys ``$shiftx`` whose outside bits are ``x``; the bit-level
engines refuse ``x`` ("Design contains 'x' or 'z' bits"), so the script maps those cells
and makes their ``x`` free values (``setundef -anyseq``: any value, every cycle, which is
sound for a proof: a read that really goes out of range then gives a counterexample, never
a false proof). Each such select is named in the verdict (``file:line``). sby then runs:

- ``prove``: ``abc pdr`` (IC3; ``engine = "pdr"``, the default), which proves the
  properties for every reachable state or finds a counterexample of any length (on the
  library FIFO in about a second, where ``smtbmc z3`` k-induction fails without extra
  invariants); ``engine = "smtbmc"``: k-induction with z3 on the word-level SMT model, for
  wide datapaths where bit-blasting for pdr times out; ``engine = "portfolio"``: both at
  once, the first verdict wins (sby runs the engines of a task in parallel). Other
  word-level solvers sby can drive (bitwuzla, yices2, boolector for smtbmc; btormc, pono
  for the btor engine) are not installed on this host: :func:`tools` lists them;
- ``bmc``, only when the proof gave no verdict within ``timeout``: a bounded search to
  ``depth`` cycles (``abc bmc3``; with ``smtbmc``, ``smtbmc z3``), a counterexample or
  "none within ``depth`` cycles";
- the covers when the proof passed, and when it is unknown with a bounded pass (since
  2026-11-24: does the bound reach the behaviour the assertions are about?; a record
  whose covers were not searched says ``tools.covers = "not searched"`` and carries no
  ``covers_reached``): every cover statement must be reachable within
  ``cover_depth`` cycles, or the proof may hold vacuously. Each cover is checked as the
  failure of ``assert(!cond)`` by ``abc bmc3`` on the proof's own design
  (:func:`covers`), not by sby's cover mode (z3), which stalled for minutes at step 2 of
  a wide design that bmc3 covers in under a second.

**Fairness.** ``asp_stream_out_chk`` can assume the sink withholds ready at most ``FAIR``
cycles in a row; ``asp_stream_in_chk`` with ``WAIT > 0`` asserts the module accepts within
``WAIT`` cycles, which rests on that assumption. Both are compiled only with the define
``ASP_PROVE_FAIR``. The proof of a point runs without it (every property under any
back-pressure: a bug that needs three stall cycles in a row is found), and when the file
has a bounded-acceptance check (``.WAIT(`` or ``ASP_PROVE_FAIR``) once more with it, for
that check alone to rest on fair sinks. The point is proven when both passes are.

The verdict is ``proven`` (pdr passed and every cover was reached, at least one of them,
or the proof makes no assumption), ``vacuity_unchecked`` (pdr passed under at least one
assumption, but there is no cover statement, so nothing shows the assumptions leave any
behaviour to check: the proof may hold because they rule everything out; add a cover of
the behaviour the assertions are about), ``counterexample`` (either task failed; the trace
is copied to ``build/<point>/prove/<module>/<point>.cex.vcd`` and the verdict prints the
``asp trace`` command that shows it around the failing cycle) or ``unknown`` (no
counterexample within ``depth`` and no proof within ``timeout``, or a cover not reached).
A proof without assumptions is ``proven`` without a cover: no assumption restricts the
inputs, so none can have ruled the checked behaviour out (the generated reset assumption
does not count: it constrains only the first cycle); but with no cover nothing checked
that the asserted behaviour is reachable (an antecedent never true, a reset that never
releases, a tied-off wrapper input all prove), and the verdict says so. The fairness
pass's assumptions count too: a proof whose fairness pass is ``vacuity_unchecked`` is.

**What a verdict rests on.** Each proof lists its assumptions (``assume`` statements of
the proof's design: the property file's and those of the ready-made checkers it binds;
not the generated reset assumption), with where each is written, and the record counts
them (``assumptions``). The comment on an assumption's line may name the assertion of
another module's property file it stands for (``// op_seq_step.a_busy_after_start``, or
the bare label when only one other property file has it); the run prints those names and
that module's verdict in the same run, as *named by comment, not checked*: nothing reads
whether the two statements say the same, whether the named one is compiled at that point
(an ``ifdef``, a generate branch), or whether it is more than ``assert (1)``. No count of
them is recorded. Each proof also lists the checker registers a reset does not define
(:func:`unreset_registers`): state of the property file (or of a ready-made checker) that
holds its value through ``!rst_n``, so a reset in mid-run leaves the old run's value in an
assumption or assertion (a one-cycle delay of a signal is not listed: the cycle after
reset refreshes it). They are flagged, not a verdict: reset them in the file. A run of a
study or a harness also names the modules of the design that have no property file.

The same files run as live assertions in every simulation of the study
(:func:`sim_sources`): there ``assume`` checks whatever drives the module, and the
formal-only parts (fairness, bounded acceptance, the symbolic choice) are under
``ifdef FORMAL``.

**Records.** Each verdict of a study's proof is one record of tier ``formal`` (link
``function``, unit the module, params the point): ``proven``, ``vacuity_unchecked``,
``counterexample``, ``unknown`` (counts, one of them 1), ``depth``, ``cover_depth``,
``timeout_s``, ``seconds``, ``covers_reached``, ``assertions_failed``, ``assumptions``,
``checker_regs_unreset``;
``tools`` names sby, yosys and the engine (and the engine that gave the verdict). ``ok``
is false for a counterexample and for ``unknown``: a proof that timed out, or whose
covers were not reached, is not a pass anywhere its record is read. A proof that broke
(``error``: the design did not read, a tool crashed) is no evidence and is not recorded.
"""

from __future__ import annotations

import json
import re
import shutil
import time
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

from agentsparse.hwtools import launch
from agentsparse.hwtools.site import tool_path
from agentsparse.study import build_root

PROPS_DIR = Path(__file__).parent / "props"  # the ready-made checkers
LIB_FV_DIR = Path(__file__).resolve().parents[1] / "harness" / "lib" / "fv"
STUDY_FV = Path("hw") / "fv"
SUFFIX = "_props.sv"
RESET_CHECKER = "asp_prove_reset"
RST_NI_CHECKER = "asp_prove_rst_ni"  # a module with the cell reset rst_ni (harness/reset.py)
FAIR_DEFINE = "ASP_PROVE_FAIR"  # fairness assumptions and bounded acceptance (see above)
VACUITY_UNCHECKED = "vacuity_unchecked"  # held under assumptions no cover witnesses
VERDICTS = ("proven", VACUITY_UNCHECKED, "counterexample", "unknown")  # recorded ones
STATUSES = (*VERDICTS, "error")
NO_VERDICT = ("unknown", VACUITY_UNCHECKED)  # a gap: neither a pass nor a failure
_GENERATED = (f"{RESET_CHECKER}.sv", f"{RST_NI_CHECKER}.sv")  # asp prove's own assumptions
# engine name -> (prove engines, bmc engines); several engines of one task run in parallel
ENGINES: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "pdr": (("abc pdr",), ("abc bmc3",)),
    "smtbmc": (("smtbmc z3",), ("smtbmc z3",)),
    "portfolio": (("abc pdr", "smtbmc z3"), ("abc bmc3", "smtbmc z3")),
}
# word-level solvers sby can drive that this package does not find (none is installed by it)
OTHER_SOLVERS = {"bitwuzla": "smtbmc bitwuzla", "yices-smt2": "smtbmc yices",
                 "boolector": "smtbmc boolector", "btormc": "btor btormc", "pono": "btor pono"}
BUDGET_KEYS = ("depth", "cover_depth", "timeout", "engine", "clock", "reset")
STUDY_KEYS = (*BUDGET_KEYS, "jobs")
_INT_KEYS = ("depth", "cover_depth", "timeout", "jobs")
_POINT = re.compile(r"^[ \t]*//[ \t]*prove:[ \t]*(.*)$", re.M)
_COMMENT = re.compile(r"//[^\n]*|/\*.*?\*/", re.S)
_MODULE = re.compile(r"^\s*module\s+([A-Za-z_]\w*)", re.M)
_PORT_NAME = re.compile(r"^!?[A-Za-z_]\w*$")
_WAIT = re.compile(r"\.WAIT\s*\(|" + FAIR_DEFINE)


class BudgetError(ValueError):
    """A budget key with a bad value (``study.toml [prove]``, a ``// prove:`` line, a flag)."""


@dataclass(frozen=True)
class Budget:
    """What one proof may spend and how it is set up (see the module docstring)."""

    depth: int = 20
    cover_depth: int | None = None  # None: depth
    timeout: int = 300
    engine: str = "pdr"
    clock: str = "clk"
    reset: str = "rst_n"

    @property
    def cover(self) -> int:
        return self.cover_depth if self.cover_depth is not None else self.depth

    def over(self, items: dict[str, Any] | None) -> Budget:
        """This budget with the keys of ``items`` (checked) taking precedence."""
        return replace(self, **check_budget(items or {}, "budget")) if items else self


def check_budget(items: dict[str, Any], where: str, keys: Sequence[str] = BUDGET_KEYS
                 ) -> dict[str, Any]:
    """``items`` with values converted (ints for the counts), or :class:`BudgetError`."""
    out: dict[str, Any] = {}
    for key, value in items.items():
        if value is None:
            continue
        if key not in keys:
            raise BudgetError(f"{where}: unknown key {key!r}; known {', '.join(keys)}")
        if key in _INT_KEYS:
            try:
                n = int(value)
            except (TypeError, ValueError):
                raise BudgetError(f"{where}: {key} = {value!r} is not a whole number") from None
            if n < 1 or isinstance(value, bool):
                raise BudgetError(f"{where}: {key} = {value!r} must be at least 1")
            out[key] = n
        elif key == "engine":
            if value not in ENGINES:
                raise BudgetError(f"{where}: engine = {value!r}; known {', '.join(ENGINES)}"
                                  + _missing_solvers_note())
            out[key] = str(value)
        else:
            if not isinstance(value, str) or not _PORT_NAME.match(value):
                raise BudgetError(f"{where}: {key} = {value!r} is not a port name "
                                  "(an active-high reset is written !rst)")
            out[key] = value
    return out


def study_budget(raw: dict[str, Any], where: str = "study.toml [prove]") -> dict[str, Any]:
    """The ``[prove]`` table of a study (checked)."""
    table = raw.get("prove") or {}
    if not isinstance(table, dict):
        raise BudgetError(f"{where} must be a table")
    return check_budget(table, where, STUDY_KEYS)


@dataclass
class PropFile:
    path: Path
    module: str  # the module the file's properties are bound to
    points: list[dict[str, str]] = field(default_factory=list)  # [] = defaults only
    budget: dict[str, Any] = field(default_factory=dict)  # budget lines of the file
    point_budgets: list[dict[str, Any]] = field(default_factory=list)  # per point
    fair: bool = False  # it has a bounded-acceptance check: a second pass with fairness

    def budget_of(self, index: int) -> dict[str, Any]:
        """The file's budget with that of point ``index`` over it."""
        own = self.point_budgets[index] if index < len(self.point_budgets) else {}
        return {**self.budget, **own}


@dataclass
class Proof:
    module: str
    point: str  # "default" or "NAME=V,NAME=V"
    status: str  # proven, vacuity_unchecked, counterexample, unknown, error
    detail: str = ""
    failed: list[str] = field(default_factory=list)  # the assertions a trace breaks
    trace: str | None = None
    bmc_depth: int = 0  # the bound asked for (cycles)
    depth_reached: int | None = None  # cycles the bounded check completed (None: not run)
    cover: str = "-"  # sby cover task: PASS when every cover statement was reached
    seconds: float = 0.0
    log: str | None = None
    cover_depth: int = 0
    timeout: int = 0
    engine: str = ""
    winner: str = ""  # the engine that gave the verdict (sby's summary)
    covers_reached: int = 0
    covers_total: int | None = None  # cover statements searched (None: not counted)
    xfill: list[str] = field(default_factory=list)  # selects past their vector, file:line
    fair: str = "-"  # the fairness pass: -, proven, counterexample, unknown, error
    params: dict[str, str] = field(default_factory=dict)  # the point's items
    trace_cmd: str = ""  # the asp trace command that shows the counterexample
    # the assumptions the verdict rests on: {"name", "where" (file:line), "by" (the
    # assertion of another module its comment names, "" for none: not checked),
    # "by_status" (that module's verdict in this run)}
    assumptions: list[dict[str, str]] = field(default_factory=list)
    unreset: list[str] = field(default_factory=list)  # checker registers, "name (file:line)"
    # the labelled assertions of the property file that this point did not compile (a
    # generate branch or an ifdef left them out: the verdict covers the rest only), and
    # ``part``, the label that says so ("" when every one was compiled)
    not_compiled: list[str] = field(default_factory=list)
    part: str = ""


def checkers() -> list[Path]:
    """The ready-made checker sources (``verify/props/*.sv``)."""
    return sorted(PROPS_DIR.glob("*.sv"))


def parse(path: Path) -> PropFile:
    """The module a property file binds to (from its name), its ``// prove:`` points and
    budgets."""
    path = Path(path)
    if not path.name.endswith(SUFFIX):
        raise ValueError(f"{path}: a property file is named <module>{SUFFIX}")
    text = path.read_text(errors="replace")
    points: list[dict[str, str]] = []
    point_budgets: list[dict[str, Any]] = []
    budget: dict[str, Any] = {}
    for line in _POINT.findall(text):
        pairs: dict[str, str] = {}
        own: dict[str, Any] = {}
        for item in line.split():
            name, sep, value = item.partition("=")
            if not sep or not name:
                raise ValueError(f"{path}: '// prove:' takes NAME=VALUE items, got {item!r}")
            if name in BUDGET_KEYS:
                own[name] = value
            elif name in ("jobs",):
                raise ValueError(f"{path}: '// prove: {item}': jobs is a study.toml [prove] "
                                 "key, not a file's")
            else:
                pairs[name] = value
        own = check_budget(own, f"{path.name}: '// prove:'")
        if own and not pairs:
            budget.update(own)  # a budget line: every point of the file
            continue
        points.append(pairs)
        point_budgets.append(own)
    return PropFile(path, path.name[: -len(SUFFIX)], points, budget, point_budgets,
                    fair=bool(_WAIT.search(_COMMENT.sub(" ", text)
                                           + " ".join(_POINT.findall(text)))))


def study_props(root: Path) -> list[PropFile]:
    return [parse(p) for p in sorted((Path(root) / STUDY_FV).glob(f"*{SUFFIX}"))]


def library_props() -> list[PropFile]:
    return [parse(p) for p in sorted(LIB_FV_DIR.glob(f"*{SUFFIX}"))]


def harness_props(name: str) -> tuple[list[PropFile], Callable[[str], list[Path]], list[Path]]:
    """A harness's property files (``harness/<name>/fv``), each module's design sources
    and the include path: today the operator's (its sequencer and shell modules, and the
    memory-path read adapter the shell reads through)."""
    if name != "operator":
        raise ValueError(f"harness {name!r}: only 'operator' has property files")
    from agentsparse.harness import lib
    from agentsparse.harness.memory_path import kernel as mp_kernel
    from agentsparse.harness.operator.tb import seq as seq_tb

    fv = Path(__file__).resolve().parents[1] / "harness" / name / "fv"
    files = [parse(p) for p in sorted(fv.glob(f"*{SUFFIX}"))]
    inc = [seq_tb.GEN_DIR, *lib.include_dirs(seq_tb.sources("op_seq"))]

    def design_of(m: str) -> list[Path]:  # the shell's read adapter is memory-path RTL
        if m.startswith("mp_"):
            return lib.with_library([mp_kernel.RTL_DIR / f"{m}.sv"])
        return seq_tb.sources(m)
    return files, design_of, inc


def checker_sources() -> set[str]:
    """The package files that are bound into a design only as assertions, never as its
    logic, as paths under the package (``results.pkgsrc.relative``): the ready-made
    checkers (:func:`checkers`, which :func:`sim_sources` and the operator kernel's
    ``sim_props`` append to every simulation that binds a property file), the library's
    property files (:func:`library_props`, bound by :func:`sim_sources`) and the operator
    harness's (:func:`harness_props`, bound by ``kernel.sim_props``). A change to one of
    them changes what a run checked, not what it ran (``dossier.staleness``: the record is
    stale as *checker changed*, and its design revision is unchanged)."""
    from agentsparse.harness.operator import kernel
    from agentsparse.results import pkgsrc

    # the directory kernel.sim_props binds from (not harness_props: its source lists
    # register package files with results.pkgsrc as used)
    files = [*checkers(), *(p.path for p in library_props()),
             *sorted(kernel.FV_DIR.glob(f"*{SUFFIX}"))]
    return {rel for f in files if (rel := pkgsrc.relative(f)) is not None}


def _defined(sources: Iterable[Path]) -> set[str]:
    names: set[str] = set()
    for s in sources:
        try:
            names.update(_MODULE.findall(_COMMENT.sub(" ", Path(s).read_text(errors="replace"))))
        except OSError:
            continue
    return names


def sim_sources(sources: Sequence[Path], root: Path | None = None) -> list[Path]:
    """The property files that apply to a simulation of ``sources`` (the study's own and
    the library's, for every module the sources define) with the checkers they use; empty
    when none applies. Appended to the simulator's source list, they make the properties
    live assertions: a violation stops the simulation at the cycle and fails the test."""
    have = _defined(sources)
    props = [p.path for p in (study_props(root) if root else []) + library_props()
             if p.module in have]
    return checkers() + props if props else []


def linked_worktree_note(root: str | Path) -> str | None:
    """When ``root`` (the study whose records file a run appended to) is a linked git
    worktree, a line saying so: its records belong to that worktree's branch, not to the
    main working tree's file (once: a check on a branch's worktree left a
    record there that could not be merged with the main checkout's). None otherwise."""
    root = Path(root).resolve()
    p = launch.git(["rev-parse", "--path-format=absolute", "--git-dir", "--git-common-dir"],
                   cwd=root, timeout=30)
    lines = p.stdout.split() if p.returncode == 0 else []
    if len(lines) != 2 or Path(lines[0]) == Path(lines[1]):
        return None
    main = Path(lines[1]).parent
    return (f"asp prove: the record(s) went into {root / 'results' / 'records.jsonl'}, in a "
            f"linked git worktree (main working tree {main}); they are this branch's, merged "
            "with it. For a check that should leave no record: asp prove --no-record")


def tools() -> dict[str, Any]:
    """sby, the interpreter it runs on, yosys with ``read_slang``, z3 and yosys-abc; the
    word-level solvers sby could also drive that are absent (``not_installed``)."""
    sby = tool_path("sby")
    yosys = tool_path("yosys")
    missing = [n for n, p in (("sby", sby), ("yosys", yosys), ("z3", tool_path("z3")),
                              ("yosys-abc", tool_path("yosys-abc"))) if p is None]
    python = None
    if sby is not None:
        # sby starts with '#!/usr/bin/env python3', which finds the login shell's python3
        # (an old system Python without click) unless the environment's bin comes first
        cand = Path(sby).parent / "python3"
        python = str(cand) if cand.is_file() else None
        if python is None:
            missing.append("python3 beside sby")
    if yosys is not None and not missing and not _has_slang(yosys):
        missing.append("yosys read_slang")
    absent = [f"{name} ({use})" for name, use in OTHER_SOLVERS.items() if tool_path(name) is None]
    return {"ok": not missing, "missing": missing, "sby": sby, "python": python,
            "yosys": yosys, "not_installed": absent}


def _missing_solvers_note() -> str:
    absent = [n for n in OTHER_SOLVERS if tool_path(n) is None]
    return (f" (other word-level solvers would need an install: {', '.join(absent)})"
            if absent else "")


_SLANG: dict[str, bool] = {}
_VERSIONS: dict[str, str] = {}


def _has_slang(yosys: str) -> bool:
    if yosys not in _SLANG:
        p = launch.yosys(["-p", "help read_slang"], exe=yosys, timeout=60)
        _SLANG[yosys] = p.returncode == 0 and "No such command" not in p.stdout
    return _SLANG[yosys]


def versions(tool: dict[str, Any]) -> dict[str, str]:
    """sby and yosys versions (cached), for a record's ``tools``."""
    if not _VERSIONS and tool.get("sby"):
        sby = launch.sby(["--version"], python_exe=tool.get("python"), exe=tool["sby"],
                         timeout=60)
        _VERSIONS["sby"] = next((ln.strip() for ln in sby.output.splitlines()
                                 if ln.strip()), "sby")
        yv = launch.version("yosys", ["-V"], exe=tool.get("yosys")) or "yosys"
        _VERSIONS["yosys"] = yv.split(" (")[0] + (f" ({m.group(0)})" if (m := re.search(
            r"git sha1 \w+", yv)) else "")
    return dict(_VERSIONS)


def point_name(point: dict[str, str]) -> str:
    return ",".join(f"{k}={v}" for k, v in point.items()) or "default"


def _reset_expr(reset: str) -> str:
    return f"!{reset[1:]}" if reset.startswith("!") else reset


def sby_config(module: str, sources: Sequence[Path], incdirs: Sequence[Path],
               point: dict[str, str], *, depth: int, timeout: int,
               reset: str = "rst_n", clock: str = "clk", rst_ni: bool = False,
               cover_depth: int | None = None, engine: str = "pdr",
               defines: Sequence[str] = (), has_reset: bool = True,
               script_extra: Sequence[str] = ()) -> tuple[str, str]:
    """The ``.sby`` file of one proof and the generated reset-binding source. ``rst_ni``:
    the module has the registered cell reset of ``harness/reset.py``, assumed equal to
    ``reset`` (``asp_prove_rst_ni``). ``reset`` is the active-low reset port (``!rst``: an
    active-high one); ``has_reset`` False: the module has no reset port (a ROM), so no
    reset assumption is bound."""
    rst = _reset_expr(reset)
    bind = f"// generated by asp prove: the reset assumption of the proof of {module}\n"
    if has_reset:
        bind += (f"bind {module} {RESET_CHECKER} u_asp_prove_reset (.clk({clock}), "
                 f".rst_n({rst}));\n")
    else:
        bind += f"// {module} has no port {reset.lstrip('!')}: no reset assumption\n"
    if rst_ni and has_reset:
        bind += (f"bind {module} {RST_NI_CHECKER} u_asp_prove_rst_ni (.clk({clock}), "
                 f".rst_n({rst}), .rst_ni(rst_ni));\n")
    incs = " ".join(f"-I {Path(d).resolve()}" for d in incdirs)
    gen = " ".join(f"-G {k}={v}" for k, v in point.items())
    defs = " ".join(f"-D {d}" for d in ("FORMAL", *defines))
    files = " ".join(str(Path(s).resolve()) for s in sources)
    prove_eng, bmc_eng = ENGINES[engine]
    extra = "".join(f"{line}\n" for line in script_extra)
    engines = "\n".join([*(f"prove: {e}" for e in prove_eng), *(f"bmc: {e}" for e in bmc_eng),
                         "cover: smtbmc z3"])
    text = f"""[tasks]
bmc
prove
cover

[options]
bmc: mode bmc
bmc: depth {depth}
prove: mode prove
prove: depth {depth}
cover: mode cover
cover: depth {cover_depth if cover_depth is not None else depth}
vcd_sim on
timeout {timeout}

[engines]
{engines}

[script]
read_slang {defs} {incs} --top {module} {gen} {files} reset_bind.sv
prep -top {module}
tee -q -o xfill.txt dump t:$shiftx
techmap t:$shiftx
setundef -anyseq
{extra}opt_clean

[files]
reset_bind.sv
"""
    return text, bind


_DONE = re.compile(r"DONE \((\w+), rc=\d+\)")
_FAILED = re.compile(r"failed assertion (\S+)")
_REACHED = re.compile(r"(?<![Uu]n)reached cover statement (\S+)")
_UNREACHED = re.compile(r"[Uu]nreached cover statement (?:at )?(?:\S+: )?(\S+)")
_TRACE = re.compile(r"counterexample trace(?: \[\w+\])?: (\S+\.vcd)")
_ERROR = re.compile(r"(\S+:\d+:\d+: error: .*|ERROR: .*)")
_WINNER = re.compile(r"summary: engine_\d+ \(([^)]*)\) returned (PASS|FAIL)")
_XMSG = "Design contains 'x' or 'z' bits"


def xfill_selects(dump: str) -> list[str]:
    """``file:line`` of every ``$shiftx`` in a yosys ``dump`` whose offset can reach past
    its vector (yosys fills those bits with ``x``)."""
    out: list[str] = []
    src = None
    params: dict[str, int] = {}
    for line in [*dump.splitlines(), "end"]:
        s = line.strip()
        m = re.match(r'attribute \\src "([^"]*)"', s)
        if m:
            src = m.group(1)
            continue
        m = re.match(r"parameter \\(A_WIDTH|B_WIDTH|Y_WIDTH|B_SIGNED) (\d+)", s)
        if m:
            params[m.group(1)] = int(m.group(2))
            continue
        if s.startswith("cell "):
            params = {}
            continue
        if s == "end" and params:
            a, b, y = params.get("A_WIDTH", 0), params.get("B_WIDTH", 0), params.get("Y_WIDTH", 0)
            reach = (2 ** (b - 1) - 1) if params.get("B_SIGNED") else (2 ** min(b, 40) - 1)
            if reach + y > a and src:
                where = re.sub(r"\.\d+(-\d+\.\d+)?$", "", src.split("|")[0])
                out.append(Path(where.rsplit(":", 1)[0]).name + ":" + where.rsplit(":", 1)[-1]
                           if ":" in where else where)
            params, src = {}, None
    return sorted(set(out))


def _task(workdir: Path, name: str) -> dict[str, Any]:
    log = workdir / name / "logfile.txt"
    text = log.read_text(errors="replace") if log.is_file() else ""
    done = _DONE.findall(text)
    trace = _TRACE.findall(text)
    design = workdir / name / "model" / "design.log"
    errors = _ERROR.findall(design.read_text(errors="replace")) if design.is_file() else []
    xdump = workdir / name / "src" / "xfill.txt"
    win = _WINNER.findall(text)
    return {"status": done[-1] if done else "ERROR", "log": str(log),
            "failed": sorted(set(_FAILED.findall(text))),
            "unreached": sorted(set(_UNREACHED.findall(text))),
            "reached": sorted(set(_REACHED.findall(text))),
            "trace": str(workdir / trace[-1]) if trace else None,
            "errors": errors or _ERROR.findall(text),
            "xfill": xfill_selects(xdump.read_text(errors="replace")) if xdump.is_file() else [],
            "winner": win[-1][0] if win else ""}


def prove_one(module: str, props: PropFile, design: Sequence[Path], incdirs: Sequence[Path],
              point: dict[str, str], workdir: Path, *, depth: int = 20, timeout: int = 300,
              tool: dict[str, Any] | None = None,
              module_params: dict[str, str] | None = None,
              budget: Budget | None = None, script_extra: Sequence[str] = ()) -> Proof:
    """Prove the properties of ``props`` on ``module`` at one parameter point: sby's
    ``prove`` task, its ``cover`` task when the proof passed, its ``bmc`` task when the
    proof gave no verdict; again with fairness when the file has a bounded-acceptance
    check. ``budget`` (default: ``depth`` and ``timeout`` with the other defaults) sets
    the depths, timeout, engine and the clock and reset names."""
    started = time.monotonic()
    budget = budget or Budget(depth=depth, timeout=timeout)
    mp = point if module_params is None else module_params
    out = _prove_one(module, props, design, incdirs, point, workdir, budget=budget,
                     tool=tool, module_params=mp, defines=(), script_extra=script_extra)
    if props.fair and out.status in ("proven", VACUITY_UNCHECKED):
        fair = _prove_one(module, props, design, incdirs, point, workdir, budget=budget,
                          tool=tool, module_params=mp, defines=(FAIR_DEFINE,),
                          script_extra=script_extra)
        out.fair = fair.status
        # the fairness pass's own assumptions (fair sinks) are assumptions of the verdict
        have = {a["name"] for a in out.assumptions}
        out.assumptions += [a for a in fair.assumptions if a["name"] not in have]
        if fair.status == VACUITY_UNCHECKED and out.status == "proven":
            # the fairness pass's assumptions with no cover to witness them: the vacuity
            # rule holds for the verdict as a whole
            out.status = VACUITY_UNCHECKED
            out.detail = (f"with fair sinks ({FAIR_DEFINE}): {fair.detail}")
        elif fair.status not in ("proven", VACUITY_UNCHECKED):
            out.status, out.failed, out.trace = fair.status, fair.failed, fair.trace
            out.log, out.trace_cmd = fair.log, fair.trace_cmd
            out.detail = f"with fair sinks ({FAIR_DEFINE}): {fair.detail}"
        else:
            out.detail += "; bounded acceptance proven with fair sinks"
    out.params = dict(point)
    out.seconds = round(time.monotonic() - started, 1)
    return out


def _prove_one(module: str, props: PropFile, design: Sequence[Path], incdirs: Sequence[Path],
               point: dict[str, str], workdir: Path, *, budget: Budget,
               tool: dict[str, Any] | None, module_params: dict[str, str],
               defines: Sequence[str], script_extra: Sequence[str] = ()) -> Proof:
    tool = tool or tools()
    pname = point_name(point)
    slug = _slug(pname) + ("-fair" if defines else "")
    work = Path(workdir) / slug
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    from agentsparse.harness import lib, reset

    sources = [*design, *checkers(), props.path]
    incdirs = [*incdirs, *lib.include_dirs(design)]  # vendored cells' packages
    from agentsparse.results import pkgsrc

    pkgsrc.use(sources)  # the package's checkers and cells in the records (results.md)
    header = reset.module_header(module, design) or ""
    has_reset = re.search(rf"\b{re.escape(budget.reset.lstrip('!'))}\b", header) is not None
    text, bind = sby_config(module, sources, incdirs, module_params, depth=budget.depth,
                            timeout=budget.timeout, rst_ni=reset.takes_rst_ni(module, design),
                            cover_depth=budget.cover, engine=budget.engine,
                            clock=budget.clock, reset=budget.reset, defines=defines,
                            has_reset=has_reset or not header, script_extra=script_extra)
    name = "proof"
    (work / f"{name}.sby").write_text(text)
    (work / "reset_bind.sv").write_text(bind)

    def sby(task: str) -> dict[str, Any]:
        r = launch.sby(["-f", f"{name}.sby", task], python_exe=tool["python"],
                       exe=tool["sby"], cwd=work, timeout=budget.timeout + 120)
        if r.timed_out:
            got = _task(work, f"{name}_{task}")
            return {**got, "status": "TIMEOUT", "failed": [], "trace": None}
        return _task(work, f"{name}_{task}")

    none = {"status": "-", "log": None, "failed": [], "trace": None, "errors": [],
            "xfill": [], "winner": ""}
    prv = sby("prove")
    bmc = sby("bmc") if prv["status"] not in ("PASS", "FAIL", "ERROR") else none
    out = Proof(module, pname, "unknown", log=prv["log"], bmc_depth=budget.depth,
                cover_depth=budget.cover, timeout=budget.timeout, engine=budget.engine,
                xfill=prv["xfill"] or bmc["xfill"])
    xnote = (f"; {len(out.xfill)} variable select(s) can index past their vector, read as "
             f"free values: {', '.join(out.xfill[:6])}" if out.xfill else "")
    il = next((d for d in (work / f"{name}_{t}" / "model" / "design.il"
                           for t in ("prove", "bmc")) if d.is_file()), None)
    if il is not None:  # what the verdict rests on, from the design the engines read
        il_text = il.read_text(errors="replace")
        out.assumptions = assumptions_of(il_text, il.parent.parent / "src")
        out.not_compiled, out.part = compiled_part(props.path, il_text, il.parent.parent / "src")
        if not defines:  # once per point: the fairness pass adds no checker state
            out.unreset = unreset_registers(il, budget.reset if has_reset or not header
                                            else None, tool)
    rnote = (f"; checker state a reset does not define: {', '.join(out.unreset[:6])}"
             + (" …" if len(out.unreset) > 6 else "") if out.unreset else "")
    xnote += rnote
    for t in (prv, bmc):
        if t["status"] == "FAIL":
            out.status = "counterexample"
            out.failed = t["failed"]
            out.winner = t["winner"]
            if t["trace"]:
                dst = Path(workdir) / f"{slug}.cex.vcd"
                shutil.copyfile(t["trace"], dst)
                out.trace = str(dst)
                out.trace_cmd = trace_command(dst, t["log"])
            out.log = t["log"]
            out.detail = ("fails " + ", ".join(_short(f) for f in t["failed"])
                          + (f"; trace {out.trace}" if out.trace else "")
                          + (f"; show it: {out.trace_cmd}" if out.trace_cmd else "") + xnote)
            return out
    if "ERROR" in (bmc["status"], prv["status"]):
        out.status = "error"
        errs = prv["errors"] or bmc["errors"]
        detail = "; ".join(errs[:3]) or f"sby error, see {prv['log'] or bmc['log']}"
        if any(_XMSG in e for e in errs):
            detail += (" (x bits left after the variable selects were made free; selects "
                       f"past their vector: {', '.join(out.xfill) or 'none found'}; the "
                       "x comes from another construct: an 'x assignment or an undriven "
                       "net, see model/design_aiger.log)")
        out.detail = detail
        return out
    budget_note = (f"engine {budget.engine}, depth {budget.depth}, cover depth "
                   f"{budget.cover}, timeout {budget.timeout} s")
    if prv["status"] == "PASS":
        out.winner = prv["winner"]
        # a proof under assumptions that rule out every transfer holds vacuously: the
        # checkers' cover statements must be reachable
        cov = covers(work, work / f"{name}_prove" / "model" / "design.il", budget, tool)
        out.cover = cov["status"]
        n_cov = len(cov.get("reached", []))
        out.covers_reached = n_cov
        engine = out.winner or ENGINES[budget.engine][0][0]
        out.covers_total = n_cov + len(cov.get("unreached", []))
        n_asm = len(out.assumptions)
        if cov["status"] == "PASS" and (n_cov or not n_asm):
            out.status = "proven"
            out.detail = f"{engine}: holds in every reachable state; " + (
                f"{n_cov} cover statement(s) reached" if n_cov else
                "no assumption restricts the inputs; no cover statement, so whether the "
                "asserted behaviour is reachable was not checked"
            ) + xnote
        elif cov["status"] == "PASS":  # assumptions, and nothing shows they leave behaviour
            out.status = VACUITY_UNCHECKED
            out.detail = (f"{engine}: holds in every state its {n_asm} assumption(s) allow, "
                          "but there is no cover statement, so nothing shows they allow "
                          "any behaviour: not proven (vacuity unchecked; add a cover of "
                          "the behaviour the assertions are about)" + xnote)
        else:
            out.status = "unknown"
            miss = ", ".join(_short(u) for u in cov.get("unreached", [])) or cov["status"]
            out.detail = (f"{engine} passed, but cover {miss} not reached within "
                          f"{budget.cover} cycles ({budget_note}): the proof may hold "
                          "vacuously (assumptions too strong) or the cover needs more "
                          "cycles (cover_depth on the '// prove:' line or in study.toml "
                          "[prove])" + xnote)
    else:
        out.depth_reached = bmc_reached(bmc, budget.depth)
        out.detail = (f"{bound_text(bmc['status'], out.depth_reached, budget.depth)};"
                      f" proof {prv['status']} within {budget.timeout} s ({budget_note})"
                      + xnote)
        # a bounded result: does the bound reach the behaviour the assertions are about?
        # The covers are searched as for a proof (bounded by cover_depth and the timeout);
        # without a design to search them in they are "not searched", never 0 reached
        il = next((d for d in (work / f"{name}_{t}" / "model" / "design.il"
                               for t in ("bmc", "prove")) if d.is_file()), None)
        if il is not None:  # bmc passed, or timed out: the covers are bounded on their own
            cov = covers(work, il, budget, tool)
            out.cover = cov["status"]
            out.covers_reached = len(cov.get("reached", []))
            total = out.covers_reached + len(cov.get("unreached", []))
            out.covers_total = total
            out.detail += (f"; covers: {out.covers_reached} of {total} reached within "
                           f"{budget.cover} cycles" if total else "; no cover statement")
            if cov.get("unreached"):
                out.detail += (" (not reached: " + ", ".join(
                    _short(u) for u in cov["unreached"][:6]) + ")")
        else:
            out.detail += "; covers not searched (no design to search them in)"
    return out


_BMC3_FRAME = re.compile(r"engine_\d+: (\d+) \+ :")  # abc bmc3 -v: frame k done
_SMT_STEP = re.compile(r"Checking assertions in step (\d+)")  # smtbmc: step k started


def bmc_reached(task: dict[str, Any], asked: int) -> int:
    """Cycles a bounded check completed without a counterexample: all ``asked`` when it
    passed; else read from its log (abc bmc3 prints each frame it finishes, smtbmc each
    step it starts); 0 when none finished."""
    if task.get("status") == "PASS":
        return asked
    log = task.get("log")
    text = Path(log).read_text(errors="replace") if log and Path(log).is_file() else ""
    frames = [int(k) for k in _BMC3_FRAME.findall(text)]
    if frames:
        return min(asked, max(frames) + 1)
    steps = [int(k) for k in _SMT_STEP.findall(text)]
    return min(asked, max(steps)) if steps else 0  # the last step started did not finish


def bound_text(status: str, reached: int, asked: int) -> str:
    """What a bounded check showed: a pass to ``asked`` cycles, or how far it got."""
    if status == "PASS":
        return f"no counterexample within {asked} cycles (bmc PASS)"
    if reached:
        return (f"bmc {status} after {reached} of the {asked} cycles asked: no "
                f"counterexample in those {reached} only")
    return f"bmc {status}: no depth completed (of {asked} asked)"


_CHECK = re.compile(r'(  attribute \\src "[^"]*"\n)?  cell \$check (\S+)\n(.*?)\n  end\n', re.S)
_FRAME = re.compile(r"was asserted in frame (\d+)")
_OLD_CHECK = re.compile(r'(  attribute \\src "[^"]*"\n)?  cell \$(assert|assume|cover) (\S+)\n')
_SRC_LOC = re.compile(r'\\src "([^"|]*?):(\d+)(?:\.\d+)?(?:-(\d+)(?:\.\d+)?)?[|"]')


def _where(src: str, base: Path) -> tuple[Path | None, int, int]:
    """(file, first line, last line) of a yosys ``src`` attribute's first location."""
    m = _SRC_LOC.search(src + '"')
    if not m:
        return None, 0, 0
    p = Path(m.group(1))
    p = p if p.is_absolute() else (base / p).resolve()
    first = int(m.group(2))
    return p, first, int(m.group(3) or first)


def checks_of(il: str, base: Path) -> list[dict[str, Any]]:
    """The formal statements of a design (yosys RTLIL ``$check`` cells): ``{"flavor"
    (assert, assume, cover), "name", "file", "first", "last"}``; ``base`` is the
    directory the front end read the sources from (``src`` paths are relative to it)."""
    out = []
    for m in _CHECK.finditer(il):
        flavor = re.search(r'FLAVOR "(\w+)"', m.group(3))
        path, first, last = _where(m.group(1) or "", base)
        out.append({"flavor": flavor.group(1) if flavor else "", "name": m.group(2).lstrip("\\"),
                    "file": path, "first": first, "last": last})
    for m in _OLD_CHECK.finditer(il):  # the older formal cells, if a front end writes them
        path, first, last = _where(m.group(1) or "", base)
        out.append({"flavor": m.group(2), "name": m.group(3).lstrip("\\"), "file": path,
                    "first": first, "last": last})
    return out


def compiled_part(props: Path, il: str, base: Path) -> tuple[list[str], str]:
    """Which of the property file's labelled assertions (``label : assert``, read from the
    file's text) the proof's design ``il`` holds: the labels it does not hold, and a label
    for the verdict, ``"N of M assertions of <file> compiled"``, empty when all are. A
    generate branch or an ``ifdef`` can leave part of a file out at some points; the
    verdict then covers the compiled part only, and its name must say so."""
    text = _COMMENT.sub(" ", Path(props).read_text(errors="replace"))
    stated = list(dict.fromkeys(m.group(1) for m in _ASSERT_LABEL.finditer(text)))
    have = {c["name"].split(".")[-1] for c in checks_of(il, base)
            if c["flavor"] == "assert" and c["file"] is not None
            and c["file"].name == Path(props).name}
    missing = [n for n in stated if n not in have]
    if not missing:
        return [], ""
    return missing, (f"{len(stated) - len(missing)} of {len(stated)} assertions of "
                     f"{Path(props).name} compiled")


def assumptions_of(il: str, base: Path) -> list[dict[str, str]]:
    """The assumptions a proof of design ``il`` rests on (the generated reset assumptions
    left out): ``{"name", "where", "file", "lines"}`` (``by``, ``by_status`` are filled by
    :func:`comment_names`)."""
    out = []
    for c in checks_of(il, base):
        if c["flavor"] != "assume" or (c["file"] is not None and c["file"].name in _GENERATED):
            continue
        name = c["name"] if not c["name"].startswith("$") else f"(unnamed){c['name']}"
        out.append({"name": name,
                    "where": f"{c['file'].name}:{c['first']}" if c["file"] else "?",
                    "file": str(c["file"] or ""), "lines": f"{c['first']}-{c['last']}",
                    "by": "", "by_status": ""})
    return out


def unreset_registers(il_path: Path, reset: str | None, tool: dict[str, Any]) -> list[str]:
    """The registers of property files and ready-made checkers in the proof's design that
    hold their value through a reset: with ``reset`` at its active level (``rst_n`` low,
    ``!rst`` high), the register's next state is not decided (three-valued evaluation of
    the flattened design, :mod:`agentsparse.lint.xreset`) and depends on the register
    itself, so it can carry a value from before a mid-run reset. A register whose next
    state does not depend on itself (a one-cycle copy of a signal: ``busy_q <= busy``) is
    not listed; the cycle after reset refreshes it. Each as ``name (file:line)``. Empty
    when the module has no reset (``reset`` None) or the design cannot be read."""
    if reset is None or not tool.get("yosys"):
        return []
    from agentsparse.lint import cone, xreset

    out_json = il_path.with_name("asp_checker_state.json")
    p = launch.yosys(["-q", "-p", f"read_rtlil {il_path.name}; write_json {out_json.name}"],
                     exe=tool["yosys"], cwd=il_path.parent, timeout=600)
    if p.returncode != 0 or not out_json.is_file():
        return []
    mods = json.loads(out_json.read_text()).get("modules", {})
    if len(mods) != 1:  # the proof's design is flat
        return []
    mod = next(iter(mods.values()))
    base = il_path.parent.parent / "src"
    regs: dict[str, tuple[Path, int]] = {}
    for cname, cell in mod.get("cells", {}).items():
        if not xreset._SEQ.match(cell.get("type", "")):
            continue
        path, line, _ = _where(f'\\src "{cell.get("attributes", {}).get("src", "")}"', base)
        if path is None or path.name in _GENERATED:
            continue
        if path.name.endswith(SUFFIX) or path.parent == PROPS_DIR.resolve():
            regs[cname] = (path, line)
    if not regs:
        return []
    level = {reset[1:]: 1} if reset.startswith("!") else {reset: 0}
    if "rst_ni" in mod.get("ports", {}):  # the cell reset equals the reset (asp_prove_rst_ni)
        level["rst_ni"] = 0
    values = xreset.reset_values(mod, dict.fromkeys(regs, True), level)
    drivers = cone._drivers(mod)
    names: dict[int, str] = {}
    for n, v in mod.get("netnames", {}).items():
        if not v.get("hide_name"):
            for b in v["bits"]:
                if isinstance(b, int):
                    names.setdefault(b, n)
    # the checker bits a reset leaves undecided, and which of them each one's next state
    # reads (the combinational cone of its D bit, stopping at registers)
    loose: dict[int, str] = {}  # Q bit -> register cell
    for cname in regs:
        q = mod["cells"][cname].get("connections", {}).get("Q", [])
        for k, b in enumerate(q):
            if isinstance(b, int) and isinstance(values.get((cname, k)), frozenset):
                loose[b] = cname
    reads: dict[int, set[int]] = {}
    for b, cname in loose.items():
        conns = mod["cells"][cname].get("connections", {})
        d = conns.get("D", [])[conns.get("Q", []).index(b)]
        todo = [d] if isinstance(d, int) else []
        seen = set(todo)
        while todo:
            for i in (drivers.get(todo.pop()) or ("", []))[1]:
                if i not in seen:
                    seen.add(i)
                    todo.append(i)
        reads[b] = seen & set(loose)

    def holds(b: int) -> bool:  # b reads itself through undecided checker bits: state
        todo, seen = list(reads[b]), set(reads[b])
        while todo:
            x = todo.pop()
            if x == b:
                return True
            for y in reads[x] - seen:
                seen.add(y)
                todo.append(y)
        return False

    found: dict[str, str] = {}
    for b, cname in loose.items():
        if holds(b):  # a delay line (a shift register, busy_q <= busy) flushes instead
            reg = names.get(b, cname).split("[")[0]
            path, line = regs[cname]
            found.setdefault(reg, f"{reg} ({path.name}:{line})")
    return sorted(found.values())


_ASSERT_LABEL = re.compile(r"\b([A-Za-z_]\w*)\s*:\s*assert\b")
_TOKEN = re.compile(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)?")


def assertion_index(files: Iterable[PropFile]) -> dict[str, dict[str, int]]:
    """module -> {assertion label -> line} of each property file (the labels a
    naming comment may name)."""
    out: dict[str, dict[str, int]] = {}
    for pf in files:
        text = Path(pf.path).read_text(errors="replace")
        labels: dict[str, int] = {}
        for i, ln in enumerate(text.splitlines(), 1):
            for m in _ASSERT_LABEL.finditer(_COMMENT.sub(" ", ln)):
                labels.setdefault(m.group(1), i)
        out.setdefault(pf.module, {}).update(labels)
    return out


def _comment(file: str, lines: str) -> str:
    try:
        text = Path(file).read_text(errors="replace").splitlines()
        first, last = (int(x) for x in lines.split("-"))
    except (OSError, ValueError):
        return ""
    return " ".join(ln.split("//", 1)[1] for ln in text[first - 1:last] if "//" in ln)


def comment_names(proofs: Sequence[Proof], index: dict[str, dict[str, int]],
              files: dict[str, Path] | None = None) -> None:
    """Fill ``by`` and ``by_status`` of every assumption of ``proofs``: the assertion of
    another module the comment on the assumption's line names (``module.label``, or a
    bare label only one other module's file has) and that module's verdict in this run
    (``proven`` when all of its proofs here are; ``not run`` when it was not proven
    here). ``files``: module -> its property file, for the place printed."""
    verdict: dict[str, set[str]] = {}
    for p in proofs:
        verdict.setdefault(p.module, set()).add(p.status)
    for p in proofs:
        for a in p.assumptions:
            a["by"], a["by_status"] = "", ""
            for tok in _TOKEN.findall(_comment(a.get("file", ""), a.get("lines", ""))):
                mod, _, label = tok.rpartition(".")
                if mod:
                    hit = [mod] if mod != p.module and label in index.get(mod, {}) else []
                else:
                    hit = [m for m, labels in index.items() if m != p.module and tok in labels]
                if len(hit) == 1:
                    m, lab = hit[0], label or tok
                    where = files.get(m) if files else None
                    a["by"] = f"{m}.{lab}" + (f" ({Path(where).name}:{index[m][lab]})"
                                              if where else "")
                    got = verdict.get(m)
                    a["by_status"] = ("proven" if got == {"proven"} else
                                      "/".join(sorted(got)) if got else "not run")
                    break


def _one_cover(il: str, keep: str) -> str:
    """The design with cover ``keep`` turned into ``assert(!cond)`` (a bounded check that
    fails exactly when the cover is reached), the other covers and every assertion
    removed, the assumptions kept."""

    def rep(m: re.Match[str]) -> str:
        name, body = m.group(2), m.group(3)
        flavor = re.search(r'FLAVOR "(\w+)"', body)
        if flavor and flavor.group(1) == "assume":
            return m.group(0)
        if name != keep:
            return ""
        a = re.search(r"connect \\A (.*)", body)
        if a is None:
            return m.group(0)
        body = body.replace('FLAVOR "cover"', 'FLAVOR "assert"').replace(
            a.group(0), "connect \\A $asp_cover_n")
        inv = ("  wire $asp_cover_n\n  cell $not $asp_cover_inv\n    parameter \\A_SIGNED 0\n"
               "    parameter \\A_WIDTH 1\n    parameter \\Y_WIDTH 1\n"
               f"    connect \\A {a.group(1)}\n    connect \\Y $asp_cover_n\n  end\n")
        return inv + (m.group(1) or "") + f"  cell $check {name}\n{body}\n  end\n"

    # older formal cells, if a front end writes them: assertions and covers go too
    il = re.sub(r'(  attribute \\src "[^"]*"\n)?  cell \$(assert|cover|live|fair) \S+\n.*?\n'
                r"  end\n", "", il, flags=re.S)
    return _CHECK.sub(rep, il)


def covers(work: Path, design_il: Path, budget: Budget, tool: dict[str, Any]) -> dict[str, Any]:
    """Whether every cover statement is reachable within ``budget.cover`` cycles under the
    proof's assumptions. Each cover becomes ``assert(!cond)`` in a copy of the proof's
    design and ``abc bmc3`` searches for its failure, the step it fails at being the step
    the cover is reached (sby's own cover mode runs z3, which on the engine study's
    ``spa_rank`` did not finish step 2 in 15 minutes, where bmc3 reaches every cover in
    under a second). Returns ``{"status": PASS|FAIL|ERROR, "reached", "unreached",
    "steps"}``; PASS when every cover is reached (or there is none)."""
    if not design_il.is_file():
        return {"status": "ERROR", "reached": [], "unreached": [], "steps": {}}
    il = design_il.read_text(errors="replace")
    names = [m.group(2) for m in _CHECK.finditer(il) if 'FLAVOR "cover"' in m.group(3)]
    if not names:
        return {"status": "PASS", "reached": [], "unreached": [], "steps": {}}
    cdir = work / "covers"
    cdir.mkdir(exist_ok=True)

    def one(i_name: tuple[int, str]) -> tuple[str, int | None, str]:
        i, cname = i_name
        (cdir / f"c{i}.il").write_text(_one_cover(il, cname))
        (cdir / f"c{i}.sby").write_text(
            f"[options]\nmode bmc\ndepth {budget.cover}\nvcd_sim on\ntimeout "
            f"{budget.timeout}\n\n[engines]\nabc bmc3\n\n[script]\nread_rtlil c{i}.il\n\n"
            f"[files]\nc{i}.il\n")
        r = launch.sby(["-f", f"c{i}.sby"], python_exe=tool["python"], exe=tool["sby"],
                       cwd=cdir, timeout=budget.timeout + 120)
        text = (cdir / f"c{i}" / "logfile.txt").read_text(errors="replace") \
            if (cdir / f"c{i}" / "logfile.txt").is_file() else r.output
        done = _DONE.findall(text)
        frame = _FRAME.findall(text)
        status = "TIMEOUT" if r.timed_out else (done[-1] if done else "ERROR")
        return cname, int(frame[-1]) if frame else None, status

    with ThreadPoolExecutor(max_workers=min(8, len(names))) as pool:
        results = list(pool.map(one, enumerate(names)))
    steps = {n: f for n, f, _ in results if f is not None}
    reached = [n for n, f, st in results if f is not None or st == "FAIL"]
    unreached = [n for n in names if n not in reached]
    errors = [n for n, f, st in results if st == "ERROR" and f is None]
    status = "PASS" if not unreached else ("ERROR" if errors and len(errors) == len(unreached)
                                           else "FAIL")
    return {"status": status, "reached": reached, "unreached": unreached, "steps": steps}


def trace_command(vcd: Path, log: str | None = None) -> str:
    """The ``asp trace`` command that prints a counterexample around its failing cycle:
    a sby trace ends at the cycle an assertion fails, so the window is its end."""
    return f"asp trace {vcd} --around end"


def _slug(pname: str) -> str:
    """A directory name for a point (a long one, such as a ROM's contents, hashed)."""
    slug = re.sub(r"[^A-Za-z0-9_.=-]+", "_", pname)
    if len(slug) <= 80:
        return slug
    import hashlib

    return slug[:60] + "-" + hashlib.sha1(pname.encode()).hexdigest()[:12]


def _short(name: str) -> str:
    """``asp_fifo.\\u_order_chk.a_in_order`` -> ``u_order_chk.a_in_order``."""
    parts = name.replace("\\", "").split(".")
    return ".".join(parts[1:]) if len(parts) > 1 else name


def record_proofs(rec: Any, proofs: Sequence[Proof], tool: dict[str, Any]) -> list[str]:
    """One ``formal`` record per verdict through a ``flow.records.Recorder`` (a proof
    that broke is not recorded); returns the ids written."""
    ver = versions(tool)
    ids = []
    for p in proofs:
        if p.status not in VERDICTS:
            continue
        metrics = {k: (int(p.status == k), "count") for k in VERDICTS}
        if p.depth_reached is not None:  # the bounded check ran: how far it got
            metrics["depth_reached"] = (p.depth_reached, "cycles")
        metrics.update(depth=(p.bmc_depth, "cycles"), cover_depth=(p.cover_depth, "cycles"),
                       timeout_s=(p.timeout, "s"), seconds=(p.seconds, "s"),
                       assertions_failed=(len(p.failed), "count"),
                       assumptions=(len(p.assumptions), "count"),
                       checker_regs_unreset=(len(p.unreset), "count"))
        searched = p.cover != "-"
        if searched:  # a 0 here means unreachable within the bound; unsearched: no metric
            metrics["covers_reached"] = (p.covers_reached, "count")
            if p.covers_total is not None:
                metrics["covers_total"] = (p.covers_total, "count")
        extra = {k: _scalar(v) for k, v in p.params.items()}
        tools_ = {**ver, "engine": p.engine, **({"verdict_engine": p.winner} if p.winner else {}),
                  **({"fairness_pass": p.fair} if p.fair != "-" else {}),
                  **({} if searched or p.status == "counterexample"
                     else {"covers": "not searched"})}
        # ok: the proof passed, with or without a witness for its assumptions (the count
        # says which); a proof without a verdict (timed out, a cover not reached) is not ok
        r = rec.add(link="function", tier="formal", ok=p.status in ("proven", VACUITY_UNCHECKED),
                    unit=p.module, metrics=metrics, tools=tools_, params_extra=extra,
                    artifacts=[a for a in (p.trace,) if a],
                    # a verdict of part of the file says so (compiled_part)
                    note=(f"{p.status}" + (f" ({p.part})" if p.part else "")
                          + f": {p.detail}{assumption_note(p)}")[:600])
        if r:
            ids.append(r["id"])
    return ids


def record_verdict(r: dict[str, Any]) -> str | None:
    """The verdict a ``formal`` record holds: :func:`agentsparse.results.query.formal_verdict`
    (in ``results`` so that every reader of records applies the one rule)."""
    from agentsparse.results.query import formal_verdict

    return formal_verdict(r)


def assumption_note(p: Proof, limit: int = 8) -> str:
    """``; N assumption(s): ...; named by comment as another module's assertion (not
    checked): ...`` for a verdict's line and record note (empty without assumptions)."""
    if not p.assumptions:
        return ""
    named = [a for a in p.assumptions if a.get("by")]
    out = f"; {len(p.assumptions)} assumption(s): " + ", ".join(
        a["name"] for a in p.assumptions[:limit]) + (
        f" and {len(p.assumptions) - limit} more" if len(p.assumptions) > limit else "")
    if named:
        out += ("; named by comment as another module's assertion (not checked: the "
                "statements are not compared): " + ", ".join(
                    f"{a['name']} -> {a['by'].split(' ')[0]} (that module {a['by_status']} "
                    "in this run)" for a in named[:limit]))
    return out


def _scalar(v: str) -> int | str:
    try:
        return int(v, 0)
    except ValueError:
        return v


def run(root: str | Path | None = None, module: str | None = None, *,
        overrides: dict[str, Any] | None = None, library: bool = False,
        depth: int | None = None, timeout: int | None = None,
        cover_depth: int | None = None, engine: str | None = None,
        clock: str | None = None, reset: str | None = None,
        default_timeout: int = 300, jobs: int | None = None, unit: str | None = None,
        harness: str | None = None,
        echo: Callable[[str], None] | None = print,
        incdirs: Sequence[Path] | None = None,
        workdir: Path | None = None, recorder: Any = None) -> dict[str, Any]:
    """Prove the property files of a study (or, with ``library``, of the harness library),
    all of them or those of ``module``. ``ok`` is False on a counterexample or an error;
    ``unknown`` lists the proofs that ended without a verdict; ``skipped`` is set when no
    property file applies or a tool is absent. The budget of each proof is resolved as the
    module docstring says (``depth`` .. ``reset`` here are the command's flags, None when
    not given). ``recorder`` (a ``flow.records.Recorder``): one ``formal`` record per
    verdict."""
    say = echo or (lambda s: None)
    flags = check_budget({"depth": depth, "timeout": timeout, "cover_depth": cover_depth,
                          "engine": engine, "clock": clock, "reset": reset}, "asp prove")
    study_b: dict[str, Any] = {}
    designed: set[str] = set()  # the design's modules (a study's closure, a harness's rtl)
    if library:
        files = library_props()
        from agentsparse.harness import lib

        def design_of(m: str) -> list[Path]:
            # the module and the library cells it instantiates (asp_fx_stream: a vendored
            # unit); a vendored cell with a property file of ours (fx_recip) and its closure
            if m in lib.SOURCES:
                return lib.with_library([lib.SOURCES[m]])
            kind, path = lib.vendored().get(m, ("", None))
            return lib.with_library([path]) if kind == "module" and path else []
        inc: list[Path] = []

        def setup(point: dict[str, str]) -> tuple[list[Path], dict[str, str]]:
            # ``NAME=lib:<path>``: a file of the library (the ROM a vendored cell reads),
            # as the absolute path of this installation (lib.param_value)
            return inc, {k: str(lib.param_value(v)) for k, v in point.items()}

        build = Path(workdir) if workdir else Path.cwd() / "build" / "prove-library"
        label = "harness library"
    elif harness:  # a harness's own modules (harness/<name>/fv; the operator's sequencer)
        from agentsparse import study as study_mod
        from agentsparse.harness.memory_path.model import config as mp_config
        from agentsparse.harness.operator.model import config as op_config

        files, design_of, inc = harness_props(harness)
        rtl = Path(__file__).resolve().parents[1] / "harness" / harness / "rtl"
        designed = {p.stem for p in rtl.glob("*.sv")}
        build = Path(workdir) if workdir else Path.cwd() / "build" / f"prove-{harness}"
        hw_names = set(mp_config.PARAMS) | set(op_config.PARAMS)

        def setup(point: dict[str, str]) -> tuple[list[Path], dict[str, str]]:
            """A point naming harness parameters is proven on the
            headers rendered at it (``operator/model/config.py::emit``), first on the
            include path; its other names stay module parameters. The point is the proof's
            name (``module [NAME=V,...]``), so a proof at a smaller point is never read as
            one of the shipped header."""
            sets = study_mod.parse_sets([f"{k}={v}" for k, v in point.items()
                                         if k in hw_names])
            if not sets:
                return inc, point
            gen = build / "points" / _slug(point_name(point)) / "gen"
            op_config.emit(gen, sets)
            return [gen, *inc], {k: v for k, v in point.items() if k not in hw_names}

        label = f"harness {harness}"
    else:
        from agentsparse import study as study_mod
        from agentsparse.flow import params
        from agentsparse.flow.hls import has_rtl_view as hls_view
        from agentsparse.flow.regress import design_sources, module_closure

        st = study_mod.load(root)
        if st.flavor != "rtl" and not hls_view(st.root):
            return {"ok": False, "error": "asp prove runs on rtl-flavor studies (an hls "
                    "study needs its wrapper hw/rtl/<top>.sv)"}
        study_b = study_budget(st.raw, f"{st.root / 'study.toml'} [prove]")
        root_p = st.root
        ov = dict(overrides or {})
        pt = params.point_name(ov)
        if incdirs is None:
            gen_dir = (root_p / params.HEADER["rtl"].parent if not ov
                       else build_root(root_p) / pt / "gen")
            params.mirror_check(root_p, "rtl", ov, gen_dir)
            committed = root_p / params.HEADER["rtl"].parent
            incdirs = [gen_dir, *([committed] if gen_dir != committed else [])]
        inc = list(incdirs)
        srcs = design_sources(root_p)
        inside = {p.stem for p in module_closure(root_p / "hw" / "rtl", unit or st.top)}
        designed = set(inside)
        files = [p for p in study_props(root_p) if p.module in inside]
        design_of = lambda m: srcs  # noqa: E731
        study_names = set(params.effective(root_p, ov))

        def setup(point: dict[str, str]) -> tuple[list[Path], dict[str, str]]:
            """The include path and module parameters of one ``// prove:`` point."""
            sets = study_mod.parse_sets([f"{k}={v}" for k, v in point.items()
                                         if k in study_names])
            if not sets:
                return inc, point
            ov2 = {**ov, **sets}
            gen2 = build_root(root_p) / params.point_name(ov2) / "gen"
            params.mirror_check(root_p, "rtl", ov2, gen2)
            committed = root_p / params.HEADER["rtl"].parent
            return [gen2, committed], {k: v for k, v in point.items()
                                       if k not in study_names}

        build = Path(workdir) if workdir else build_root(root_p) / pt / "prove"
        label = f"study {st.name} point {pt}"
    # the assertions an assumption's comment may name: every property file of the scope
    # (and the library's), whether or not this run proves it
    scope = {pf.module: pf for pf in (*files, *([] if library else library_props()))}
    no_props = sorted(designed - set(scope)) if module is None else []
    if module is not None:
        files = [p for p in files if p.module == module]
    if not files:
        where = "harness/lib/fv" if library else str(STUDY_FV)
        why = (f"no property file for {module} ({where}/{module}{SUFFIX})" if module
               else f"no property files ({where}/<module>{SUFFIX})")
        return {"ok": True, "skipped": True, "error": why, "proofs": []}
    tool = tools()
    if not tool["ok"]:
        return {"ok": True, "skipped": True, "error": f"missing {tool['missing']}",
                "proofs": []}
    n_jobs = jobs or int(study_b.get("jobs", 1))
    base = Budget(timeout=default_timeout).over({k: v for k, v in study_b.items()
                                                 if k in BUDGET_KEYS})
    jobs_list: list[tuple[PropFile, dict[str, str], Budget]] = []
    proofs: list[Proof] = []
    for pf in files:
        if not design_of(pf.module):
            proofs.append(Proof(pf.module, "-", "error", f"no source for {pf.module}"))
            continue
        for i, point in enumerate(pf.points or [{}]):
            jobs_list.append((pf, point, base.over(pf.budget_of(i)).over(flags)))
    # the budgets the proofs run under (a file's '// prove:' lines over the default)
    used = list(dict.fromkeys(b for _, _, b in jobs_list)) or [base.over(flags)]
    own = sorted({f"{pf.module} [{point_name(pt)}]: {_fmt(b)}" for pf, pt, b in jobs_list
                  if b != base.over(flags)})
    say(f"── prove {label}: {len(files)} property file(s); budget "
        + (_fmt(used[0]) if len(used) == 1 else
           f"{_fmt(base.over(flags))} (default), and from the files' '// prove:' lines "
           + "; ".join(own))
        + (" (study.toml [prove])" if study_b else "")
        + (f"; flags {_fmt_items(flags)}" if flags else "")
        + (f"; {n_jobs} at once" if n_jobs > 1 else ""))

    def one(job: tuple[PropFile, dict[str, str], Budget]) -> Proof:
        pf, point, bud = job
        point_inc, gparams = setup(point)
        pr = prove_one(pf.module, pf, design_of(pf.module), point_inc, point,
                       build / pf.module, tool=tool, module_params=gparams, budget=bud)
        say(f"  {pr.status.upper():<14} {pf.module} [{pr.point}"
            + (f": {pr.part}" if pr.part else "") + f"] {pr.seconds} s: {pr.detail}"
            + (f"; NOT compiled at this point: {', '.join(pr.not_compiled)}"
               if pr.not_compiled else ""))
        return pr

    if n_jobs > 1 and len(jobs_list) > 1:
        with ThreadPoolExecutor(max_workers=n_jobs) as pool:
            proofs += list(pool.map(one, jobs_list))
    else:
        proofs += [one(j) for j in jobs_list]
    comment_names(proofs, assertion_index(scope.values()),
                  {m: pf.path for m, pf in scope.items()})
    counts = {s: sum(1 for p in proofs if p.status == s) for s in STATUSES}
    asm = {"assumptions": sum(len(p.assumptions) for p in proofs),
           "named_by_comment": sum(1 for p in proofs for a in p.assumptions if a.get("by")),
           "checker_regs_unreset": sum(len(p.unreset) for p in proofs)}
    rests = [p for p in proofs if p.assumptions or p.unreset]
    if rests:
        say(f"── what the verdicts rest on: {asm['assumptions']} assumption(s), "
            f"{asm['named_by_comment']} named by comment as another module's assertion "
            f"(not checked); {asm['checker_regs_unreset']} checker register(s) "
            "a reset does not define")
    for p in rests:
        say(f"  {p.module} [{p.point}] ({p.status}){assumption_note(p, limit=1000)[1:]}"
            + (f"; checker state a reset does not define: {', '.join(p.unreset)}"
               if p.unreset else ""))
    if no_props:
        say(f"── modules with no property file (no proof of their own): {', '.join(no_props)}")
    summary = {"proofs": [asdict(p) for p in proofs], "counts": counts,
               "assumptions": asm, "no_property_file": no_props,
               "budget": asdict(base), "flags": flags}
    build.mkdir(parents=True, exist_ok=True)
    (build / "summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    records = record_proofs(recorder, proofs, tool) if recorder is not None else []
    say(f"PROVE: {counts['proven']} proven, {counts[VACUITY_UNCHECKED]} vacuity unchecked, "
        f"{counts['counterexample']} counterexample, {counts['unknown']} unknown (no "
        f"verdict), {counts['error']} error of {len(proofs)}"
        f" (summary {build / 'summary.json'}"
        + (f"; {len(records)} formal record(s)" if recorder is not None else "") + ")")
    # ``unknown``: every proof that is neither proven nor failed (a gap, exit 3)
    return {"ok": not (counts["counterexample"] or counts["error"]),
            "unknown": [f"{p.module} [{p.point}]" + ("" if p.status == "unknown"
                                                     else f" ({p.status})")
                        for p in proofs if p.status in NO_VERDICT],
            "summary": str(build / "summary.json"), "records": records, **summary}


def _fmt(b: Budget) -> str:
    return (f"depth {b.depth}, cover depth {b.cover}, timeout {b.timeout} s, engine "
            f"{b.engine}" + (f", clock {b.clock}" if b.clock != "clk" else "")
            + (f", reset {b.reset}" if b.reset != "rst_n" else ""))


def _fmt_items(items: dict[str, Any]) -> str:
    return ", ".join(f"{k}={v}" for k, v in items.items())


__all__ = ["BUDGET_KEYS", "ENGINES", "Budget", "BudgetError", "PropFile", "Proof",
           "check_budget", "checkers", "library_props", "parse", "prove_one", "run",
           "sim_sources", "study_budget", "study_props", "tools", "trace_command",
           "xfill_selects"]
