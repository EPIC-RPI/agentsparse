"""Arithmetic-cell library and contract (docs/contracts/harness.md, section "replay").

A cell is three files that must agree:

- ``<name>.sv``: the module, combinational (``a, b -> y``) or pipelined
  (``clk, rst_n, in_valid, a, b -> out_valid, y`` with ``localparam int LATENCY``);
- ``<name>.toml``: the sidecar metadata (operation, widths, latency, description, source);
- the twin named in the sidecar (``twin = "module:function"``): a vectorized NumPy
  ``numerical(a, b, **params)`` that is bit-accurate.

The library cells live in ``rtl/`` with their twins in ``model/``. A study supplies its own
cell by passing the path of its sidecar wherever a cell name is accepted.

**Twin import (one convention, also used by the injector).** ``module`` is imported with
the enclosing study's ``model/`` directory and the sidecar's own directory first on the
import path, so a study twin is ``twin = "my_cell:numerical"`` for ``model/my_cell.py``.
The older ``"file.py:function"`` form (relative to the sidecar) still loads, and
:func:`twin_import` turns either form into the ``module:function`` plus search directories
the injector is given (``asp replay eval``).

**Cell parameters.** ``[params]`` in the sidecar lists the cell's parameters with their
defaults. A name that is also a ``parameter int`` of the module (other than ``W``) is
*settable*: :meth:`Cell.bind` takes its value from a parameter set (a study's effective
``config.PARAMS`` with ``--set``; ``params_from = {C = "C_SM"}`` reads it under another
name), the harness passes it to the module (``#(.K(6))``) and to the twin as a keyword
(``numerical(a, b, K=6)``), and every record carries it in ``params``. Any other
``[params]`` entry is a fixed constant of the cell, recorded but never passed.

```python
from agentsparse.harness import cells
cell = cells.load("mul_trunc6")            # or cells.load("path/to/my_cell.toml")
cells.check(cell)                          # drift check: names, widths, latency agree
report = cells.characterize(cell)          # exhaustive at 8x8, sampled above
verdict = cells.rtl_check(cell, "/abs/build/dir")   # twin vs RTL, exhaustive at 8x8
```

The catalogue (every library cell at its catalogue points, errors, and FPGA cost from
records) is :mod:`agentsparse.harness.cells.catalogue`, printed by
``python -m agentsparse.harness.cells``; see ``README.md`` beside this file.
"""

from __future__ import annotations

import dataclasses
import functools
import importlib
import importlib.util
import inspect
import re
import sys
import tomllib
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np

LIB_DIR = Path(__file__).resolve().parent
RTL_DIR = LIB_DIR / "rtl"
OPS: dict[str, Callable[[np.ndarray, np.ndarray], np.ndarray]] = {
    "mul": lambda a, b: a * b,
    "add": lambda a, b: a + b,
}
EXACT_BASELINE = {"mul": "mul_exact", "add": "add_exact"}
REQUIRED_META = ("name", "op", "class", "signed", "widths", "latency", "twin", "description",
                 "source")


class CellError(ValueError):
    """A cell's files are missing or disagree with each other."""


@dataclass(frozen=True)
class Cell:
    name: str
    op: str
    cls: str
    signed: bool
    w_a: int
    w_b: int
    w_y: int
    latency: int
    description: str
    source: str
    sv: Path
    meta_path: Path
    twin_ref: str
    numerical: Callable[..., np.ndarray] = field(repr=False, compare=False)
    references: tuple[str, ...] = ()
    params: dict[str, Any] = field(default_factory=dict, compare=False)
    # Settable parameters (module parameters listed in [params]), in sidecar order.
    tunable: tuple[str, ...] = ()
    # Parameter-set names a settable parameter is read under (sidecar ``params_from``).
    params_from: dict[str, str] = field(default_factory=dict, compare=False)
    # The twin as imported, before binding (``numerical`` is it with ``point`` applied).
    twin: Callable[..., np.ndarray] | None = field(default=None, repr=False, compare=False)

    @property
    def combinational(self) -> bool:
        return self.latency == 0

    @property
    def point(self) -> dict[str, Any]:
        """The settable parameters and their values (empty for a cell without any)."""
        return {k: self.params[k] for k in self.tunable}

    @property
    def label(self) -> str:
        """``name`` or ``name[K=6,C=33]``: the cell at its parameter point."""
        pt = self.point
        return self.name + ("[" + ",".join(f"{k}={v}" for k, v in pt.items()) + "]"
                            if pt else "")

    @property
    def slug(self) -> str:
        """``label`` usable in a directory name."""
        return self.name + "".join(f"_{k}{v}" for k, v in self.point.items())

    def bind(self, values: Mapping[str, Any] | None = None, **kw: Any) -> Cell:
        """This cell with its settable parameters taken from ``values`` (and ``kw``); names
        it does not have are ignored, so a whole parameter set can be passed. A value must
        be an integer (module parameters are ``int``)."""
        given = {**(values or {}), **kw}
        new = dict(self.params)
        for name in self.tunable:
            key = self.params_from.get(name, name)
            if key in given or name in given:
                v = given[key] if key in given else given[name]
                integral = isinstance(v, int | np.integer) or (
                    isinstance(v, float) and v.is_integer())
                if isinstance(v, bool) or not integral:
                    raise CellError(f"{self.name}: parameter {name} = {v!r} is not an integer")
                new[name] = int(v)
        if new == self.params:
            return self
        twin = self.twin or self.numerical
        bound = functools.partial(twin, **{k: new[k] for k in self.tunable})
        return dataclasses.replace(self, params=new, numerical=bound)

    @property
    def baseline(self) -> str:
        """Name of the exact cell this one is compared against."""
        return EXACT_BASELINE[self.op]

    def exact(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """The exact result of the cell's operation (the reference for error metrics)."""
        return OPS[self.op](np.asarray(a, dtype=np.int64), np.asarray(b, dtype=np.int64))

    def input_range(self, which: str) -> tuple[int, int]:
        w = self.w_a if which == "a" else self.w_b
        return (-(1 << (w - 1)), (1 << (w - 1)) - 1) if self.signed else (0, (1 << w) - 1)


def names() -> list[str]:
    """Names of the library cells."""
    return sorted(p.stem for p in RTL_DIR.glob("*.toml"))


SIDECAR_SKIP_FILES = ("study.toml", "ruff.toml", "pyproject.toml")


def sidecars(root: str | Path) -> list[tuple[Path, dict[str, Any]]]:
    """Every cell sidecar under ``root``, sorted by path: ``(path, its TOML)``. The one
    finder (the dossier, the design browser's evidence and arithmetic pages use it). A
    sidecar is a ``.toml`` holding a string ``name``, an ``op`` and a ``twin`` (the fields
    a cell is known by; :data:`REQUIRED_META`); directories named ``build`` and hidden
    ones (``.git``) are skipped at any depth, and so are ``study.toml``, ``ruff.toml``,
    ``pyproject.toml`` and files that do not parse."""
    base = Path(root)
    out: list[tuple[Path, dict[str, Any]]] = []
    for p in sorted(base.rglob("*.toml")):
        rel = p.relative_to(base).parts
        if p.name in SIDECAR_SKIP_FILES or any(x == "build" or x.startswith(".")
                                               for x in rel[:-1]):
            continue
        try:
            meta = tomllib.loads(p.read_text())
        except (OSError, tomllib.TOMLDecodeError, UnicodeDecodeError):
            continue
        if isinstance(meta.get("name"), str) and "op" in meta and "twin" in meta:
            out.append((p, meta))
    return out


def twin_search(meta_path: Path) -> list[Path]:
    """Directories put first on the import path for a cell's twin: the enclosing study's
    ``model/`` (when the sidecar is inside a study) and the sidecar's own directory. Empty
    for the library cells (their twins are package modules)."""
    meta_path = meta_path.resolve()
    if meta_path.is_relative_to(LIB_DIR):
        return []
    out: list[Path] = []
    for d in [meta_path.parent, *meta_path.parents]:
        if (d / "study.toml").is_file():
            if (d / "model").is_dir():
                out.append(d / "model")
            break
    if meta_path.parent not in out:
        out.append(meta_path.parent)
    return out


def twin_import(cell: str | Path | Cell) -> tuple[str, list[Path]]:
    """``(module:function, search directories)`` of a cell's twin, in the one form every
    consumer uses: the injector imports ``module`` with the directories on its path. A
    ``file.py:function`` twin becomes ``<file stem>:function`` with the file's directory
    first."""
    c = load(cell)
    target, _, func = c.twin_ref.rpartition(":")
    search = twin_search(c.meta_path)
    if target.endswith(".py"):
        path = (c.meta_path.parent / target).resolve()
        return f"{path.stem}:{func}", [path.parent, *[d for d in search if d != path.parent]]
    return c.twin_ref, search


def _import_twin(ref: str, base: Path, search: list[Path] | None = None
                 ) -> Callable[..., np.ndarray]:
    target, _, func = ref.rpartition(":")
    if not target or not func:
        raise CellError(f"twin {ref!r}: expected 'module:function' or 'file.py:function'")
    if target.endswith(".py"):
        path = (base / target).resolve()
        spec = importlib.util.spec_from_file_location(f"_cell_twin_{path.stem}", path)
        if spec is None or spec.loader is None or not path.is_file():
            raise CellError(f"twin file {path} not found")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    else:
        for d in reversed(search or []):
            if str(d) not in sys.path:
                sys.path.insert(0, str(d))
        try:
            module = importlib.import_module(target)
        except ImportError as exc:
            where = ", ".join(str(d) for d in search or []) or "the package"
            raise CellError(f"twin {ref!r}: cannot import {target!r} (searched {where} "
                            f"first): {exc}") from exc
    try:
        return getattr(module, func)
    except AttributeError as exc:
        raise CellError(f"twin {ref!r}: no function {func!r}") from exc


@cache
def _load(meta_path: Path) -> Cell:
    try:
        meta = tomllib.loads(meta_path.read_text())
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise CellError(f"{meta_path}: {exc}") from exc
    missing = [k for k in REQUIRED_META if k not in meta]
    if missing:
        raise CellError(f"{meta_path}: missing fields {missing}")
    if meta["op"] not in OPS:
        raise CellError(f"{meta_path}: op must be one of {sorted(OPS)}")
    widths = meta["widths"]
    sv = meta_path.with_name(meta.get("rtl", f"{meta['name']}.sv"))
    params = dict(meta.get("params", {}))
    module_params = _module_params(sv.read_text()) if sv.is_file() else {}
    tunable = tuple(k for k in params if k in module_params and k != "W")
    params_from = {str(k): str(v) for k, v in dict(meta.get("params_from", {})).items()}
    twin = _import_twin(meta["twin"], meta_path.parent, twin_search(meta_path))
    return Cell(
        name=meta["name"],
        op=meta["op"],
        cls=meta["class"],
        signed=bool(meta["signed"]),
        w_a=int(widths["a"]),
        w_b=int(widths["b"]),
        w_y=int(widths["y"]),
        latency=int(meta["latency"]),
        description=meta["description"].strip(),
        source=meta["source"],
        sv=sv,
        meta_path=meta_path,
        twin_ref=meta["twin"],
        numerical=twin,
        references=tuple(meta.get("references", ())),
        params=params,
        tunable=tunable,
        params_from=params_from,
        twin=twin,
    )


def load(cell: str | Path | Cell, params: Mapping[str, Any] | None = None) -> Cell:
    """A library cell by name, or a study's cell by the path of its ``.toml`` sidecar;
    with ``params``, bound to them (:meth:`Cell.bind`)."""
    if isinstance(cell, Cell):
        return cell.bind(params) if params else cell
    text = str(cell)
    path = Path(text) if text.endswith(".toml") else RTL_DIR / f"{text}.toml"
    if not path.is_file():
        raise CellError(f"no cell {text!r} (library cells: {', '.join(names())})")
    c = _load(path.resolve())
    return c.bind(params) if params else c


_PARAM = re.compile(r"(?<![\w])parameter\s+int\s+(\w+)\s*=\s*([^,;\n]+?)\s*(?=,)")


def include_dirs(cell: Cell) -> list[Path]:
    """Include directories a cell's RTL needs: ``gen/`` beside it when present (a study
    cell in ``hw/rtl/`` takes its defaults from the study's generated ``params.svh``)."""
    gen = cell.sv.parent / "gen"
    return [gen] if gen.is_dir() else []


def _default(expr: str, cell: Cell) -> int | None:
    """The value of a parameter default: a number, or a ```MACRO`` defined in a header of
    :func:`include_dirs`; ``None`` when neither."""
    expr = expr.strip()
    if re.fullmatch(r"-?\d+", expr):
        return int(expr)
    m = re.fullmatch(r"`(\w+)", expr)
    if not m:
        return None
    for d in include_dirs(cell):
        for h in sorted(d.glob("*.svh")):
            found = re.search(rf"^\s*`define\s+{m.group(1)}\s+(-?\d+)\b", h.read_text(),
                              re.MULTILINE)
            if found:
                return int(found.group(1))
    return None


def _module_params(text: str) -> dict[str, str]:
    """``{name: default expression}`` of the ``parameter int`` entries (not localparams)
    of the module's parameter list."""
    code = re.sub(r"/\*.*?\*/", " ", text, flags=re.DOTALL)
    code = re.sub(r"//[^\n]*", "", code)
    m = re.search(r"\bmodule\s+\w+\s*#\s*\((.*?)\)\s*\(", code, re.DOTALL)
    head = m.group(1) + "," if m else ""
    return {m.group(1): m.group(2).strip() for m in _PARAM.finditer(head)}


# ── drift check ─────────────────────────────────────────────────────────────────────────

_EXPR = re.compile(r"^[\dW+\-*/() ]+$")


def _sv_int(expr: str, w: int) -> int:
    """Evaluate a width expression such as ``2 * W`` from a parameter port list."""
    expr = expr.strip()
    if not _EXPR.match(expr):
        raise CellError(f"cannot evaluate width expression {expr!r}")
    return int(eval(expr.replace("W", str(w)), {"__builtins__": {}}))  # noqa: S307 (filtered)


def check(cell: str | Path | Cell) -> list[str]:
    """Problems where the module, sidecar and twin disagree (empty when consistent).

    Checked: module name = file stem = sidecar name = twin ``NAME``; the ``W`` default and
    ``OUT_W`` equal the sidecar widths and the twin's ``W_A``/``W_B``/``W_Y``; the port shape
    matches the latency (combinational: no ``clk``; pipelined: ``LATENCY`` localparam equal
    to the sidecar); the twin returns the right shape and stays inside the output width.
    """
    c = load(cell)
    out: list[str] = []
    if not c.sv.is_file():
        return [f"{c.name}: RTL file {c.sv} missing"]
    text = c.sv.read_text()
    if c.sv.stem != c.name:
        out.append(f"{c.name}: RTL file stem is {c.sv.stem!r}")
    mods = re.findall(r"^\s*module\s+(\w+)", text, re.MULTILINE)
    if mods != [c.name]:
        out.append(f"{c.name}: {c.sv.name} declares modules {mods}, expected [{c.name!r}]")
    mparams = _module_params(text)
    w = _default(mparams.get("W", ""), c)
    if w is None:
        out.append(f"{c.name}: no 'parameter int W = <n>' (a number or a `MACRO of the "
                   "study's generated header)")
        return out
    if c.w_a != w or c.w_b != w:
        out.append(f"{c.name}: W = {w} but sidecar widths a={c.w_a}, b={c.w_b}")
    m_o = re.search(r"localparam\s+int\s+OUT_W\s*=\s*([^,;/\n]+)", text)
    if not m_o:
        out.append(f"{c.name}: no 'localparam int OUT_W = ...' in the parameter list")
    elif _sv_int(m_o.group(1), w) != c.w_y:
        out.append(f"{c.name}: OUT_W = {m_o.group(1).strip()} = {_sv_int(m_o.group(1), w)} "
                   f"but sidecar y = {c.w_y}")
    has_clk = re.search(r"input\s+logic\s+clk\b", text) is not None
    m_lat = re.search(r"localparam\s+int\s+LATENCY\s*=\s*(\d+)", text)
    if c.latency == 0 and (has_clk or m_lat):
        out.append(f"{c.name}: sidecar latency 0 but the module has a clock or LATENCY")
    if c.latency > 0:
        if not has_clk:
            out.append(f"{c.name}: sidecar latency {c.latency} but the module has no clk")
        if not m_lat or int(m_lat.group(1)) != c.latency:
            out.append(f"{c.name}: LATENCY localparam does not equal sidecar {c.latency}")
        for port in ("rst_n", "in_valid", "out_valid"):
            if not re.search(rf"\b{port}\b", text):
                out.append(f"{c.name}: pipelined cell lacks port {port}")
    for name, expr in mparams.items():
        if name == "W":
            continue
        default = _default(expr, c)
        if name not in c.params:
            out.append(f"{c.name}: module parameter {name} is not in the sidecar [params], "
                       "so the harness cannot set it")
        elif default is not None and _load(c.meta_path).params[name] != default:
            out.append(f"{c.name}: module parameter {name} defaults to {expr} = {default}, "
                       f"sidecar [params] {name} = {_load(c.meta_path).params[name]}")
    for name in c.params_from:
        if name not in c.tunable:
            out.append(f"{c.name}: params_from names {name}, which is not a settable "
                       "parameter (a module parameter listed in [params])")
    twin = c.twin or c.numerical
    try:
        sig = inspect.signature(twin)
    except (TypeError, ValueError):
        sig = None
    if sig is not None and c.tunable:
        kinds = {p.kind for p in sig.parameters.values()}
        if inspect.Parameter.VAR_KEYWORD not in kinds:
            missing = [k for k in c.tunable if k not in sig.parameters]
            if missing:
                out.append(f"{c.name}: twin {c.twin_ref} does not take the cell parameters "
                           f"{missing} as keywords (numerical(a, b, **params))")
                return out
    if c.cls == "exact":  # a label the tools act on (the injector's exact path): proven
        ex = exactness(c)
        if not ex["exact"]:
            a0, b0, y0, x0 = ex["first"]
            out.append(f"{c.name}: class 'exact' but the twin differs from the exact {c.op} "
                       f"on {ex['mismatches']} of {ex['vectors']} "
                       f"{'pairs (every pair)' if ex['exhaustive'] else 'checked pairs'} "
                       f"(first: a={a0}, b={b0} gives {y0}, exact {x0}); label it "
                       "'approximate' (an exact label sends it down the injector's exact "
                       "path, whatever it computes)")
    twin_globals = getattr(twin, "__globals__", {})  # the twin's module namespace
    if twin_globals.get("NAME", c.name) != c.name:
        out.append(f"{c.name}: twin NAME is {twin_globals['NAME']!r}")
    for attr, val in (("W_A", c.w_a), ("W_B", c.w_b), ("W_Y", c.w_y)):
        if attr in twin_globals and twin_globals[attr] != val:
            out.append(f"{c.name}: twin {attr} = {twin_globals[attr]}, sidecar {val}")
    a, b = sample_pairs(c, 4096, seed=1)
    y = np.asarray(c.numerical(a, b))
    if y.shape != a.shape:
        out.append(f"{c.name}: twin returned shape {y.shape} for inputs {a.shape}")
    lo, hi = (-(1 << (c.w_y - 1)), (1 << (c.w_y - 1)) - 1) if c.signed else (0, (1 << c.w_y) - 1)
    if y.size and (y.min() < lo or y.max() > hi):
        out.append(f"{c.name}: twin output outside the {c.w_y}-bit range")
    return out


# ── inputs and error characterisation ───────────────────────────────────────────────────

EXHAUSTIVE_MAX_BITS = 16  # 8x8: 65,536 pairs; wider cells are sampled


def all_pairs(cell: Cell) -> tuple[np.ndarray, np.ndarray]:
    """Every input pair, ``a`` major."""
    a_lo, a_hi = cell.input_range("a")
    b_lo, b_hi = cell.input_range("b")
    a = np.arange(a_lo, a_hi + 1, dtype=np.int64)
    b = np.arange(b_lo, b_hi + 1, dtype=np.int64)
    return np.repeat(a, b.size), np.tile(b, a.size)


def sample_pairs(cell: Cell, n: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """``n`` uniform random input pairs."""
    rng = np.random.default_rng(seed)
    a_lo, a_hi = cell.input_range("a")
    b_lo, b_hi = cell.input_range("b")
    return (rng.integers(a_lo, a_hi + 1, n, dtype=np.int64),
            rng.integers(b_lo, b_hi + 1, n, dtype=np.int64))


def characterize(
    cell: str | Path | Cell, *, samples: int = 1 << 20, seed: int = 0
) -> dict[str, Any]:
    """Error metrics of the twin against the exact operation, over uniform inputs.

    Exhaustive when ``w_a + w_b <= 16``, else ``samples`` uniform pairs. Metrics, with
    ``e = numerical(a, b) - exact(a, b)``: ``error_rate`` (fraction with ``e != 0``),
    ``med`` (mean ``|e|``), ``nmed`` (``med`` over the largest exact magnitude), ``mred``
    (mean ``|e| / |exact|`` over pairs whose exact result is non-zero; ``zero_exact_errors``
    counts the excluded pairs that still err), ``wce`` (max ``|e|``), ``bias`` (mean ``e``),
    ``mag_bias`` (mean ``|y| - |exact|``: how much the cell grows (> 0) or shrinks (< 0)
    magnitudes; a sign-magnitude cell that always shrinks them has ``bias`` 0, because its
    errors on positive and negative products cancel, but a negative ``mag_bias``, which is
    what accumulates in a dot product of correlated signs) and ``mag_bias_rel`` (mean
    ``(|y| - |exact|) / |exact|`` over pairs with a non-zero exact result).
    """
    c = load(cell)
    exhaustive = c.w_a + c.w_b <= EXHAUSTIVE_MAX_BITS
    a, b = all_pairs(c) if exhaustive else sample_pairs(c, samples, seed)
    exact = c.exact(a, b)
    y = np.asarray(c.numerical(a, b), dtype=np.int64)
    err = y - exact
    nz = exact != 0
    absx = np.abs(exact)
    mag = np.abs(y) - absx  # magnitude error: > 0 grows, < 0 shrinks
    return {
        "cell": c.name,
        "op": c.op,
        "exhaustive": exhaustive,
        "vectors": int(a.size),
        "seed": None if exhaustive else seed,
        "error_rate": float(np.mean(err != 0)),
        "med": float(np.mean(np.abs(err))),
        "nmed": float(np.mean(np.abs(err)) / absx.max()) if absx.max() else 0.0,
        "mred": float(np.mean(np.abs(err[nz]) / absx[nz])) if nz.any() else 0.0,
        "wce": int(np.abs(err).max()),
        "bias": float(np.mean(err)),
        "mag_bias": float(np.mean(mag)),
        "mag_bias_rel": float(np.mean(mag[nz] / absx[nz])) if nz.any() else 0.0,
        "zero_exact_errors": int(np.count_nonzero(err[~nz])),
    }


EXACT_SAMPLES = 1 << 20  # pairs drawn for a cell too wide to check on every pair
_EXACTNESS: dict[tuple[str, str], dict[str, Any]] = {}


def exactness(cell: str | Path | Cell, *, seed: int = 0) -> dict[str, Any]:
    """Whether the twin of ``cell`` (at its parameter point) equals the exact operation:
    on EVERY input pair when ``w_a + w_b <= EXHAUSTIVE_MAX_BITS`` (8x8: 65,536 pairs), else
    on :data:`EXACT_SAMPLES` uniform pairs plus every pair of the operands' corner values
    (minimum, maximum, -1, 0, 1 and the powers of two in range): the stated check of a wide
    cell, which is evidence and not a proof. Returns ``{"exact", "exhaustive", "vectors",
    "mismatches", "first": (a, b, y, exact) or None, "method"}``; cached per sidecar and
    point. Nothing here reads the ``class`` label: :func:`proven_exact` combines both."""
    c = load(cell)
    key = (str(c.meta_path), repr(sorted(c.point.items())))
    if key in _EXACTNESS:
        return _EXACTNESS[key]
    exhaustive = c.w_a + c.w_b <= EXHAUSTIVE_MAX_BITS
    if exhaustive:
        a, b = all_pairs(c)
        method = f"every input pair ({a.size})"
    else:
        a, b = sample_pairs(c, EXACT_SAMPLES, seed)
        ca, cb = _corners(c, "a"), _corners(c, "b")
        a = np.concatenate([a, np.repeat(ca, cb.size)])
        b = np.concatenate([b, np.tile(cb, ca.size)])
        method = (f"{EXACT_SAMPLES} uniform pairs (seed {seed}) and every pair of corner "
                  f"values ({a.size} pairs; sampled, not exhaustive)")
    y = np.asarray(c.numerical(a, b), dtype=np.int64)
    x = c.exact(a, b)
    bad = np.flatnonzero(y != x)
    first = None if not bad.size else tuple(int(v[bad[0]]) for v in (a, b, y, x))
    out = {"exact": not bad.size, "exhaustive": exhaustive, "vectors": int(a.size),
           "mismatches": int(bad.size), "first": first, "method": method}
    _EXACTNESS[key] = out
    return out


def _corners(c: Cell, which: str) -> np.ndarray:
    lo, hi = c.input_range(which)
    vals = {lo, hi, 0, 1, -1, lo + 1, hi - 1}
    k = 1
    while k <= max(abs(lo), hi):
        vals |= {k, -k, k - 1, -k + 1}
        k <<= 1
    return np.array(sorted(v for v in vals if lo <= v <= hi), dtype=np.int64)


def proven_exact(cell: str | Path | Cell) -> bool:
    """Whether ``cell`` may stand for the exact operation (the injector's exact path, a
    float matmul in the replay core's golden model): its sidecar says ``class = "exact"``
    AND its twin equals the exact operation on EVERY input pair (:func:`exactness`,
    exhaustive: at most :data:`EXHAUSTIVE_MAX_BITS` operand bits). The label alone is
    never enough (an approximate cell relabelled ``exact`` was
    evaluated as exact), and neither is the sampled check of a wider cell: it finds only
    errors more frequent than about one in 2**20 pairs (a 12x12 cell wrong on 4 of 16.8 M
    pairs passed it in 16 of 20 seeds), so a wider cell labelled exact is evaluated on its
    own twin, which gives the same numbers when it truly is exact. That the twin is the
    RTL is the twin-against-RTL check's job (:func:`rtl_check`), which the accuracy link
    requires of every candidate."""
    c = load(cell)
    if c.cls != "exact":
        return False
    ex = exactness(c)
    return ex["exhaustive"] and ex["exact"]


def product_table(cell: str | Path | Cell) -> np.ndarray:
    """``table[a - a_lo, b - b_lo]`` = the cell's result: a lookup for fast emulation of
    8x8 cells inside larger computations (an approximate matmul is a gather plus a sum)."""
    c = load(cell)
    if c.w_a + c.w_b > EXHAUSTIVE_MAX_BITS:
        raise CellError(f"{c.name}: table only for inputs up to {EXHAUSTIVE_MAX_BITS} bits")
    a, b = all_pairs(c)
    n_b = c.input_range("b")[1] - c.input_range("b")[0] + 1
    return np.asarray(c.numerical(a, b), dtype=np.int64).reshape(-1, n_b)


from .rtlcheck import rtl_check  # noqa: E402  (needs Cell and load above)

__all__ = [
    "Cell",
    "CellError",
    "EXACT_BASELINE",
    "all_pairs",
    "characterize",
    "check",
    "exactness",
    "include_dirs",
    "load",
    "names",
    "product_table",
    "proven_exact",
    "rtl_check",
    "sample_pairs",
    "twin_import",
    "twin_search",
]
