"""Operator units and their operand signatures (docs/contracts/harness.md, "operator").

A unit is known to the runtime by an :class:`OperatorUnit`: its RTL module and sources,
its golden function (bridge.md convention, ``function(*operands, **params)``), its
operand signature and how a call's ``cfg_user`` follows from its parameters.

The signature is a plain dict, the same shape a unit package ships as ``SIGNATURE``::

    {"unit": "op_dense_small", "golden": "module:function",
     "operands": [{"name": "x", "role": "stream", "opnd": 0, "dtype": "int8",
                   "shape": ["frames", "N_IN"], "layout": "row"},
                  {"name": "w", "role": "resident", "opnd": 1, "dtype": "int8",
                   "shape": ["N_OUT", "N_IN"], "layout": "column"}, ...],
     "out": {"name": "y", "role": "out", "dtype": "int32", "shape": ["frames", "N_OUT"],
             "layout": "row"}}

``opnd`` is the operand-table entry (0: the stream the feeder reads; 1..: resident
operands the unit addresses through ``cfg_opnd_base``); an operand with
``"optional": true`` may be omitted from a call (its entry is then base 0, 0 bytes).
Shape entries are integers, parameter names (or names the unit's ``derive`` adds), free
symbols bound by the call's operands and checked for consistency across them (``frames``
by the stream; ``n_blk``, the cache length of an attention call, by a resident operand),
or products such as ``"16*n_blk"``. A dtype may be a choice, ``"int8|int16"``.
Layouts: ``row`` (C order; a stream or output is cut into frames, each padded to whole
beats), ``column`` (column-major: column j = ``w[:, j]`` contiguous, each column padded
to whole beats).

Built in: ``op_passthrough``, ``op_dense_small``. Other units are found by name in
:data:`EXTERNAL` (a unit package beside these), registered with :func:`register`, named
from any process as ``"<study dir>::<unit>"``, or found through a bitstream's
``build.json`` (``study_units``, written by ``asp deploy build``; :func:`get`).

A study's own unit comes from :func:`from_study`: its RTL is the instantiation closure
of ``hw/rtl/<unit>.sv`` (plus the harness-library modules it uses), its parameters are
the study's ``model/config.py`` (``PER_CALL`` there or in the descriptor names the ones a
call carries at run time; every other one is fixed by the build), and its descriptor
``model/<unit>.py`` (or ``[harness.operator.<unit>] descriptor = "model/<file>.py"``)
gives ``SIGNATURE``, ``cfg_user`` (or a ``CSR`` field map it is packed from) and the
golden function, optionally ``PORTS`` (the slot ports it uses) and ``FRAME`` (its frame
format), checked by :func:`check_descriptor`, plus an optional
``workload(point, params)`` hook returning an :class:`OperatorCall` (or a dict of its
fields) for stimuli a random draw cannot make: structured frames, captured tensors.

A unit that **writes its resident memory** (the slot's write port, ``kernel.write_port``)
gives its descriptor ``golden_resident(*operands, **params)``: the resident operands after
the call, ``{operand name: array}`` (any shape with the operand's element count; a flat
byte image of a uint8 operand is fine). A call then names the ranges to judge in
``OperatorCall.readback`` (``{label: (operand, byte offset, bytes)}``, or a list of operand
names for whole operands): the harness reads them back after the call and compares them
with the golden image (``asp harness sim``; records say so).
:func:`study_units` lists a study's units (``[study] units``, else its top). Inside a
study its own unit of a name wins over a framework unit or another study's unit
registered under that name (:func:`resolve`; a study unit named like a unit every kernel
holds, ``op_passthrough`` or ``op_dense_small``, is refused).
"""

from __future__ import annotations

import importlib
import inspect
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agentsparse.study import build_root

from ..model import config as op_config
from ..model import dense_small as ds

HERE = Path(__file__).resolve().parent
RTL = HERE.parent / "rtl"


@dataclass
class OperatorUnit:
    name: str  # RTL module
    signature: dict[str, Any]
    golden: Callable[..., Any]
    param_defaults: dict[str, Any]
    cfg_user: Callable[[dict[str, Any], dict[str, Any], set[str]], int]
    # (unit params, slot params, names of the operands present) -> cfg_user
    sources: list[Path] = field(default_factory=list)
    include_dirs: list[Path] = field(default_factory=list)
    check_params: Callable[[dict[str, Any]], dict[str, Any]] | None = None
    # parameters -> every shape parameter (derived ones included), for shape symbols
    derive: Callable[[dict[str, Any]], dict[str, Any]] | None = None
    # (build dir, params) -> include directories rendered for those parameters (a unit
    # whose sizes are fixed per build); None: include_dirs as they are
    headers: Callable[[Path, dict[str, Any]], list[Path]] | None = None
    build_keys: tuple[str, ...] = ()  # parameters the bitstream fixes (checked on the card)
    per_call: tuple[str, ...] = ()  # parameters a call carries at run time (cfg_user, shapes)
    # (point, params) -> OperatorCall: a study's own stimuli for a harness point
    workload: Callable[[dict[str, Any], dict[str, Any]], Any] | None = None
    root: Path | None = None  # the study the unit belongs to (from_study)
    descriptor: Path | None = None  # its descriptor file (from_study)
    info: dict[str, Any] = field(default_factory=dict)  # PORTS, CSR, FRAME when declared
    # (*operands, **params) -> {resident operand name: its contents after the call}: the
    # golden image of a unit that writes its resident memory (module doc)
    golden_resident: Callable[..., dict[str, Any]] | None = None
    # params -> the sources at that point when they depend on build parameters (an hls
    # study: each point's generated RTL); None: ``sources`` at every point
    sources_at: Callable[[dict[str, Any]], list[Path]] | None = None
    # params -> what a record of a run at that point says of its RTL's origin (an hls
    # study's generated RTL: ``flow.hls.record_tools``); None: nothing
    origin_at: Callable[[dict[str, Any]], dict[str, str]] | None = None

    def sources_for(self, params: dict[str, Any] | None) -> list[Path]:
        """The RTL a kernel holding this unit at ``params`` simulates: :attr:`sources`,
        or the point's own (:attr:`sources_at`)."""
        if self.sources_at is None or params is None:
            return list(self.sources)
        return list(self.sources_at(dict(params)))

    def params(self, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
        unknown = sorted(set(overrides or {}) - set(self.param_defaults))
        if unknown:
            raise ValueError(f"unit {self.name}: unknown parameters {unknown} "
                             f"(known: {sorted(self.param_defaults)})")
        p = {**self.param_defaults, **(overrides or {})}
        return self.check_params(p) if self.check_params else p

    @property
    def operands(self) -> list[dict[str, Any]]:
        return list(self.signature["operands"])

    @property
    def out(self) -> dict[str, Any]:
        return dict(self.signature["out"])


@dataclass
class OperatorCall:
    """One harness call a study's ``workload(point, params)`` builds: the operands in
    signature order (``None`` for an omitted optional one), the call's run-time
    parameters (``cfg``: ``PER_CALL`` values), the payload the call needs
    (``useful_bytes``: bytes of resident data the result depends on, padding and
    metadata excluded; default: every resident operand's bytes), the logical items it
    computes (``elems``: queries, rows; default: its frames) and a workload name for the
    records (``workload``)."""

    operands: list[Any]
    cfg: dict[str, Any] = field(default_factory=dict)
    useful_bytes: int | None = None
    elems: int | None = None
    workload: str | None = None
    # from an operator-frame capture (bridge.opframes): its expected output rows and its
    # frames' manifest entries (identity, reads), for the per-frame check and records
    expected: Any = None
    frames: list[dict[str, Any]] | None = None
    # named resident ranges read back after the call and judged against the unit's
    # golden_resident: {label: (operand, byte offset, bytes)} or [operand, ...] (whole)
    readback: Any = None

    @classmethod
    def of(cls, value: Any) -> OperatorCall:
        """An :class:`OperatorCall` from what a hook returned (itself, a dict of its
        fields, or a bare operand list)."""
        if isinstance(value, cls):
            return value
        if isinstance(value, dict):
            unknown = sorted(set(value) - {"operands", "cfg", "useful_bytes", "elems",
                                           "workload", "expected", "frames", "readback"})
            if unknown or "operands" not in value:
                raise ValueError(f"workload(): an OperatorCall or a dict with 'operands' "
                                 f"(and cfg, useful_bytes, elems, workload, readback); got "
                                 f"{sorted(value)}")
            return cls(**value)
        if isinstance(value, list | tuple):
            return cls(list(value))
        raise ValueError(f"workload(): an OperatorCall, a dict or a list; got {type(value)}")


def _import(ref: str) -> Any:
    mod, _, attr = ref.partition(":")
    return getattr(importlib.import_module(mod), attr)


def _passthrough() -> OperatorUnit:
    from ..model.passthrough import passthrough

    sig = {"unit": "op_passthrough",
           "golden": "agentsparse.harness.operator.model.passthrough:passthrough",
           "operands": [{"name": "x", "role": "stream", "opnd": 0, "dtype": "DTYPE",
                         "shape": ["frames", "N"], "layout": "row"}],
           "out": {"name": "y", "role": "out", "dtype": "DTYPE", "shape": ["frames", "N"],
                   "layout": "row"}}
    return OperatorUnit("op_passthrough", sig, passthrough, {"N": 32, "DTYPE": "int8"},
                        lambda up, p, present: 0, [RTL / "op_passthrough.sv"])


def _ds_params(p: dict[str, Any]) -> dict[str, Any]:
    if p["N_OUT"] != ds.N_OUT or p["N_IN"] % ds.N_OUT or p["N_IN"] <= 0:
        raise ValueError(f"op_dense_small: N_OUT = {ds.N_OUT}, N_IN a positive multiple "
                         f"of {ds.N_OUT}; got {p}")
    return p


def _dense_small() -> OperatorUnit:
    sig = {"unit": "op_dense_small",
           "golden": "agentsparse.harness.operator.model.dense_small:dense_small",
           "operands": [
               {"name": "x", "role": "stream", "opnd": 0, "dtype": "int8",
                "shape": ["frames", "N_IN"], "layout": "row"},
               {"name": "w", "role": "resident", "opnd": 1, "dtype": "int8",
                "shape": ["N_OUT", "N_IN"], "layout": "column"},
               {"name": "b", "role": "resident", "opnd": 2, "dtype": "int32",
                "shape": ["N_OUT"], "layout": "row", "optional": True}],
           "out": {"name": "y", "role": "out", "dtype": "int32",
                   "shape": ["frames", "N_OUT"], "layout": "row"}}
    return OperatorUnit(
        "op_dense_small", sig, ds.dense_small, {"N_IN": 64, "N_OUT": ds.N_OUT},
        lambda up, p, present: ds.cfg_user(up["N_IN"], "b" in present, p),
        [RTL / "op_ds_fetch.sv", RTL / "op_ds_mac.sv", RTL / "op_dense_small.sv"],
        check_params=_ds_params)


def _rd_probe() -> OperatorUnit:
    """The plain reader that calibrates memory (``rtl/op_rd_probe.sv``): not a built-in
    of every kernel; a kernel names it (``--units``) and usually replicates it as an
    engine array, one reader per pseudo-channel or DDR bank."""
    from ..model import rd_probe

    sig = {"unit": "op_rd_probe",
           "golden": "agentsparse.harness.operator.model.rd_probe:rd_probe",
           "operands": [
               {"name": "x", "role": "stream", "opnd": 0, "dtype": "uint8",
                "shape": ["frames", 32], "layout": "row"},
               {"name": "img", "role": "resident", "opnd": 1, "dtype": "uint8",
                "shape": ["n"], "layout": "row"}],
           "out": {"name": "y", "role": "out", "dtype": "uint8", "shape": ["frames", 32],
                   "layout": "row"}}
    return OperatorUnit("op_rd_probe", sig, rd_probe.rd_probe, {},
                        lambda up, p, present: 0, [RTL / "op_rd_probe.sv"])


def _topk_matvec() -> OperatorUnit:
    """The reference unit (its own package, ``units/topk_matvec``): signature, golden,
    parameters, headers and cfg_user (its ``cfg_user(K, DENSE, p)``) come from there.
    ``K`` and ``DENSE`` are per call; every other parameter is fixed by the build (its
    ``params.svh``), so a simulation renders the headers at the session's parameters and
    the card checks them against the bitstream's."""
    pkg = "agentsparse.harness.operator.units.topk_matvec"
    tkm = importlib.import_module(f"{pkg}.model.tkm")
    tb = importlib.import_module(f"{pkg}.tb")
    sig = dict(tkm.SIGNATURE)
    per_call = ("K", "DENSE")

    def cfg_user(up: dict[str, Any], p: dict[str, Any], present: set[str]) -> int:
        return int(tkm.cfg_user(int(up["K"]), int(up["DENSE"]), up))

    def headers(build_dir: Path, up: dict[str, Any]) -> list[Path]:
        build = {k: v for k, v in up.items() if k not in per_call}
        over = {k: v for k, v in build.items() if tkm.params().get(k) != v}
        return [Path(tb.headers(build_dir, over or None))]

    golden = _import(sig["golden"])
    unit = OperatorUnit(sig["unit"], sig, golden, dict(tkm.params()), cfg_user,
                        [p for p in tb.sources() if p.parent == tb.RTL_DIR],
                        [tb.GEN_DIR], check_params=lambda p: dict(tkm.params(p)))
    unit.headers = headers
    unit.per_call = per_call
    unit.build_keys = tuple(k for k in tkm.params() if k not in per_call)
    return unit


_BUILTIN: dict[str, Callable[[], OperatorUnit]] = {
    "op_passthrough": _passthrough,
    "op_dense_small": _dense_small,
    "op_rd_probe": _rd_probe,
}
EXTERNAL: dict[str, Callable[[], OperatorUnit]] = {
    "topk_matvec": _topk_matvec,
    "op_topk_matvec": _topk_matvec,
}
_REGISTERED: dict[str, OperatorUnit] = {}


def register(unit: OperatorUnit) -> None:
    """Make ``unit`` known by its name (a study's own operator unit)."""
    _REGISTERED[unit.name] = unit


STUDY_REF = "::"  # "<study directory>::<unit>": a study's unit, from any process


def get(name: str, xclbin: str | Path | None = None) -> OperatorUnit:
    """The unit called ``name``: built in, a known unit package, registered in this
    process, a study reference ``"<study dir>::<unit>"`` (:func:`from_study`), or, with
    ``xclbin``, a study unit that bitstream's ``build.json`` records (``study_units``:
    the study it was built from; its descriptor must be unchanged since)."""
    if name in _REGISTERED:
        return _REGISTERED[name]
    if STUDY_REF in name:
        root, _, unit = name.rpartition(STUDY_REF)
        return from_study(Path(root).expanduser(), unit)
    maker = _BUILTIN.get(name) or EXTERNAL.get(name)
    if maker is None and xclbin is not None:
        return _from_bitstream(name, Path(xclbin))
    if maker is None:
        raise KeyError(f"unknown operator unit {name!r}; known: "
                       f"{sorted({*_BUILTIN, *EXTERNAL, *_REGISTERED})} (a study's unit: "
                       f"'<study dir>{STUDY_REF}<unit>')")
    return maker()


SHADOW_NOTE = ("note: {study}'s own operator unit {name} is used inside the study; the "
               "framework's unit of that name ({kind}) is not")
_NOTED: set[tuple[str, str]] = set()


def defines(root: str | Path, name: str) -> bool:
    """Whether the study at ``root`` defines an operator unit ``name``: its descriptor
    (``model/<name>.py`` or ``[harness.operator.<name>] descriptor``) exists and gives a
    ``SIGNATURE`` (a golden model of the same name that is no descriptor does not count)."""
    from agentsparse import study as _study

    try:
        st = _study.load(Path(root))
        path = _descriptor_path(Path(root).resolve(), name, st)
        return path.is_file() and "SIGNATURE" in path.read_text(errors="replace")
    except (OSError, _study.StudyError):
        return False


def resolve(name: str, root: str | Path | None) -> OperatorUnit:
    """The unit ``name`` as a study at ``root`` (None: none) means it: the study's own
    unit when the study defines one of that name (:func:`defines`), even where a built-in,
    a unit package or a unit registered in this process (another study's) has the same
    name; a note is printed once when it hides a framework unit. Otherwise :func:`get`,
    then the study's unit by :func:`from_study` (which says what is missing)."""
    if root is not None and defines(root, name):
        from .. import kernel

        rroot = Path(root).resolve()
        if name in kernel.BUILTIN_UNITS:  # every kernel holds the framework's module
            raise ValueError(f"{rroot.name} defines an operator unit {name}, the name of a "
                             "unit every operator kernel holds: rename the study's unit")
        reg = _REGISTERED.get(name)
        if reg is not None and reg.root == rroot:
            return reg
        kind = ("built in" if name in _BUILTIN else "a unit package" if name in EXTERNAL
                else None)
        if kind and (str(rroot), name) not in _NOTED:
            import sys

            _NOTED.add((str(rroot), name))
            print(SHADOW_NOTE.format(study=rroot.name, name=name, kind=kind),
                  file=sys.stderr)
        return from_study(rroot, name)
    try:
        return get(name)
    except KeyError:
        if root is None:
            raise
        return from_study(root, name)


def _sha256(path: Path) -> str:
    import hashlib

    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def registration(unit: OperatorUnit) -> dict[str, Any]:
    """Where a study unit comes from, for a bitstream's ``build.json``: the study, the
    descriptor and the sha256 of the descriptor and of every RTL source."""
    if unit.root is None or unit.descriptor is None:
        return {}
    return {"study": str(unit.root), "descriptor": str(unit.descriptor),
            "descriptor_sha256": _sha256(unit.descriptor),
            "sources_sha256": {str(s): _sha256(s) for s in unit.sources if Path(s).is_file()}}


def _from_bitstream(name: str, xclbin: Path) -> OperatorUnit:
    import json

    build = xclbin.with_name("build.json")
    rec = (json.loads(build.read_text()).get("study_units") or {}).get(name) \
        if build.is_file() else None
    if not rec:
        raise KeyError(f"unknown operator unit {name!r}: not built in and not a study unit of "
                       f"{build} (study_units)")
    unit = from_study(rec["study"], name)
    if unit.descriptor is not None and _sha256(unit.descriptor) != rec["descriptor_sha256"]:
        raise KeyError(f"unit {name}: {unit.descriptor} changed since {xclbin.name} was built "
                       "(descriptor_sha256 in build.json); the bitstream's unit is not this one")
    changed = [s for s, h in rec.get("sources_sha256", {}).items()
               if not Path(s).is_file() or _sha256(Path(s)) != h]
    if changed:
        raise KeyError(f"unit {name}: RTL changed since {xclbin.name} was built: {changed[:3]}")
    return unit


DESCRIPTOR_PORTS = ("in", "res", "out")  # slot ports a unit may declare in PORTS


def check_descriptor(sig: dict[str, Any], info: dict[str, Any], cfg_w: int = 32
                     ) -> list[str]:
    """Problems of a study unit's descriptor beyond ``SIGNATURE`` (empty: none):
    ``PORTS`` names slot ports and says ``res`` exactly when a resident operand exists;
    ``CSR`` fields (name -> (lsb, bits)) fit ``cfg_user`` without overlap; ``FRAME``'s
    ``in_bytes`` is the stream operand's row in bytes when its shape fixes it."""
    out: list[str] = []
    ports = info.get("PORTS")
    has_res = any(o["role"] == "resident" for o in sig["operands"])
    if ports is not None:
        bad = sorted(set(ports) - set(DESCRIPTOR_PORTS))
        if bad:
            out.append(f"PORTS {bad}: not slot ports {DESCRIPTOR_PORTS}")
        if ("res" in ports) != has_res:
            out.append("PORTS says " + ("'res'" if "res" in ports else "no 'res'")
                       + " but the signature has " + ("" if has_res else "no ")
                       + "resident operand")
    used = 0
    for fname, spec in (info.get("CSR") or {}).items():
        lsb, bits = int(spec[0]), int(spec[1])
        mask = ((1 << bits) - 1) << lsb
        if lsb < 0 or bits < 1 or lsb + bits > cfg_w:
            out.append(f"CSR {fname} {spec}: outside cfg_user[{cfg_w - 1}:0]")
        if used & mask:
            out.append(f"CSR {fname} {spec}: overlaps another field")
        used |= mask
    frame = info.get("FRAME") or {}
    stream = next((o for o in sig["operands"] if o["role"] == "stream"), None)
    if frame.get("in_bytes") is not None and stream is not None:
        import numpy as np

        last = stream["shape"][-1]
        dtypes = str(stream["dtype"]).split("|")
        if isinstance(last, int) and len(dtypes) == 1 and dtypes[0].startswith(("int", "uint")):
            row = last * np.dtype(dtypes[0]).itemsize
            if row != int(frame["in_bytes"]):
                out.append(f"FRAME in_bytes {frame['in_bytes']}: the stream row is {row} bytes")
    return out


def cfg_from_csr(csr: dict[str, Any]) -> Callable[[dict[str, Any]], int]:
    """``cfg_user(params)`` packed from a descriptor's ``CSR`` field map."""
    def cfg_user(params: dict[str, Any]) -> int:
        v = 0
        for name, (lsb, bits) in csr.items():
            v |= (int(params.get(name, 0)) & ((1 << int(bits)) - 1)) << int(lsb)
        return v
    return cfg_user


def study_units(st: Any) -> list[str]:
    """The operator units of study ``st`` (``agentsparse.study.Study``), in order:
    ``[study] units`` when set (its top must be one of them), else ``[study] top``
    (``agentsparse.flow.regress.study_units``)."""
    from agentsparse.flow.regress import FlowError
    from agentsparse.flow.regress import study_units as _units

    try:
        return _units(st)
    except FlowError as exc:
        raise ValueError(str(exc)) from None


def rtl_closure(rtl_dir: str | Path, top: str) -> list[Path]:
    """``hw/rtl/<top>.sv`` and every ``hw/rtl/<m>.sv`` it instantiates, children first
    (``agentsparse.flow.regress.module_closure``). Siblings the top never instantiates
    are left out, so a study with two units gives each its own file list (Vivado's
    packager refuses modules outside the hierarchy)."""
    from agentsparse.flow.regress import module_closure

    return module_closure(Path(rtl_dir), top)


def _descriptor_path(root: Path, name: str, st: Any) -> Path:
    spec = ((st.harness.get("operator") or {}).get(name) or {}).get("descriptor")
    if spec:
        path = root / str(spec).partition(":")[0]
        if not path.is_file():
            raise FileNotFoundError(f"[harness.operator.{name}] descriptor: no file {path}")
        return path
    return root / "model" / f"{name}.py"


def _module_dir(mod: Any) -> Path | None:
    f = getattr(mod, "__file__", None)
    if not f:
        return None
    p = Path(f).resolve()
    return p.parent.parent if p.name == "__init__.py" else p.parent


@contextmanager
def study_modules(model_dir: Path) -> Iterator[None]:
    """Import a study's ``model/`` modules (its descriptor and what it imports: ``config``,
    a reference wrapper) as that study's, also when another study's modules of the same
    names are loaded in this process (two studies' units in one kernel: both have a
    ``model/config.py``). While the block runs, ``model_dir`` is first on ``sys.path`` and
    a module of one of its names loaded from elsewhere is set aside; afterwards the set-aside
    modules are put back, so the study loaded first keeps its names in ``sys.modules`` and
    a later study's descriptor keeps the modules it bound when it was imported (a
    descriptor imports at load time; an import inside a golden function at call time would
    see the first study's module of that name). With one study nothing is set aside:
    ``sys.modules`` ends as before this function existed."""
    import sys

    model_dir = Path(model_dir).resolve()
    names = {p.stem for p in model_dir.glob("*.py")} | {
        p.name for p in model_dir.iterdir() if p.is_dir() and (p / "__init__.py").is_file()
    } if model_dir.is_dir() else set()
    hidden: dict[str, Any] = {}
    for n in sorted(names):
        m = sys.modules.get(n)
        if m is not None and _module_dir(m) != model_dir:
            hidden[n] = sys.modules.pop(n)
    if str(model_dir) in sys.path:
        sys.path.remove(str(model_dir))
    sys.path.insert(0, str(model_dir))
    try:
        yield
    finally:
        sys.modules.update(hidden)


def from_study(root: str | Path, name: str) -> OperatorUnit:
    """A study's own operator unit (module doc): ``hw/rtl/<name>.sv`` and what it
    instantiates (plus ``[harness] sources``; in an hls study the default point's
    generated RTL, ``build/default/hls/rtl``, and at another point of its build parameters
    that point's, :meth:`OperatorUnit.sources_for`), the descriptor ``model/<name>.py``
    defining ``SIGNATURE`` (golden ``"<module>:<function>"``, resolved with the study's
    ``model/`` first on the import path) and ``cfg_user(params) -> int``; the parameters
    are the descriptor's ``PARAMS`` when it has them, else ``model/config.py``'s (the
    study's one place for parameters). Registered under ``name`` and returned."""
    import importlib.util
    import sys

    from agentsparse import study as _study
    from agentsparse.harness import lib

    root = Path(root).resolve()
    st = _study.load(root)
    model_dir = root / "model"
    path = _descriptor_path(root, name, st)
    spec = importlib.util.spec_from_file_location(path.stem, path)
    if spec is None or spec.loader is None or not path.is_file():
        raise FileNotFoundError(f"{path}: the descriptor of operator unit {name} "
                                "(SIGNATURE, cfg_user, golden)")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[path.stem] = mod
    with study_modules(model_dir):
        spec.loader.exec_module(mod)
        sig = dict(mod.SIGNATURE)
        gmod, _, gfn = str(sig["golden"]).partition(":")
        golden = getattr(mod if gmod == path.stem else importlib.import_module(gmod), gfn)
        # a descriptor's own PARAMS, not model/config.py's imported into it (`from config
        # import PARAMS`, which would hide config.py's PER_CALL and header rendering)
        imported = getattr(sys.modules.get("config"), "PARAMS", None)
    cfg_mod = None
    if hasattr(mod, "PARAMS") and mod.PARAMS is not imported:
        defaults = dict(mod.PARAMS)
    else:
        from agentsparse.flow import params as flow_params

        cfg_mod = flow_params.load_config(root)
        defaults = _study.params(root)
    per_call = tuple(getattr(mod, "PER_CALL", getattr(cfg_mod, "PER_CALL", ())) or ())
    own_extra = [root / s for s in st.harness.get("sources", [])]
    extra = list(own_extra)
    if st.flavor == "hls":  # the RTL Vitis generated for the default point (flow.hls)
        from agentsparse.flow import hls as flow_hls

        extra += [f for f in flow_hls.generated_files(build_root(root) / "default")
                  if f not in extra]
    rtl_dir = root / "hw" / "rtl"
    try:
        closure = rtl_closure(rtl_dir, name)
    except FileNotFoundError:
        closure = [rtl_dir / f"{name}.sv"]
    sources = lib.with_library([*[s for s in extra if s not in closure], *closure])
    gen = rtl_dir / "gen"
    info = {k: getattr(mod, k) for k in ("PORTS", "CSR", "FRAME") if hasattr(mod, k)}
    problems = check_descriptor(sig, info)
    if problems:
        raise ValueError(f"{path}: " + "; ".join(problems))
    user_fn = getattr(mod, "cfg_user", None)
    if user_fn is None:
        if "CSR" not in info:
            raise ValueError(f"{path}: needs cfg_user(params) or a CSR field map")
        user_fn = cfg_from_csr(info["CSR"])
    n_args = len(inspect.signature(user_fn).parameters)

    def cfg_user(up: dict[str, Any], p: dict[str, Any], present: set[str]) -> int:
        return int(user_fn(up) if n_args < 3 else user_fn(up, p, present))

    build_keys = tuple(k for k in defaults if k not in per_call)

    def headers(build_dir: Path, up: dict[str, Any]) -> list[Path]:
        """The study header rendered at ``up`` when a build parameter differs from the
        committed one (the slot headers stay the study's). Compared with the committed
        header's values (``flow.params.base``), not the unit's defaults: those include
        ``ASP_PARAMS``, under which the committed header was used at another point."""
        if cfg_mod is None:
            return [gen] if gen.is_dir() else []
        from agentsparse.flow import params as flow_params

        committed = flow_params.base(root)
        changed = {k: up[k] for k in build_keys if k in up and up[k] != committed.get(k)}
        if not changed:
            return [gen] if gen.is_dir() else []

        values = flow_params.effective(root, changed)
        out = Path(build_dir) / "study_gen"
        flow_params.write_header(out / "params.svh", flow_params.render(
            "rtl", values, point=flow_params.point_name(changed)))
        return [out, *([gen] if gen.is_dir() else [])]

    unit = OperatorUnit(name, sig, golden, defaults, cfg_user, sources,
                        [gen] if gen.is_dir() else [], build_keys=build_keys,
                        per_call=per_call, workload=getattr(mod, "workload", None),
                        root=root, descriptor=path, info=info,
                        golden_resident=getattr(mod, "golden_resident", None))
    if st.flavor == "hls":  # each point's own generated RTL (a baseline at another lane count)
        unit.sources_at, unit.origin_at = _hls_points(root, st, name, own_extra, closure,
                                                      sources, build_keys, defaults)
    if cfg_mod is not None:
        unit.headers = headers
        study_derive = getattr(cfg_mod, "derive", None)
        if study_derive is not None:  # a per-call parameter's derived sizes (OUT_BYTES of a
            # call at VERIFY = 0) follow the call's values, not the defaults'
            def derive(up: dict[str, Any]) -> dict[str, Any]:
                return {**up, **study_derive(dict(up))}

            unit.derive = derive
    register(unit)
    return unit


HLS_POINT_HINT = ("generate it with `asp regress --set {sets} --through hls`{baseline}; the "
                  "harness never runs another point's RTL in its place")


def _hls_points(root: Path, st: Any, name: str, own_extra: list[Path], closure: list[Path],
                default_sources: list[Path], build_keys: tuple[str, ...],
                defaults: dict[str, Any]) -> tuple[Callable[[dict[str, Any]], list[Path]],
                                                   Callable[[dict[str, Any]], dict[str, str]]]:
    """``(sources_at, origin_at)`` of an hls study's unit: a point whose build parameters
    differ from the default runs the RTL Vitis generated for that point
    (``build/<point>/hls/rtl``, checked current by ``flow.hls.check_generated``); the
    default point the default's. A point with no generated RTL, or a stale one, raises
    ``flow.hls.GeneratedRtlError`` saying how to generate it."""
    from agentsparse.flow import hls as flow_hls
    from agentsparse.flow import params as flow_params
    from agentsparse.harness import lib

    def changed(params: dict[str, Any]) -> dict[str, Any]:
        return {k: params[k] for k in build_keys
                if k in params and params[k] != defaults.get(k)}

    def build_of(params: dict[str, Any]) -> Path:
        return build_root(root) / flow_params.point_name(changed(params))

    def sources_at(params: dict[str, Any]) -> list[Path]:
        over = changed(params)
        if not over:
            return list(default_sources)
        build = build_of(params)
        part = st.target.get("part", "site")
        try:
            flow_hls.check_generated(root, st.top, build, build / "gen",
                                     None if part in (None, "", "site") else str(part),
                                     float(st.target.get("clk_mhz", 300)))
        except flow_hls.GeneratedRtlError as exc:
            sets = " ".join(f"{k}={v}" for k, v in sorted(over.items()))
            base = st.baseline_params or {}
            hint = HLS_POINT_HINT.format(
                sets=" --set ".join(f"{k}={v}" for k, v in sorted(over.items())),
                baseline=" (the baseline point: `asp regress --role baseline --through hls`)"
                if base and all(over.get(k) == v for k, v in base.items()) else "")
            why = str(exc).split(": run `asp regress")[0]
            raise flow_hls.GeneratedRtlError(
                f"{name} at {sets} is an hls point of its own: {why}; {hint}") from None
        gen = flow_hls.generated_files(build)
        extra = [*own_extra, *[f for f in gen if f not in own_extra]]
        return lib.with_library([*[s for s in extra if s not in closure], *closure])

    def origin_at(params: dict[str, Any]) -> dict[str, str]:
        return flow_hls.record_tools(flow_hls.read_manifest(build_of(params)))

    return sources_at, origin_at


def slot_params(overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    return op_config.params(overrides)
