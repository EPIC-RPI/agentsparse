"""The system manifest (``system.toml`` at the study root, format 1): its schema and
validator (``docs/system-check.md``, "The manifest").

Keys are strict at every level: an unknown key is an error, as for ``spec.json`` ("an
ignored field would change the numbers silently"). :func:`load` returns a
:class:`Manifest` or raises :class:`ManifestError` listing every problem found.

Tables: ``[system]`` (``format``, ``name``, ``emulator``, ``dims``, optional ``layout`` and
``spec``), ``[[probe]]``, ``[[quantiser]]``, ``[[region_guard]]``, ``[tolerance]`` and
``[controls]``. A probe's ``index`` names the axes its instances are keyed by (``step``
first, then ``layer`` or a ``dims`` name); its ``shape`` entries are integers or ``dims``
names. ``teacher = "layer"`` marks the block input (the layer op fed instance ``[s, l]``
predicts ``[s, l + 1]``; its layer axis runs ``0..layers``), ``teacher = "head"`` the
token (the head's argmax on the final block input), ``history = true`` the K/V appends a
layer is fed on later steps.
"""

from __future__ import annotations

import hashlib
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..errors import BridgeError

FORMAT = 1
FILE = "system.toml"
CLASSES = ("exact", "quantiser", "fp-basic", "fp-library")
DTYPES = ("int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "float16",
          "float32", "float64")
ROUNDINGS = ("half_even", "half_away")
RANGES = ("prompt",)
TEACHERS = ("layer", "head")
#: probe roles (format 1, optional): the token fed at each step, the head's input codes,
#: the kernel's top-2 logit values and ids, and a quantiser's values before rounding
#: the forms of a quantiser's ``rule_evidence``: a record id (the framework's id format) or a
#: file digest
EVIDENCE = re.compile(r"^(\d{8}T\d{6}-[0-9a-f]{6}|sha256:[0-9a-f]{64})$")

ROLES = ("token_fed", "head_codes", "top2_values", "top2_ids", "values")

SYSTEM_KEYS = {"format", "name", "emulator", "layout", "spec", "dims", "measurement"}
MEASUREMENT_KEYS = {"file", "sha256"}
PROBE_KEYS = {"name", "index", "dtype", "shape", "class", "quantiser", "region", "teacher",
              "history", "optional", "role"}
QUANT_KEYS = {"name", "rule", "eps_code", "upstream", "delta_code", "tie_rate",
              "rule_evidence"}
RULE_KEYS = {"rounding", "qmax", "qmin", "zero_point"}
GUARD_KEYS = {"region", "range"}
TOL_KEYS = {"fp-basic", "fp-library", "tie_budget", "logit_tie", "tie_k", "head_tie",
            "head_tie_rate"}
TOP_KEYS = {"system", "probe", "quantiser", "region_guard", "tolerance", "controls"}

#: defaults of ``[tolerance]`` (docs/system-check.md, "Tolerance")
DEFAULT_ULP = 0
DEFAULT_BLOCK_REL = 1e-6
DEFAULT_MAX_TIE_FLIPS = 2
DEFAULT_CONFIDENCE = 0.999
DEFAULT_LOGIT_TIE = 1e-3
#: a tie lies within tie_k times the declared upstream error of its boundary
DEFAULT_TIE_K = 2.0


class ManifestError(BridgeError):
    """The manifest is not valid; ``problems`` lists every finding."""

    def __init__(self, path: Path | str, problems: list[str]) -> None:
        super().__init__(f"{path}: " + "; ".join(problems))
        self.problems = problems


@dataclass(frozen=True)
class Probe:
    name: str
    index: tuple[str, ...]
    dtype: str
    shape: tuple[int | str, ...]
    cls: str
    region: str
    quantiser: str | None = None
    teacher: str | None = None
    history: bool = False
    optional: bool = False
    role: str | None = None


@dataclass(frozen=True)
class Quantiser:
    name: str
    rounding: str
    qmax: int
    eps_code: float
    upstream: str
    zero_point: int = 0
    delta_code: float | None = None
    tie_rate: float | None = None
    #: declared lower clamp of the code (after the zero point); None: format 1's -qmax
    qmin: int | None = None
    #: the probe that holds a per-vector zero point (the emulator passes its own)
    zero_point_probe: str | None = None
    #: a unit-level record (id or file digest) the study declares covers the rounding rule
    rule_evidence: str | None = None

    @property
    def lo(self) -> int:
        """The smallest code. Without ``qmin`` the format-1 meaning: the rounded value
        clamped to ``[-qmax, qmax]``, then the static zero point added."""
        return self.qmin if self.qmin is not None else -self.qmax + self.zero_point

    @property
    def hi(self) -> int:
        """The largest code (``qmax``; without ``qmin``, ``qmax`` plus the static zero
        point, as format 1 had it)."""
        return self.qmax if self.qmin is not None else self.qmax + self.zero_point

    def rule_text(self) -> str:
        z = (f", zero point from probe {self.zero_point_probe}" if self.zero_point_probe
             else f", zero point {self.zero_point}" if self.zero_point else "")
        return f"{self.rounding}, codes {self.lo}..{self.hi}{z}"


@dataclass(frozen=True)
class Guard:
    region: str
    range: str


@dataclass(frozen=True)
class Tolerance:
    ulp: int = DEFAULT_ULP
    block_rel: float = DEFAULT_BLOCK_REL
    max_tie_flips: int = DEFAULT_MAX_TIE_FLIPS
    confidence: float = DEFAULT_CONFIDENCE
    logit_tie: float = DEFAULT_LOGIT_TIE
    #: teacher-forced: the kernel's token may trail the emulator's top logit by this much
    #: (the head's own float error on the kernel's state; 0: only an exact tie)
    head_tie: float = 0.0
    #: teacher-forced logit ties expected per step (None: the share of checked steps whose
    #: top-2 margin is within head_tie, an upper bound)
    head_tie_rate: float | None = None
    tie_k: float = DEFAULT_TIE_K

    def as_dict(self) -> dict[str, Any]:
        return {"fp-basic": {"ulp": self.ulp},
                "fp-library": {"block_rel": self.block_rel,
                               "max_tie_flips": self.max_tie_flips},
                "tie_budget": {"confidence": self.confidence}, "logit_tie": self.logit_tie,
                "head_tie": self.head_tie, "head_tie_rate": self.head_tie_rate,
                "tie_k": self.tie_k}


@dataclass
class Manifest:
    path: Path
    sha256: str
    name: str
    emulator: str
    dims: dict[str, int]
    probes: list[Probe]
    quantisers: dict[str, Quantiser]
    guards: list[Guard]
    tolerance: Tolerance
    controls: list[str]
    layout: str | None = None
    spec: str | None = None
    measurement: dict[str, str] | None = None
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def root(self) -> Path:
        """The directory of the manifest: relative paths in it are taken against it."""
        return self.path.parent

    @property
    def layers(self) -> int:
        return int(self.dims.get("layers", 0))

    def probe(self, name: str) -> Probe:
        for p in self.probes:
            if p.name == name:
                return p
        raise KeyError(name)

    def teacher(self, kind: str) -> Probe | None:
        """The probe with ``teacher = kind`` (``layer`` or ``head``), if declared."""
        return next((p for p in self.probes if p.teacher == kind), None)

    def history(self) -> Probe | None:
        """The first history probe (one is the common case)."""
        return next((p for p in self.probes if p.history), None)

    def histories(self) -> list[Probe]:
        """Every history probe: each a tensor of earlier steps' appends the layer is fed,
        with its own quantiser."""
        return [p for p in self.probes if p.history]

    def role(self, role: str, quantiser: str | None = None) -> Probe | None:
        """The probe of ``role`` (for ``values``, the one of ``quantiser``)."""
        return next((p for p in self.probes if p.role == role and (
            quantiser is None or p.quantiser == quantiser)), None)

    def history_key(self, probe: Probe) -> str:
        """The prompt state's key of a history probe: ``history`` when it is the only one,
        else ``history.<name>``."""
        return "history" if len(self.histories()) == 1 else f"history.{probe.name}"

    def regions(self) -> list[str]:
        out: list[str] = []
        for p in self.probes:
            if p.region not in out:
                out.append(p.region)
        return out

    def shape_of(self, probe: Probe) -> tuple[int, ...]:
        """One instance's shape, ``dims`` names resolved."""
        return tuple(int(s) if isinstance(s, int) else int(self.dims[s]) for s in probe.shape)

    def extent(self, probe: Probe, axis: str, steps: int) -> int:
        """How many instances ``probe`` has along ``axis`` in a run of ``steps`` steps."""
        if axis == "step":
            return steps
        if axis == "layer":
            return self.layers + (1 if probe.teacher == "layer" else 0)
        return int(self.dims[axis])

    def array_shape(self, probe: Probe, steps: int) -> tuple[int, ...]:
        """The shape of a probe's whole array in a run directory: index axes, then shape."""
        return tuple(self.extent(probe, a, steps) for a in probe.index) + self.shape_of(probe)


def _keys(where: str, table: Any, allowed: set[str], required: set[str],
          out: list[str]) -> dict[str, Any]:
    if not isinstance(table, dict):
        out.append(f"{where}: a table is expected")
        return {}
    for k in sorted(set(table) - allowed):
        out.append(f"{where}: unknown key {k!r}")
    for k in sorted(required - set(table)):
        out.append(f"{where}: missing key {k!r}")
    return table


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _num(v: Any) -> bool:
    return isinstance(v, int | float) and not isinstance(v, bool)


def _probe(k: int, t: dict[str, Any], dims: dict[str, int], qnames: set[str],
           out: list[str]) -> Probe | None:
    where = f"probe {t.get('name', k)!r}"
    _keys(where, t, PROBE_KEYS, {"name", "index", "dtype", "shape", "class"}, out)
    n0 = len(out)
    name, cls = t.get("name"), t.get("class")
    if not isinstance(name, str) or not name:
        out.append(f"{where}: name must be a non-empty string")
    if "region" not in t:
        out.append(f"{where}: no region (every probe is read from a declared region)")
    elif not isinstance(t["region"], str) or not t["region"]:
        out.append(f"{where}: region must be a non-empty string")
    if cls not in CLASSES:
        out.append(f"{where}: class {cls!r} is not one of {', '.join(CLASSES)}")
    if t.get("dtype") not in DTYPES:
        out.append(f"{where}: dtype {t.get('dtype')!r} is not one of {', '.join(DTYPES)}")
    index = t.get("index")
    if not isinstance(index, list) or not index or index[0] != "step":
        out.append(f"{where}: index must be a list starting with 'step'")
        index = []
    for a in index[1:]:
        if a != "layer" and a not in dims:
            out.append(f"{where}: index axis {a!r} is neither 'layer' nor a dims name")
    if len(set(index)) != len(index):
        out.append(f"{where}: index repeats an axis")
    shape = t.get("shape")
    if not isinstance(shape, list):
        out.append(f"{where}: shape must be a list")
        shape = []
    for s in shape:
        if not ((_is_int(s) and s >= 0) or (isinstance(s, str) and s in dims)):
            out.append(f"{where}: shape entry {s!r} is neither a non-negative integer nor "
                       "a dims name")
    q = t.get("quantiser")
    role = t.get("role")
    if role is not None and role not in ROLES:
        out.append(f"{where}: role {role!r} is not one of {', '.join(ROLES)}")
        role = None
    if role == "values":
        if not isinstance(q, str) or q not in qnames:
            out.append(f"{where}: a values probe names the quantiser it holds the values of")
        if cls not in ("fp-basic", "fp-library", "exact") or not str(
                t.get("dtype", "")).startswith("float"):
            out.append(f"{where}: a values probe holds floats (code units, before rounding)")
    elif cls == "quantiser":
        if not isinstance(q, str) or q not in qnames:
            out.append(f"{where}: a quantiser probe names a declared [[quantiser]] "
                       f"(got {q!r})")
        if not str(t.get("dtype", "")).startswith(("int", "uint")):
            out.append(f"{where}: a quantiser probe holds integer codes")
    elif q is not None:
        out.append(f"{where}: only a quantiser or values probe names a quantiser")
    is_int = str(t.get("dtype", "")).startswith(("int", "uint"))
    if role == "token_fed" and (list(index) != ["step"] or shape != [] or not is_int
                                or cls != "exact"):
        out.append(f"{where}: a token_fed probe is an exact integer token per step (index "
                   "['step'], shape [])")
    if role == "head_codes" and (list(index) != ["step"] or cls != "quantiser"):
        out.append(f"{where}: a head_codes probe is the head quantiser's codes per step "
                   "(index ['step'], class quantiser)")
    if role in ("top2_values", "top2_ids") and (list(index) != ["step"] or shape != [2]):
        out.append(f"{where}: a {role} probe has index ['step'] and shape [2]")
    if role == "top2_ids" and (not is_int or cls != "exact"):
        out.append(f"{where}: a top2_ids probe holds exact integer token ids")
    if role == "top2_values" and (cls == "quantiser" or is_int):
        out.append(f"{where}: a top2_values probe holds float logits")
    teacher = t.get("teacher")
    if teacher is not None:
        if teacher not in TEACHERS:
            out.append(f"{where}: teacher {teacher!r} is not one of {', '.join(TEACHERS)}")
        elif teacher == "layer" and list(index) != ["step", "layer"]:
            out.append(f"{where}: a teacher = 'layer' probe has index ['step', 'layer']")
        elif teacher == "head" and (list(index) != ["step"] or shape != [] or
                                    not str(t.get("dtype", "")).startswith("int")):
            out.append(f"{where}: a teacher = 'head' probe is an integer token per step "
                       "(index ['step'], shape [])")
        if teacher == "layer" and cls == "quantiser":
            out.append(f"{where}: the block input is a float or exact probe")
    for flag in ("history", "optional"):
        if flag in t and not isinstance(t[flag], bool):
            out.append(f"{where}: {flag} must be true or false")
    if t.get("history") and (list(index) != ["step", "layer"] or cls != "quantiser"):
        out.append(f"{where}: a history probe is a quantiser probe with index "
                   "['step', 'layer']")
    if len(out) > n0:
        return None
    return Probe(name=name, index=tuple(index), dtype=t["dtype"], shape=tuple(shape),
                 cls=cls, region=t["region"], quantiser=q, teacher=teacher,
                 history=bool(t.get("history", False)),
                 optional=bool(t.get("optional", False)), role=role)


def _quantiser(k: int, t: dict[str, Any], out: list[str]) -> Quantiser | None:
    where = f"quantiser {t.get('name', k)!r}"
    _keys(where, t, QUANT_KEYS, {"name", "rule", "eps_code", "upstream"}, out)
    n0 = len(out)
    rule = t.get("rule")
    rounding, qmax, zp, qmin = "half_even", 0, 0, None
    if isinstance(rule, str):
        out.append(f"{where}: rule {rule!r}: format 1 takes a table {{rounding, qmax}}; "
                   "a rule named from spec.json is not read in format 1")
    elif isinstance(rule, dict):
        _keys(f"{where} rule", rule, RULE_KEYS, {"rounding", "qmax"}, out)
        rounding, qmax, zp = rule.get("rounding"), rule.get("qmax"), rule.get("zero_point", 0)
        qmin = rule.get("qmin")
        if rounding not in ROUNDINGS:
            out.append(f"{where}: rounding {rounding!r} is not one of {', '.join(ROUNDINGS)}")
        if not _is_int(qmax) or (qmax <= 0 and qmin is None):
            out.append(f"{where}: qmax must be a positive integer (or any integer with qmin)")
        if qmin is not None and (not _is_int(qmin) or not _is_int(qmax) or qmin >= qmax):
            out.append(f"{where}: qmin must be an integer below qmax")
        if not (_is_int(zp) or (isinstance(zp, str) and zp)):
            out.append(f"{where}: zero_point must be an integer or the name of a probe "
                       "holding a per-vector zero point")
    elif "rule" in t:
        out.append(f"{where}: rule must be a table")
    eps = t.get("eps_code")
    if not _num(eps) or not 0 < eps < 0.5:
        out.append(f"{where}: eps_code must be a number in (0, 0.5) (code units)")
    delta = t.get("delta_code")
    if delta is not None and (not _num(delta) or delta < 0):
        out.append(f"{where}: delta_code must be a non-negative number (code units)")
    rate = t.get("tie_rate")
    if rate is not None and (not _num(rate) or not 0 <= rate <= 1):
        out.append(f"{where}: tie_rate must be a number in [0, 1] (ties per code)")
    ev = t.get("rule_evidence")
    if ev is not None and (not isinstance(ev, str) or not EVIDENCE.match(ev)):
        out.append(f"{where}: rule_evidence {ev!r} is neither a record id "
                   "(YYYYMMDDTHHMMSS-xxxxxx) nor a file digest (sha256:<64 hex digits>)")
    if t.get("upstream") not in CLASSES:
        out.append(f"{where}: upstream {t.get('upstream')!r} is not one of "
                   f"{', '.join(CLASSES)}")
    if len(out) > n0:
        return None
    return Quantiser(name=str(t["name"]), rounding=str(rounding), qmax=int(qmax),
                     eps_code=float(eps), upstream=str(t["upstream"]),
                     zero_point=zp if _is_int(zp) else 0,
                     delta_code=None if delta is None else float(delta),
                     tie_rate=None if rate is None else float(rate),
                     qmin=None if qmin is None else int(qmin),
                     zero_point_probe=zp if isinstance(zp, str) else None,
                     rule_evidence=ev if isinstance(ev, str) and ev else None)


def _tolerance(t: Any, out: list[str]) -> Tolerance:
    t = _keys("[tolerance]", t, TOL_KEYS, set(), out) if t is not None else {}
    kw: dict[str, Any] = {}
    fb = _keys("[tolerance] fp-basic", t.get("fp-basic", {}), {"ulp"}, set(), out)
    if "ulp" in fb:
        if not _is_int(fb["ulp"]) or fb["ulp"] < 0:
            out.append("[tolerance] fp-basic.ulp must be a non-negative integer")
        else:
            kw["ulp"] = fb["ulp"]
    fl = _keys("[tolerance] fp-library", t.get("fp-library", {}),
               {"block_rel", "max_tie_flips"}, set(), out)
    if "block_rel" in fl:
        if not _num(fl["block_rel"]) or fl["block_rel"] <= 0:
            out.append("[tolerance] fp-library.block_rel must be a positive number")
        else:
            kw["block_rel"] = float(fl["block_rel"])
    if "max_tie_flips" in fl:
        if not _is_int(fl["max_tie_flips"]) or fl["max_tie_flips"] < 0:
            out.append("[tolerance] fp-library.max_tie_flips must be a non-negative integer")
        else:
            kw["max_tie_flips"] = fl["max_tie_flips"]
    tb = _keys("[tolerance] tie_budget", t.get("tie_budget", {}), {"confidence"}, set(), out)
    if "confidence" in tb:
        if not _num(tb["confidence"]) or not 0 < tb["confidence"] < 1:
            out.append("[tolerance] tie_budget.confidence must be in (0, 1)")
        else:
            kw["confidence"] = float(tb["confidence"])
    if "logit_tie" in t:
        if not _num(t["logit_tie"]) or t["logit_tie"] < 0:
            out.append("[tolerance] logit_tie must be a non-negative number")
        else:
            kw["logit_tie"] = float(t["logit_tie"])
    if "head_tie" in t:
        if not _num(t["head_tie"]) or t["head_tie"] < 0:
            out.append("[tolerance] head_tie must be a non-negative number")
        else:
            kw["head_tie"] = float(t["head_tie"])
    if "head_tie_rate" in t:
        if not _num(t["head_tie_rate"]) or not 0 <= t["head_tie_rate"] <= 1:
            out.append("[tolerance] head_tie_rate must be in [0, 1] (logit ties per step)")
        else:
            kw["head_tie_rate"] = float(t["head_tie_rate"])
    if "tie_k" in t:
        if not _num(t["tie_k"]) or t["tie_k"] <= 0:
            out.append("[tolerance] tie_k must be a positive number")
        else:
            kw["tie_k"] = float(t["tie_k"])
    return Tolerance(**kw)


def validate(raw: dict[str, Any], root: Path,
             check_files: bool = True) -> tuple[dict[str, Any], list[str]]:
    """``(parts, problems)``: the parsed parts of a manifest read from ``root`` and every
    problem found (empty when valid). ``check_files=False`` checks the format only: the
    files it names (emulator, layout, spec, measurement) need not exist yet."""
    out: list[str] = []
    for k in sorted(set(raw) - TOP_KEYS):
        out.append(f"unknown top-level key {k!r}")
    sysd = _keys("[system]", raw.get("system"), SYSTEM_KEYS,
                 {"format", "name", "emulator", "dims"}, out)
    if sysd.get("format") != FORMAT:
        out.append(f"[system] format {sysd.get('format')!r}: this reader knows format "
                   f"{FORMAT}")
    if not isinstance(sysd.get("name"), str):
        out.append("[system] name must be a string")
    emu = sysd.get("emulator")
    if not isinstance(emu, str) or ":" not in emu:
        out.append("[system] emulator must be 'path/to/file.py:ClassName'")
    elif check_files and not (root / emu.rsplit(":", 1)[0]).is_file():
        out.append(f"[system] emulator file {emu.rsplit(':', 1)[0]} does not exist")
    for key in ("layout", "spec"):
        v = sysd.get(key)
        if v is not None and (not isinstance(v, str) or (
                check_files and not (root / v).is_file())):
            out.append(f"[system] {key} {v!r} is not a file beside the manifest")
    meas = sysd.get("measurement")
    if meas is not None:
        meas = _keys("[system] measurement", meas, MEASUREMENT_KEYS, MEASUREMENT_KEYS, out)
        if not isinstance(meas.get("file"), str) or not isinstance(meas.get("sha256"), str):
            out.append("[system] measurement names a file and its sha256")
            meas = None
        elif check_files and not (root / meas["file"]).is_file():
            out.append(f"[system] measurement file {meas['file']} does not exist")
    dims_raw = sysd.get("dims", {})
    dims: dict[str, int] = {}
    if not isinstance(dims_raw, dict):
        out.append("[system] dims must be a table")
    else:
        for k, v in dims_raw.items():
            if not _is_int(v) or v <= 0:
                out.append(f"[system] dims.{k} must be a positive integer")
            else:
                dims[k] = v
        if "layers" not in dims:
            out.append("[system] dims.layers is required")
    quants: dict[str, Quantiser] = {}
    qlist = raw.get("quantiser", [])
    if not isinstance(qlist, list):
        out.append("[[quantiser]] must be an array of tables")
        qlist = []
    for k, t in enumerate(qlist):
        q = _quantiser(k, t if isinstance(t, dict) else {}, out)
        if q is not None:
            if q.name in quants:
                out.append(f"quantiser {q.name!r} is declared twice")
            quants[q.name] = q
    qnames = {str(t.get("name")) for t in qlist if isinstance(t, dict)}
    probes: list[Probe] = []
    plist = raw.get("probe", [])
    if not isinstance(plist, list) or not plist:
        out.append("at least one [[probe]] is required")
        plist = []
    for k, t in enumerate(plist):
        p = _probe(k, t if isinstance(t, dict) else {}, dims, qnames, out)
        if p is not None:
            if any(x.name == p.name for x in probes):
                out.append(f"probe {p.name!r} is declared twice")
            probes.append(p)
    for kind in TEACHERS:
        if sum(1 for p in probes if p.teacher == kind) > 1:
            out.append(f"more than one probe has teacher = {kind!r}")
    for role in ROLES:
        if role != "values" and sum(1 for p in probes if p.role == role) > 1:
            out.append(f"more than one probe has role = {role!r}")
    vq = [p.quantiser for p in probes if p.role == "values"]
    if len(vq) != len(set(vq)):
        out.append("two values probes name the same quantiser")
    hq = [p.quantiser for p in probes if p.history]
    if len(hq) != len(set(hq)):
        out.append("two history probes name the same quantiser")
    pnames = {p.name: p for p in probes}
    for q in quants.values():
        if q.zero_point_probe is None:
            continue
        zp = pnames.get(q.zero_point_probe)
        if zp is None:
            out.append(f"quantiser {q.name!r}: zero_point names no probe "
                       f"{q.zero_point_probe!r}")
        elif zp.cls != "exact" or not zp.dtype.startswith(("int", "uint")):
            out.append(f"quantiser {q.name!r}: its zero-point probe {zp.name} is an exact "
                       "integer probe")
    regions = {p.region for p in probes}
    guards: list[Guard] = []
    glist = raw.get("region_guard", [])
    for k, t in enumerate(glist if isinstance(glist, list) else []):
        t = _keys(f"region_guard {k}", t, GUARD_KEYS, GUARD_KEYS, out)
        if t.get("region") not in regions:
            out.append(f"region_guard {k}: region {t.get('region')!r} is no probe's region")
        if t.get("range") not in RANGES:
            out.append(f"region_guard {k}: range {t.get('range')!r} is not one of "
                       f"{', '.join(RANGES)}")
        if t.get("range") == "prompt" and sum(
                1 for p in probes if p.history and p.region == t.get("region")) != 1:
            out.append(f"region_guard {k}: range 'prompt' needs exactly one history probe "
                       f"in region {t.get('region')!r}")
        guards.append(Guard(region=str(t.get("region")), range=str(t.get("range"))))
    tol = _tolerance(raw.get("tolerance"), out)
    ctl = _keys("[controls]", raw.get("controls", {}), {"default"}, set(), out)
    controls = ctl.get("default", [])
    if not isinstance(controls, list) or not all(isinstance(c, str) for c in controls):
        out.append("[controls] default must be a list of strings")
        controls = []
    else:
        from .faults import parse

        for c in controls:
            try:
                parse(c)
            except BridgeError as exc:
                out.append(f"[controls] {exc}")
    parts = {"name": sysd.get("name"), "emulator": emu, "dims": dims, "probes": probes,
             "quantisers": quants, "guards": guards, "tolerance": tol,
             "controls": list(controls), "layout": sysd.get("layout"),
             "spec": sysd.get("spec"), "measurement": meas}
    return parts, out


def load(path: str | Path, check_files: bool = True) -> Manifest:
    """Read and validate a manifest (a file, or a directory holding ``system.toml``);
    ``check_files=False``: the format only (:func:`validate`)."""
    p = Path(path)
    if p.is_dir():
        p = p / FILE
    try:
        data = p.read_bytes()
    except OSError as exc:
        raise ManifestError(p, [f"cannot read: {exc.strerror}"]) from None
    try:
        raw = tomllib.loads(data.decode())
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as exc:
        raise ManifestError(p, [f"not TOML: {exc}"]) from None
    parts, problems = validate(raw, p.resolve().parent, check_files)
    if problems:
        raise ManifestError(p, problems)
    return Manifest(path=p.resolve(), sha256=hashlib.sha256(data).hexdigest(), raw=raw,
                    **parts)


def describe(m: Manifest) -> list[str]:
    """What the manifest declares, as lines (``asp bridge system audit --describe``)."""
    t = m.tolerance
    lines = [f"system {m.name} (format {FORMAT}): {m.path}",
             f"  manifest sha256 {m.sha256}",
             f"  emulator {m.emulator}",
             "  dims " + ", ".join(f"{k}={v}" for k, v in m.dims.items())]
    if m.layout:
        lines.append(f"  layout {m.layout} (named and digested; format 1 reads logical "
                     "tensors, not the layout)")
    lines.append("probes:")
    for p in m.probes:
        role = (f", teacher {p.teacher}" if p.teacher else "") + (
            ", history" if p.history else "") + (", optional" if p.optional else "") + (
            f", role {p.role}" if p.role else "")
        q = f" ({p.quantiser})" if p.quantiser else ""
        shape = "[" + ", ".join(str(s) for s in p.shape) + "]"
        lines.append(f"  {p.name:<16} [{', '.join(p.index)}] {p.dtype} {shape} class "
                     f"{p.cls}{q}, region {p.region}{role}")
    if m.quantisers:
        lines.append("quantisers:")
        for q in m.quantisers.values():
            delta = ("" if q.delta_code is None else f", delta_code {q.delta_code:g}") + (
                "" if q.tie_rate is None else f", tie_rate {q.tie_rate:g}")
            lines.append(f"  {q.name:<16} {q.rule_text()}, eps_code "
                         f"{q.eps_code:g}, upstream {q.upstream}{delta}")
    lines.append("regions: " + ", ".join(m.regions()))
    for g in m.guards:
        lines.append(f"guard: region {g.region}, range {g.range} (must not change)")
    lines.append(f"tolerance: fp-basic ulp {t.ulp}; fp-library block_rel {t.block_rel:g}, "
                 f"max_tie_flips {t.max_tie_flips}; tie budget confidence {t.confidence:g}; "
                 f"logit_tie {t.logit_tie:g} (free-running); head_tie {t.head_tie:g} "
                 f"(teacher-forced token)"
                 + ("" if t.head_tie_rate is None else f", head_tie_rate {t.head_tie_rate:g}")
                 + f"; tie_k {t.tie_k:g}")
    lines.append("controls (default): " + (", ".join(m.controls) or "none"))
    if m.measurement:
        lines.append(f"measurement: {m.measurement['file']} (sha256 "
                     f"{m.measurement['sha256'][:12]})")
    return lines


__all__ = ["CLASSES", "FILE", "FORMAT", "ROLES", "Guard", "Manifest", "ManifestError", "Probe",
           "Quantiser", "Tolerance", "describe", "load", "validate"]
