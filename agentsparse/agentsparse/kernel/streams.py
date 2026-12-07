"""A kernel's streams and word layouts as checked data: the layout file (TOML).

Before 2026-11-27 a kernel study's contract defined its ~37 streams and their word layouts
in prose, and each unit study copied them by hand into SystemVerilog, C++ and Python; a
change reached the units only by re-reading the prose, and a stale copy was found only
when a unit misread a word. The layout file holds them once; :func:`load` validates it
and :mod:`.emit` writes the three forms a unit needs. Format (contract ``study.md``,
"``[kernel]``")::

    [layouts]
    kernel = "my-kernel"            # the kernel study's name (stamped on every header)
    prefix = "DK"                   # generated names: DK_<FORMAT>_<FIELD>_LSB, ...
    units  = ["seq", "quant", "lin"]         # every stream end inside the kernel
    params = { W_E = 16, BEAT_W = 256 }       # optional: named parameters and defaults

    [enum.matrix]                   # an enumeration: name -> value
    width  = 8                      # optional: the field width it is for
    values = { qkv = 0, o = 1, gu = 2, down = 3, head = 4 }
    # bits = true                   # the values are bit positions (a flags byte)
    # unit = "lin"                  # optional: emitted to that unit and its peers only

    [format.xq_hdr]                 # one word layout
    width = 256
    rest  = "zero"                  # optional: bits no field covers are 0 (else: an error)
    field = [
      { name = "s_x",   bits = "31:0",  type = "f32", doc = "informational" },
      { name = "z",     bits = "39:32" },
      { name = "a4",    bits = "40",    type = "flag" },
      { name = "site",  bits = "63:48", enum = "matrix" },
      { name = "n",     bits = "95:64" },
      { name = "magic", bits = "127:96", value = 0x58510001 },
    ]
    # an array: { name = "code", bits = "7:0", count = 32 } is element i at 8 i .. 8 i + 7

    [[stream]]
    name     = "xq"
    id       = "S8"                 # optional: the contract's label
    producer = "d_quant"            # a unit; a list makes one stream per unit listed
    consumer = "lin"                # (never both lists)
    formats  = ["xq_hdr", "xq_codes"]   # the words it carries, all of one width
    last     = "sideband"           # "none", "sideband" (a bit beside the word), or a field
    frame    = "header word, then ceil(n / 32) code words; last on the final word"
    # count = "NP"                  # optional: a bundle, NP parallel streams of these
    #                               # formats between the same two units (an expression)
    # external = "producer"         # that end is outside the kernel (the host, a memory)

**Bundles and families** (2026-11-27): one concept each, not two names for one. A
stream's ``count`` makes it a **bundle**: ``count`` lanes of the same formats between the
same producer and consumer, packed in one port group (lane k at bit k of valid and ready,
slice k of each payload; hardware-style I2, ``[stream x N]``), as the lane groups' rows
reach the collector. A list of units on one side makes a **family**: one stream per unit
listed, each its own port group at a different unit (``cmd_<unit>``). The two do not
combine in one entry.

**Named parameters** (added 2026-11-27, review of the first version): a format's
``width``, a field's ``bits`` (each end) and ``count`` may be an expression of integers,
``[layouts] params`` names, ``+ - * / %`` (``/`` exact) and parentheses, e.g. ``width =
"32*W_E"``, ``bits = "32*W_E-1:0"``. The file is checked at its defaults, and at any
other values :func:`loads` is given (a unit study's point); :mod:`.emit` writes the
expressions, so one header serves every point of a unit study whose parameters name them.

Field ``type``: ``uint`` (default), ``int`` (two's complement), ``f32`` (binary32 bits),
``flag`` (one bit); ``enum = "<name>"`` names its values; ``value`` makes it a constant.
Checked: names unique and identifiers; every field inside its word, no two overlapping,
every bit covered unless ``rest = "zero"``; constants and enumeration values fit their
fields; every enumeration a field names exists; every unit a stream names is in
``units``, unless that end is ``external``; every stream has exactly one producer and one
consumer per instance; a stream's formats have one width; a ``last`` field is one bit of
each of them; an f32 field names no enumeration; a bit-position enumeration names each
bit once; every unit of ``units`` is an end of some stream (a unit no stream names is
refused, not warned of: a unit list ahead of its streams is a list to shorten).
"""

from __future__ import annotations

import ast
import hashlib
import re
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

TYPES = ("uint", "int", "f32", "flag")
_OPS = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod)


def expr_names(text: str) -> set[str]:
    """The parameter names an expression reads (none for a plain integer)."""
    try:
        tree = ast.parse(str(text).strip(), mode="eval")
    except SyntaxError:
        return set()
    return {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}


def evaluate(text: Any, values: Mapping[str, int]) -> int:
    """An integer, or an expression of integers and ``values``' names (``+ - * / %``,
    ``/`` exact, parentheses); ValueError naming what does not read."""
    if isinstance(text, int) and not isinstance(text, bool):
        return text
    src = str(text).strip()
    try:
        tree = ast.parse(src, mode="eval")
    except SyntaxError:
        raise ValueError(f"{src!r} is not an expression") from None

    def ev(n: ast.AST) -> int:
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, int) \
                and not isinstance(n.value, bool):
            return n.value
        if isinstance(n, ast.Name):
            if n.id not in values:
                raise ValueError(f"{src!r}: {n.id} is not a [layouts] params name")
            return int(values[n.id])
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
            return -ev(n.operand)
        if isinstance(n, ast.BinOp) and isinstance(n.op, _OPS):
            a, b = ev(n.left), ev(n.right)
            if isinstance(n.op, ast.Add):
                return a + b
            if isinstance(n.op, ast.Sub):
                return a - b
            if isinstance(n.op, ast.Mult):
                return a * b
            if b == 0:
                raise ValueError(f"{src!r}: division by 0")
            if isinstance(n.op, ast.Div):
                if a % b:
                    raise ValueError(f"{src!r}: {a} / {b} is not exact")
                return a // b
            return a // b if isinstance(n.op, ast.FloorDiv) else a % b
        raise ValueError(f"{src!r}: only integers, parameter names, + - * / % and ()")

    return ev(tree)
LASTS = ("none", "sideband")
_IDENT = re.compile(r"[a-z_][a-z0-9_]*")


class LayoutError(ValueError):
    """A layout file that does not read or does not check: every problem, one per line."""

    def __init__(self, problems: list[str], where: str = "") -> None:
        self.problems = problems
        self.where = where
        head = f"{where}: " if where else ""
        super().__init__(head + "; ".join(problems))


@dataclass
class Enum:
    name: str
    values: dict[str, int]
    width: int = 0  # 0: not stated
    bits: bool = False  # values are bit positions
    unit: str = ""  # emitted to this unit and the units it shares a stream with
    doc: str = ""


@dataclass
class Field:
    name: str
    lsb: int
    width: int  # of one element
    type: str = "uint"
    enum: str = ""
    value: int | None = None  # a constant
    count: int = 1  # an array of count elements, element i at lsb + i * width
    doc: str = ""
    # as written (an integer's text, or an expression of [layouts] params names)
    lo_x: str = ""
    hi_x: str = ""
    count_x: str = "1"

    @property
    def msb(self) -> int:  # of element 0
        return self.lsb + self.width - 1

    @property
    def span(self) -> tuple[int, int]:  # (lowest, highest) bit of every element
        return self.lsb, self.lsb + self.width * self.count - 1


@dataclass
class Format:
    name: str
    width: int
    fields: list[Field]
    rest: str = ""  # "zero": bits no field covers are 0
    doc: str = ""
    width_x: str = ""  # as written

    @property
    def fixed(self) -> bool:
        """No quantity of the format reads a parameter."""
        return not (expr_names(self.width_x) or any(
            expr_names(f.lo_x) | expr_names(f.hi_x) | expr_names(f.count_x)
            for f in self.fields))

    def field(self, name: str) -> Field | None:
        return next((f for f in self.fields if f.name == name), None)


@dataclass
class Stream:
    name: str
    producers: list[str]  # one, or one per stream of a family
    consumers: list[str]
    formats: list[str]
    last: str = "none"  # none | sideband | a field name
    frame: str = ""
    id: str = ""
    count: str = ""  # a bundle: its lanes as written (an integer or a params expression)
    external: str = ""  # "producer" or "consumer": that end is outside the kernel
    doc: str = ""
    lanes: int = 0  # a bundle's count at the layouts' values (0: one stream)

    def links(self) -> list[tuple[str, str, str]]:
        """``(stream name, producer, consumer)`` of every stream this entry declares: a
        family (a list on one side) is one stream per unit listed, ``<name>_<unit>``."""
        if len(self.producers) > 1:
            return [(f"{self.name}_{p}", p, self.consumers[0]) for p in self.producers]
        if len(self.consumers) > 1:
            return [(f"{self.name}_{c}", self.producers[0], c) for c in self.consumers]
        return [(self.name, self.producers[0], self.consumers[0])]


@dataclass
class Layouts:
    kernel: str
    prefix: str
    units: list[str]
    enums: dict[str, Enum] = field(default_factory=dict)
    formats: dict[str, Format] = field(default_factory=dict)
    streams: list[Stream] = field(default_factory=list)
    sha256: str = ""  # of the file's bytes
    path: str = ""  # as given (relative to the kernel study)
    params: dict[str, int] = field(default_factory=dict)  # [layouts] params: defaults
    values: dict[str, int] = field(default_factory=dict)  # the values it was checked at

    def width(self, stream: Stream) -> int:
        return self.formats[stream.formats[0]].width

    def of_unit(self, unit: str) -> tuple[list[Stream], list[Stream]]:
        """The streams ``unit`` produces and those it consumes (a family's member
        counts for each side it names the unit on)."""
        prod = [s for s in self.streams if unit in s.producers and s.external != "producer"]
        cons = [s for s in self.streams if unit in s.consumers and s.external != "consumer"]
        return prod, cons

    def peers(self, unit: str) -> set[str]:
        """The units ``unit`` shares a stream with (itself included)."""
        out = {unit}
        for s in self.streams:
            for _, p, c in s.links():
                if unit in (p, c):
                    out |= {p, c}
        return out


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _bits(text: Any, values: Mapping[str, int]) -> tuple[int, int, str, str] | str:
    """``"hi:lo"`` or ``"n"`` (or an int; each end an expression) as ``(lsb, width, lo
    text, hi text)``; a string saying why when it does not read."""
    if isinstance(text, int) and not isinstance(text, bool):
        return (text, 1, str(text), str(text)) if text >= 0 else "a bit index >= 0"
    parts = str(text).split(":")
    if len(parts) not in (1, 2) or not all(p.strip() for p in parts):
        return "\"hi:lo\" or \"n\""
    hi_x = parts[0].strip()
    lo_x = parts[1].strip() if len(parts) == 2 else hi_x
    try:
        hi, lo = evaluate(hi_x, values), evaluate(lo_x, values)
    except ValueError as exc:
        return str(exc)
    if lo < 0 or hi < lo:
        return f"hi {hi} below lo {lo}" if hi < lo else "a bit index >= 0"
    return lo, hi - lo + 1, lo_x, hi_x


def _names(v: Any) -> list[str]:
    if isinstance(v, str):
        return [v]
    if isinstance(v, list) and v and all(isinstance(x, str) for x in v):
        return list(v)
    return []


def _int(v: Any) -> int | None:
    return v if isinstance(v, int) and not isinstance(v, bool) else None


def parse(raw: Mapping[str, Any],
          values: Mapping[str, int] | None = None) -> tuple[Layouts, list[str]]:
    """The layouts of a parsed layout file, its quantities evaluated at its ``[layouts]
    params`` defaults with ``values`` over them (names it does not declare are ignored),
    and every problem found while reading it."""
    bad: list[str] = []
    head = raw.get("layouts")
    if not isinstance(head, Mapping):
        return Layouts("", "", []), ["no [layouts] table (kernel, prefix, units)"]
    kernel = str(head.get("kernel") or "").strip()
    prefix = str(head.get("prefix") or "").strip()
    units = _names(head.get("units"))
    if not kernel:
        bad.append("[layouts] kernel: the kernel study's name is required")
    if not re.fullmatch(r"[A-Z][A-Z0-9_]*", prefix):
        bad.append(f"[layouts] prefix = {prefix!r}: an upper-case identifier (DK)")
    if not units:
        bad.append("[layouts] units: a list of the kernel's unit names is required")
    for u in units:
        if not _IDENT.fullmatch(u):
            bad.append(f"[layouts] units: {u!r} is not an identifier")
    if len(set(units)) != len(units):
        bad.append("[layouts] units: a unit is listed twice")
    out = Layouts(kernel, prefix, units)
    params = head.get("params") or {}
    if not isinstance(params, Mapping):
        bad.append("[layouts] params must be a table { NAME = number }")
        params = {}
    for k, v in params.items():
        if not re.fullmatch(r"[A-Z][A-Z0-9_]*", str(k)) or _int(v) is None:
            bad.append(f"[layouts] params: {k} = {v!r}: an upper-case name and an integer")
        else:
            out.params[str(k)] = v
    out.values = {**out.params, **{k: int(v) for k, v in (values or {}).items()
                                   if k in out.params}}

    enums = raw.get("enum") or {}
    if not isinstance(enums, Mapping):
        bad.append("[enum] must be tables [enum.<name>]")
        enums = {}
    for name, e in enums.items():
        where = f"[enum.{name}]"
        if not _IDENT.fullmatch(name) or not isinstance(e, Mapping):
            bad.append(f"{where}: a table with an identifier name")
            continue
        values = e.get("values")
        if not isinstance(values, Mapping) or not values:
            bad.append(f"{where}: values = {{ NAME = number, ... }} is required")
            continue
        vals: dict[str, int] = {}
        for k, v in values.items():
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", str(k)) or _int(v) is None \
                    or v < 0:
                bad.append(f"{where}: {k} = {v!r}: an identifier and a number >= 0")
                continue
            vals[str(k)] = v
        if len(set(vals.values())) != len(vals):
            bad.append(f"{where}: two names have one " + ("bit" if e.get("bits") else "value"))
        width = _int(e.get("width")) or 0
        if width and any(v >= (width if e.get("bits") else 2 ** width) for v in vals.values()):
            bad.append(f"{where}: a value does not fit {width} bit(s)")
        unit = str(e.get("unit") or "")
        if unit and unit not in units:
            bad.append(f"{where}: unit {unit!r} is not in [layouts] units")
        out.enums[name] = Enum(name, vals, width, bool(e.get("bits")), unit,
                               str(e.get("doc") or ""))

    formats = raw.get("format") or {}
    if not isinstance(formats, Mapping):
        bad.append("[format] must be tables [format.<name>]")
        formats = {}
    for name, f in formats.items():
        fmt = _format(name, f, out.enums, bad, out.values)
        if fmt is not None:
            out.formats[name] = fmt

    streams = raw.get("stream") or []
    if not isinstance(streams, list):
        bad.append("[[stream]] must be an array of tables")
        streams = []
    seen: set[str] = set()
    for i, s in enumerate(streams, 1):
        st = _stream(i, s, out, bad)
        if st is None:
            continue
        for link, _, _ in st.links():
            if link in seen:
                bad.append(f"[[stream]] {st.name}: stream {link} is declared twice")
            seen.add(link)
        out.streams.append(st)
    ends = {u for st in out.streams for _, p, c in st.links() for u in (p, c)}
    idle = [u for u in units if u not in ends]
    if idle and not bad:
        bad.append("[layouts] units: no stream names " + ", ".join(idle)
                   + " (list a unit once a stream ends at it)")
    return out, bad


def _format(name: str, f: Any, enums: dict[str, Enum], bad: list[str],
            values: Mapping[str, int]) -> Format | None:
    where = f"[format.{name}]"
    if not _IDENT.fullmatch(name) or not isinstance(f, Mapping):
        bad.append(f"{where}: a table with an identifier name")
        return None
    try:
        width = evaluate(f.get("width"), values) if f.get("width") is not None else 0
    except ValueError as exc:
        bad.append(f"{where}: width {exc}")
        return None
    if width <= 0:
        bad.append(f"{where}: width (bits of the word, > 0) is required")
        return None
    rest = str(f.get("rest") or "")
    if rest not in ("", "zero"):
        bad.append(f"{where}: rest = {rest!r}: only \"zero\"")
    fields: list[Field] = []
    for j, x in enumerate(f.get("field") or [], 1):
        fw = f"{where} field {j}"
        if not isinstance(x, Mapping) or not _IDENT.fullmatch(str(x.get("name") or "")):
            bad.append(f"{fw}: a table with an identifier name")
            continue
        fname = str(x["name"])
        fw = f"{where} field {fname}"
        span = _bits(x.get("bits"), values)
        if isinstance(span, str):
            bad.append(f"{fw}: bits = {x.get('bits')!r}: {span}")
            continue
        typ = str(x.get("type") or "uint")
        if typ not in TYPES:
            bad.append(f"{fw}: type {typ!r} is not one of {', '.join(TYPES)}")
        count_x = str(x.get("count", 1)).strip()
        try:
            count = evaluate(x.get("count", 1), values)
        except ValueError as exc:
            bad.append(f"{fw}: count {exc}")
            count = 1
        if count < 1:
            bad.append(f"{fw}: count must be >= 1")
            count = 1
        fld = Field(fname, span[0], span[1], typ, str(x.get("enum") or ""),
                    _int(x.get("value")), count, str(x.get("doc") or ""),
                    span[2], span[3], count_x)
        if fld.enum and typ == "f32":
            bad.append(f"{fw}: an f32 field names no enumeration")
        if "value" in x and fld.value is None:
            bad.append(f"{fw}: value must be a number")
        if typ == "flag" and fld.width != 1:
            bad.append(f"{fw}: a flag is one bit")
        if typ == "f32" and fld.width != 32:
            bad.append(f"{fw}: an f32 field is 32 bits")
        if fld.value is not None and not 0 <= fld.value < 2 ** fld.width:
            bad.append(f"{fw}: value {fld.value:#x} does not fit {fld.width} bit(s)")
        if fld.enum:
            e = enums.get(fld.enum)
            if e is None:
                bad.append(f"{fw}: enum {fld.enum!r} is not declared ([enum.{fld.enum}])")
            elif e.bits and max(e.values.values()) >= fld.width:
                bad.append(f"{fw}: enum {fld.enum} names bit {max(e.values.values())}, "
                           f"outside the field's {fld.width} bit(s)")
            elif not e.bits and max(e.values.values()) >= 2 ** fld.width:
                bad.append(f"{fw}: enum {fld.enum} has a value that does not fit "
                           f"{fld.width} bit(s)")
            elif e.width and e.width != fld.width:
                bad.append(f"{fw}: enum {fld.enum} is {e.width} bits wide, the field "
                           f"{fld.width}")
        lo, hi = fld.span
        if hi >= width:
            bad.append(f"{fw}: bits {hi}:{lo} are outside the {width}-bit word")
        if any(g.name == fname for g in fields):
            bad.append(f"{fw}: declared twice")
        fields.append(fld)
    owner: dict[int, str] = {}
    for fld in fields:
        for k in range(fld.count):
            for b in range(fld.lsb + k * fld.width, fld.lsb + (k + 1) * fld.width):
                if b < width and b in owner and owner[b] != fld.name:
                    bad.append(f"{where}: fields {owner[b]} and {fld.name} overlap at bit {b}")
                    break
                owner.setdefault(b, fld.name)
    free = [b for b in range(width) if b not in owner]
    if free and rest != "zero":
        bad.append(f"{where}: bits {_ranges(free)} are in no field (declare them, or "
                   "rest = \"zero\" when they are 0)")
    return Format(name, width, fields, rest, str(f.get("doc") or ""),
                  str(f.get("width")).strip())


def _ranges(bits: list[int]) -> str:
    out, start = [], bits[0]
    for a, b in zip(bits, [*bits[1:], None], strict=True):
        if b != a + 1:
            out.append(f"{a}:{start}" if a != start else f"{a}")
            start = b
    return ", ".join(out)


def _stream(i: int, s: Any, lay: Layouts, bad: list[str]) -> Stream | None:
    where = f"[[stream]] entry {i}"
    if not isinstance(s, Mapping) or not _IDENT.fullmatch(str(s.get("name") or "")):
        bad.append(f"{where}: a table with an identifier name")
        return None
    name = str(s["name"])
    where = f"[[stream]] {name}"
    prods, cons = _names(s.get("producer")), _names(s.get("consumer"))
    external = str(s.get("external") or "")
    if external not in ("", "producer", "consumer"):
        bad.append(f"{where}: external = {external!r}: \"producer\" or \"consumer\"")
    if not prods or not cons:
        bad.append(f"{where}: needs one producer and one consumer (a unit name each)")
        return None
    if len(prods) > 1 and len(cons) > 1:
        bad.append(f"{where}: a list on both sides: one stream must have exactly one "
                   "producer and one consumer")
        return None
    for side, names in (("producer", prods), ("consumer", cons)):
        if external == side:
            continue
        for u in names:
            if u not in lay.units:
                bad.append(f"{where}: {side} {u!r} is not in [layouts] units (or mark the "
                           f"end external = \"{side}\")")
    fmts = _names(s.get("formats") or s.get("format"))
    if not fmts:
        bad.append(f"{where}: formats = [\"<format>\", ...] is required")
    for fm in fmts:
        if fm not in lay.formats:
            bad.append(f"{where}: format {fm!r} is not declared ([format.{fm}])")
    known = [lay.formats[fm] for fm in fmts if fm in lay.formats]
    if len({f.width for f in known}) > 1:
        bad.append(f"{where}: its formats have different widths "
                   + ", ".join(f"{f.name} {f.width}" for f in known))
    last = str(s.get("last") or "none")
    if last not in LASTS:
        for f in known:
            g = f.field(last)
            if g is None or g.width != 1 or g.count != 1:
                bad.append(f"{where}: last = {last!r} is not a one-bit field of {f.name} "
                           "(or \"none\", \"sideband\")")
    count = str(s.get("count", "") or "").strip()
    n = 0
    if count:  # a bundle: count parallel streams between the same two units
        try:
            n = evaluate(count, lay.values)
        except ValueError as exc:
            bad.append(f"{where}: count {exc} (a bundle's lanes: an integer or an "
                       "expression of [layouts] params)")
        else:
            if n < 1:
                bad.append(f"{where}: count {count} is {n}: a bundle has at least one lane")
        if len(prods) > 1 or len(cons) > 1:
            bad.append(f"{where}: count (a bundle between two units) and a list of units "
                       "(a family, one stream per unit) do not go together")
    return Stream(name, prods, cons, fmts, last, str(s.get("frame") or ""),
                  str(s.get("id") or ""), count, external, str(s.get("doc") or ""), n)


def loads(data: bytes, where: str = "", values: Mapping[str, int] | None = None) -> Layouts:
    """The checked layouts of a layout file's bytes, at its ``[layouts] params`` defaults
    with ``values`` over them; :class:`LayoutError` with every problem when it does not
    read or check (at those values: a point can break a layout its defaults hold)."""
    try:
        raw = tomllib.loads(data.decode())
    except (UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        raise LayoutError([f"not TOML: {exc}"], where) from None
    lay, bad = parse(raw, values)
    if bad:
        if values and lay.values != lay.params:
            at = ", ".join(f"{k}={v}" for k, v in lay.values.items() if lay.params.get(k) != v)
            bad = [f"at {at}: {b}" for b in bad]
        raise LayoutError(bad, where)
    lay.sha256 = digest(data)
    lay.path = where
    return lay


def load(path: str | Path, rel: str = "", values: Mapping[str, int] | None = None) -> Layouts:
    p = Path(path)
    try:
        data = p.read_bytes()
    except OSError as exc:
        raise LayoutError([f"cannot read: {exc.strerror or exc}"], rel or str(p)) from None
    return loads(data, rel or p.name, values)
