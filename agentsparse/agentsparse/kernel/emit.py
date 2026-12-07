"""The three forms a unit study takes of its kernel's layouts: a SystemVerilog header for
RTL, a C++ header for HLS tasks and a Python module for golden models and benches.

Each is generated from the layout file alone (:mod:`.streams`), for one or more units of
one study (the formats of the streams they produce or consume, the enumerations those
name and those of the units they share a stream with) or for the whole kernel, and is
stamped in its first lines with the kernel study's name and commit, the layout file's path
and sha256, and the units. The same layouts, units, commit and parameter names always give
the same bytes, so a header is checked by generating it again (:func:`check_file`). Names,
the same in all three forms (prefix ``DK``)::

    DK_<FORMAT>_W                     bits of the word
    DK_<FORMAT>_<FIELD>_LSB, _MSB, _W bits of a field (of element 0 of an array)
    DK_<FORMAT>_<FIELD>_N             elements of an array (element i at LSB + i * W)
    DK_<FORMAT>_<FIELD>_VALUE         a constant field's value (a magic); in C++, a value
                                      wider than 64 bits is _VALUE_P0.. (32-bit pieces,
                                      low first) and _VALUE_PIECES, never a truncated one
    DK_<FORMAT>_OK(w)                 SV and C++: the word's constant fields hold their
                                      values and (a format with no parameter) its
                                      rest = "zero" bits are 0; Python: problems()
    DK_<ENUM>_<NAME>                  an enumeration's value (_BIT: a flag's bit position)
    DK_S_<STREAM>_W, DK_S_<STREAM>_LAST   a stream's word bits; 1 when its last is a
                                      sideband bit (the RTL port <s>_last, bit W of an HLS
                                      stream word), else 0
    DK_S_<STREAM>_N                   a bundle's lanes (the stream's ``count``: the N of
                                      the units' ``[stream x N]`` group)

**Parameters** (2026-11-27): a quantity written with ``[layouts] params`` names is emitted
as that expression when the unit study defines the name (``live``: its ``model/config.py``
parameters), reading the study's own generated parameter header (``` `W_E ``` from
``params.svh``, ``W_E`` from ``params.h``, ``config.PARAMS["W_E"]`` in Python), so one
committed header serves every point of the study; a name the study does not define is
written as the layout's default value. Parameterised headers rather than one per point,
because ``asp`` already renders the parameter headers per point (and ``ASP_PARAMS`` for
Python): a point needs no regeneration, and the golden step checks the layouts at the
point's values.

The SystemVerilog form follows the harnesses' slot headers (``st_params.svh``): an include
guard and ``` `define ``` lines, sized literals for values; it lives in ``hw/rtl/gen/``
(hardware-style S12: the GENERATED marker in the first lines; S8: widths from a generated
header). The C++ form is ``#define`` lines in the style of ``gen/params.h``, plain C++
(H3), in ``hw/hls/gen/``; its ``_OK(w)`` takes an ``HLS_UINT`` word (``w(hi, lo)``). The
Python form holds the same constants, ``pack``, ``unpack`` (which raises on a wrong
constant or a nonzero ``rest = "zero"`` bit unless ``strict=False``) and ``problems``, in
``model/gen/``. Nothing here checks that a unit's RTL or C++ uses these names.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from .streams import Enum, Format, LayoutError, Layouts, Stream, evaluate, expr_names

FORMS = ("sv", "cpp", "py")
#: where each form lives in a unit study, and its suffix
PLACES = {"sv": ("hw/rtl/gen", ".svh"), "cpp": ("hw/hls/gen", ".h"), "py": ("model/gen", ".py")}
#: the forms a unit study takes by default, by flavor
DEFAULT_FORMS = {"rtl": ("sv", "py"), "hls": ("cpp", "py")}
GENERATOR = "asp kernel streams emit"
_STAMP = re.compile(r"kernel (\S+) at (\S+); layouts (\S+) sha256 ([0-9a-f]{64}); unit (\S+)")
_NAME = re.compile(r"[A-Za-z_]\w*")


def rel_path(form: str, stem: str) -> str:
    """The generated file of ``form`` in a unit study, relative to its root."""
    where, suffix = PLACES[form]
    return f"{where}/{stem}{suffix}"


def units_of(units: str | Sequence[str]) -> tuple[str, ...]:
    if isinstance(units, str):
        return (units,) if units else ()
    return tuple(u for u in units if u)


def unit_label(units: str | Sequence[str]) -> str:
    """How a stamp names the units (``*``: the whole kernel)."""
    return ",".join(units_of(units)) or "*"


@dataclass
class Selection:
    formats: list[Format]
    enums: list[Enum]
    streams: list[Stream]
    produces: list[Stream]
    consumes: list[Stream]


def select(lay: Layouts, units: str | Sequence[str] = ()) -> Selection:
    """What a header for ``units`` holds (everything when there are none)."""
    us = units_of(units)
    if not us:
        streams = list(lay.streams)
        prod, cons = streams, []
    else:
        bad = [u for u in us if u not in lay.units]
        if bad:
            raise LayoutError([f"unit {u!r} is not in [layouts] units "
                               f"({', '.join(lay.units)})" for u in bad], lay.path)
        prod, cons = [], []
        for u in us:
            p, c = lay.of_unit(u)
            prod += [s for s in p if s not in prod]
            cons += [s for s in c if s not in cons]
        streams = [s for s in lay.streams if s in prod or s in cons]
    names = list(dict.fromkeys(f for s in streams for f in s.formats))
    formats = [lay.formats[n] for n in lay.formats if n in names or not us]
    used = {f.enum for fm in formats for f in fm.fields if f.enum}
    peers = set().union(*(lay.peers(u) for u in us)) if us else set(lay.units)
    enums = [e for e in lay.enums.values()
             if e.name in used or not us or (e.unit and e.unit in peers)]
    return Selection(formats, enums, streams, prod, cons)


def _id(*parts: str) -> str:
    return "_".join(p.upper() for p in parts)


def _enum_width(lay: Layouts, e: Enum) -> int:
    if e.width:
        return e.width
    for fm in lay.formats.values():
        for f in fm.fields:
            if f.enum == e.name:
                return f.width
    return max(32, max(e.values.values()).bit_length())


@dataclass
class Const:
    name: str
    value: int  # at the layouts' values
    expr: str = ""  # the expression, when it reads a parameter ("": the value stands)
    width: int = 0  # of a value literal (a constant, an enumeration value); 0: a position
    note: str = ""


def _x(text: str, value: int) -> str:
    return text if expr_names(text) else ""


def _width_x(lo_x: str, hi_x: str, width: int) -> str:
    if not (expr_names(lo_x) or expr_names(hi_x)):
        return ""
    return f"({hi_x}) - ({lo_x}) + 1"


def constants(lay: Layouts, sel: Selection) -> list[Const]:
    """Every constant a header defines, in order; a name defined twice is a
    :class:`LayoutError`."""
    p = lay.prefix
    out: list[Const] = []
    for s in sel.streams:
        links = s.links()
        ends = "; ".join(f"{a} -> {b}" for _, a, b in links[:3]) + (
            " ..." if len(links) > 3 else "")
        text = " ".join(x for x in (s.id, s.name + ":", ends, f"({s.frame})" if s.frame
                                    else "") if x)
        fm = lay.formats[s.formats[0]]
        out.append(Const(_id(p, "S", s.name, "W"), fm.width, _x(fm.width_x, fm.width), 0,
                         text))
        out.append(Const(_id(p, "S", s.name, "LAST"), int(s.last == "sideband"), "", 0,
                         "last: " + (f"field {s.last}" if s.last not in ("none", "sideband")
                                     else s.last)))
        if s.count:  # a bundle: its lanes ([stream x N] in the units' headers)
            out.append(Const(_id(p, "S", s.name, "N"), s.lanes, _x(s.count, s.lanes), 0,
                             "lanes of the bundle: lane k at bit k of valid and ready, "
                             "slice k of the payload"))
    for fm in sel.formats:
        out.append(Const(_id(p, fm.name, "W"), fm.width, _x(fm.width_x, fm.width), 0,
                         fm.doc or f"{fm.name} word"))
        for f in fm.fields:
            what = " ".join(x for x in (f.type if f.type != "uint" else "",
                                        f"enum {f.enum}" if f.enum else "", f.doc) if x)
            out.append(Const(_id(p, fm.name, f.name, "LSB"), f.lsb, _x(f.lo_x, f.lsb), 0,
                             what))
            out.append(Const(_id(p, fm.name, f.name, "MSB"), f.msb, _x(f.hi_x, f.msb)))
            out.append(Const(_id(p, fm.name, f.name, "W"), f.width,
                             _width_x(f.lo_x, f.hi_x, f.width)))
            if f.count > 1 or expr_names(f.count_x):
                out.append(Const(_id(p, fm.name, f.name, "N"), f.count,
                                 _x(f.count_x, f.count), 0,
                                 f"elements; element i at LSB + i * {f.width}"))
            if f.value is not None:
                out.append(Const(_id(p, fm.name, f.name, "VALUE"), f.value, "", f.width,
                                 "constant"))
    for e in sel.enums:
        w = _enum_width(lay, e)
        first = True
        for k, v in e.values.items():
            note = e.doc if first else ""
            if e.bits:
                out.append(Const(_id(p, e.name, k, "BIT"), v, "", 0, note))
            else:
                out.append(Const(_id(p, e.name, k), v, "", w, note))
            first = False
    seen: set[str] = set()
    for c in out:
        if c.name in seen:
            raise LayoutError([f"generated name {c.name} is defined twice (rename a format, "
                               "field or enumeration)"], lay.path)
        seen.add(c.name)
    return out


def _term(c: Const, lay: Layouts, live: Iterable[str], lang: str) -> str:
    """A position as the language writes it: its value, or its expression with the live
    parameter names read from the study's parameter header and the others as their
    layout values."""
    if not c.expr:
        return str(c.value)
    live = set(live)
    names = expr_names(c.expr)
    if not names & live:
        return str(evaluate(c.expr, lay.values))

    def name(m: re.Match) -> str:
        n = m.group(0)
        if n not in live:
            return str(lay.values[n])
        return {"sv": f"`{n}", "cpp": n, "py": f'_P["{n}"]'}[lang]

    text = _NAME.sub(name, c.expr)
    text = text.replace("//", "/") if lang != "py" else re.sub(r"(?<!/)/(?!/)", "//", text)
    return f"({text})"


def _uses_live(consts: list[Const], live: Iterable[str]) -> bool:
    live = set(live)
    return any(expr_names(c.expr) & live for c in consts if c.expr)


def stamp(lay: Layouts, units: str | Sequence[str], commit: str) -> str:
    return (f"kernel {lay.kernel} at {commit or 'unknown'}; layouts {lay.path} sha256 "
            f"{lay.sha256}; unit {unit_label(units)}")


def read_stamp(text: str) -> dict[str, str] | None:
    """The stamp of a generated file (its first five lines): kernel, commit, path, sha256,
    unit (comma-separated units, ``*`` for the whole kernel); None when it carries none."""
    head = "\n".join(text.splitlines()[:5])
    if GENERATOR not in head:
        return None
    m = _STAMP.search(head)
    if not m:
        return None
    return dict(zip(("kernel", "commit", "path", "sha256", "unit"), m.groups(), strict=True))


def _head(lay: Layouts, units: Sequence[str], commit: str, c: str) -> list[str]:
    return [f"{c} GENERATED by {GENERATOR} from the kernel's layout file; never edit by hand.",
            f"{c} {stamp(lay, units, commit)}",
            f"{c} Regenerate with: {GENERATOR} (in the unit study, from its [[depends]] pin)"]


def _streams_comment(sel: Selection, c: str) -> list[str]:
    out = []
    if sel.produces:
        out.append(f"{c} produces: " + ", ".join(s.name for s in sel.produces))
    if sel.consumes:
        out.append(f"{c} consumes: " + ", ".join(s.name for s in sel.consumes))
    return out


def _zero_ranges(fm: Format) -> list[tuple[int, int]]:
    """``(hi, lo)`` of the bits no field covers (a format evaluated at its values)."""
    used = set()
    for f in fm.fields:
        for k in range(f.count):
            used |= set(range(f.lsb + k * f.width, f.lsb + (k + 1) * f.width))
    out, lo = [], None
    for b in range(fm.width + 1):
        free = b < fm.width and b not in used
        if free and lo is None:
            lo = b
        elif not free and lo is not None:
            out.append((b - 1, lo))
            lo = None
    return out


def _ok_terms(lay: Layouts, fm: Format, lang: str) -> list[str]:
    p = lay.prefix
    terms = []
    for f in fm.fields:
        if f.value is None:
            continue
        base = _id(p, fm.name, f.name)
        if lang == "sv":
            terms.append(f"(w[`{base}_MSB:`{base}_LSB] == `{base}_VALUE)")
        elif f.value.bit_length() > 64:
            for i in range((f.width + 31) // 32):
                hi = min(32 * i + 31, f.width - 1)
                terms.append(f"((w)({base}_LSB + {hi}, {base}_LSB + {32 * i}) == "
                             f"{base}_VALUE_P{i})")
        else:
            terms.append(f"((w)({base}_MSB, {base}_LSB) == {base}_VALUE)")
    if fm.rest == "zero" and fm.fixed:
        for hi, lo in _zero_ranges(fm):
            terms.append(f"(w[{hi}:{lo}] == '0)" if lang == "sv" else f"((w)({hi}, {lo}) == 0)")
    return terms


def _ok_note(fm: Format) -> str:
    parts = ["its constants hold"] if any(f.value is not None for f in fm.fields) else []
    if fm.rest == "zero" and fm.fixed:
        parts.append("the bits no field covers are 0")
    return " and ".join(parts)


def svh(lay: Layouts, units: str | Sequence[str] = (), commit: str = "",
        live: Iterable[str] = ()) -> str:
    us = units_of(units)
    sel = select(lay, us)
    consts = constants(lay, sel)
    guard = _id(lay.prefix, "STREAMS_SVH")
    lines = _head(lay, us, commit, "//") + _streams_comment(sel, "//")
    lines += [f"`ifndef {guard}", f"`define {guard}"]
    if _uses_live(consts, live):
        lines.append('`include "params.svh"  // the study\'s parameters the layouts name')
    for c in consts:
        lit = f"{c.width}'h{c.value:x}" if c.width else _term(c, lay, live, "sv")
        lines.append(f"`define {c.name} {lit}" + (f"  // {c.note}" if c.note else ""))
    for fm in sel.formats:
        terms = _ok_terms(lay, fm, "sv")
        if terms:
            lines.append(f"`define {_id(lay.prefix, fm.name, 'OK')}(w) ({' && '.join(terms)})"
                         f"  // {_ok_note(fm)}")
    lines.append("`endif")
    return "\n".join(lines) + "\n"


def cpp(lay: Layouts, units: str | Sequence[str] = (), commit: str = "",
        live: Iterable[str] = ()) -> str:
    us = units_of(units)
    sel = select(lay, us)
    consts = constants(lay, sel)
    guard = _id(lay.prefix, "STREAMS_H")
    lines = _head(lay, us, commit, "//") + _streams_comment(sel, "//")
    lines += [f"#ifndef {guard}", f"#define {guard}"]
    if _uses_live(consts, live):
        lines.append('#include "params.h"  // the study\'s parameters the layouts name')
    for c in consts:
        note = f"  // {c.note}" if c.note else ""
        if c.width and c.value.bit_length() > 64:  # no C++ integer holds it: 32-bit pieces
            n = (c.width + 31) // 32
            lines.append(f"#define {c.name}_PIECES {n}  // {c.width} bits, low piece first"
                         + (f"; {c.note}" if c.note else ""))
            for i in range(n):
                lines.append(f"#define {c.name}_P{i} 0x{(c.value >> (32 * i)) & 0xFFFFFFFF:x}u")
            continue
        lit = (f"0x{c.value:x}u" + ("ll" if c.value.bit_length() > 32 else "")) if c.width \
            else _term(c, lay, live, "cpp")
        lines.append(f"#define {c.name} {lit}{note}")
    for fm in sel.formats:
        terms = _ok_terms(lay, fm, "cpp")
        if terms:
            lines.append(f"#define {_id(lay.prefix, fm.name, 'OK')}(w) ({' && '.join(terms)})"
                         f"  // {_ok_note(fm)}; w: an HLS_UINT word")
    lines.append("#endif")
    return "\n".join(lines) + "\n"


_PY_TAIL = '''

def _field(fmt: str, name: str) -> tuple[int, int, int, str, int | None]:
    try:
        return FORMATS[fmt]["fields"][name]
    except KeyError:
        raise KeyError(f"{fmt}.{name} is not a field of these layouts") from None


def pack(fmt: str, **values: object) -> int:
    """The word of format ``fmt`` holding ``values`` (field name -> int; a sequence for an
    array; an f32 field takes its binary32 bits as an int, or a float). Constant fields
    take their value when not given; a value that does not fit its field is an error."""
    import struct

    word = 0
    fields = FORMATS[fmt]["fields"]
    for name in values:
        _field(fmt, name)
    for name, (lsb, width, count, typ, const) in fields.items():
        if name not in values:
            if const is not None:
                word |= const << lsb
            continue
        given = values[name]
        items = list(given) if count > 1 else [given]  # type: ignore[call-overload]
        if len(items) != count:
            raise ValueError(f"{fmt}.{name}: {count} element(s), got {len(items)}")
        for i, v in enumerate(items):
            if typ == "f32" and isinstance(v, float):
                v = struct.unpack("<I", struct.pack("<f", v))[0]
            if not isinstance(v, int):
                raise TypeError(f"{fmt}.{name}: an int, got {type(v).__name__}")
            lo = -(1 << (width - 1)) if typ == "int" else 0
            hi = (1 << (width - 1)) - 1 if typ == "int" else (1 << width) - 1
            if not lo <= v <= hi:
                raise ValueError(f"{fmt}.{name}: {v} does not fit {width} bit(s) ({typ})")
            if const is not None and v != const:
                raise ValueError(f"{fmt}.{name}: the constant is {const:#x}, got {v:#x}")
            word |= (v & ((1 << width) - 1)) << (lsb + i * width)
    return word


def problems(fmt: str, word: int) -> list[str]:
    """What is wrong with ``word`` as format ``fmt``: a bit above its width, a constant
    field without its value, a ``rest = "zero"`` bit that is not 0 ([] when none)."""
    spec = FORMATS[fmt]
    out = []
    if word < 0 or word >> spec["width"]:
        out.append(f"{fmt}: the word has bits above its {spec['width']}")
    covered = 0
    for name, (lsb, width, count, _typ, const) in spec["fields"].items():
        covered |= ((1 << (width * count)) - 1) << lsb
        if const is not None and (word >> lsb) & ((1 << width) - 1) != const:
            got = (word >> lsb) & ((1 << width) - 1)
            out.append(f"{fmt}.{name}: {got:#x}, the constant is {const:#x}")
    rest = word & ~covered & ((1 << spec["width"]) - 1)
    if spec["rest"] == "zero" and rest:
        out.append(f"{fmt}: bits no field covers are not 0 ({rest:#x})")
    return out


def unpack(fmt: str, word: int, strict: bool = True) -> dict[str, object]:
    """Every field of ``word`` (an int) read as format ``fmt``: ints (two's complement for
    ``int`` fields; an f32 field's binary32 bits), a list for an array. ``strict`` (the
    default) raises ValueError when :func:`problems` finds any (a wrong magic, a nonzero
    reserved bit); ``strict=False`` reads the fields whatever they hold."""
    if strict:
        bad = problems(fmt, word)
        if bad:
            raise ValueError("; ".join(bad))
    out: dict[str, object] = {}
    for name, (lsb, width, count, typ, _const) in FORMATS[fmt]["fields"].items():
        vals = []
        for i in range(count):
            v = (word >> (lsb + i * width)) & ((1 << width) - 1)
            if typ == "int" and v >> (width - 1):
                v -= 1 << width
            vals.append(v)
        out[name] = vals if count > 1 else vals[0]
    return out
'''


def py(lay: Layouts, units: str | Sequence[str] = (), commit: str = "",
       live: Iterable[str] = ()) -> str:
    us = units_of(units)
    sel = select(lay, us)
    consts = constants(lay, sel)
    lines = _head(lay, us, commit, "#") + _streams_comment(sel, "#")
    lines += ['"""Stream and word layouts of the kernel (generated; see the stamp above)."""',
              "", "from __future__ import annotations", ""]
    if _uses_live(consts, live):
        lines += ["import config as _config  # the study's model/config.py (model/ on the path)",
                  "", "_P = _config.PARAMS", ""]
    lines += [f"STAMP = {stamp(lay, us, commit)!r}", ""]
    for c in consts:
        lit = f"0x{c.value:x}" if c.width else _term(c, lay, live, "py")
        lines.append(f"{c.name} = {lit}" + (f"  # {c.note}" if c.note else ""))
    lines += ["", "# format -> width, rest and fields: name -> (lsb, width, count, type, "
              "constant)", "FORMATS: dict[str, dict] = {"]
    by_name = {c.name: c for c in consts}
    p = lay.prefix
    for fm in sel.formats:
        w = by_name[_id(p, fm.name, "W")]
        lines.append(f"    {fm.name!r}: {{'width': {_term(w, lay, live, 'py')}, "
                     f"'rest': {fm.rest!r}, 'fields': {{")
        for f in fm.fields:
            lsb = _term(by_name[_id(p, fm.name, f.name, "LSB")], lay, live, "py")
            fw = _term(by_name[_id(p, fm.name, f.name, "W")], lay, live, "py")
            n = by_name.get(_id(p, fm.name, f.name, "N"))
            cnt = _term(n, lay, live, "py") if n is not None else "1"
            lines.append(f"        {f.name!r}: ({lsb}, {fw}, {cnt}, {f.type!r}, "
                         f"{f.value!r}),")
        lines.append("    }},")
    lines += ["}", "", "# enumeration -> name -> value (bit position for a flags byte)",
              "ENUMS: dict[str, dict[str, int]] = {"]
    for e in sel.enums:
        lines.append(f"    {e.name!r}: {dict(e.values)!r},")
    lines += ["}", "", "# stream -> its formats, last rule, producer and consumer",
              "STREAMS: dict[str, dict] = {"]
    for s in sel.streams:
        lines.append(f"    {s.name!r}: {{'formats': {s.formats!r}, 'last': {s.last!r}, "
                     f"'producers': {s.producers!r}, 'consumers': {s.consumers!r}}},")
    lines.append("}")
    return "\n".join(lines) + "\n" + _PY_TAIL


RENDER = {"sv": svh, "cpp": cpp, "py": py}


def render(form: str, lay: Layouts, units: str | Sequence[str] = (), commit: str = "",
           live: Iterable[str] = ()) -> str:
    return RENDER[form](lay, units, commit, live)


def check_file(path: Path, lay: Layouts, units: str | Sequence[str],
               live: Iterable[str] = ()) -> str:
    """Why the generated file at ``path`` is not what ``lay`` generates for ``units``
    (``""``: it is). Its own stamped commit is used to regenerate it, so a header made at
    another commit of the same layout bytes is equal; its stamped digest must be
    ``lay``'s. ``live``: the study's parameter names (what the header may read)."""
    form = next((f for f, (_, sfx) in PLACES.items() if path.name.endswith(sfx)), "")
    if not path.is_file():
        return "missing"
    return check_text(path.read_text(errors="replace"), form, lay, units, live)


def check_text(text: str, form: str, lay: Layouts, units: str | Sequence[str],
               live: Iterable[str] = ()) -> str:
    """:func:`check_file` on a header's text (read from a file or from git objects)."""
    got = read_stamp(text)
    if got is None:
        return "carries no stamp of " + GENERATOR
    if got["unit"] != unit_label(units):
        return f"is generated for unit {got['unit']}, not {unit_label(units)}"
    if got["sha256"] != lay.sha256:
        return (f"was generated from layouts {got['sha256'][:12]}, the pin is "
                f"{lay.sha256[:12]}")
    if text != render(form, lay, units, got["commit"], live):
        return "differs from what the layouts generate (edited by hand?)"
    return ""
