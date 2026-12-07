"""S13: signedness and carries, decided on Verilator's elaborated, width-resolved tree
(``verilator --json-only``), never on our own parser.

Three bug classes of a lint audit (tests/fixtures/lint/snippets) that no static check
caught, each the commonest arithmetic slip in quantised and sparse datapaths:

- a signed operand in an unsigned operation (``*``, ``/``, ``%``, ``<`` ...): SystemVerilog
  makes an operation unsigned when any operand is, so a signed weight times an unsigned
  activation multiplies the weight's two's complement as a large positive number
  (snippets 08, 09);
- ``>>`` on a signed value: a logical shift that fills with zeros (``>>>`` is arithmetic;
  snippet 29);
- a lost carry: a ``+``/``-`` computed at its operands' width into a variable of that width,
  which is then zero-extended elsewhere, as if the carry had been kept (snippet 07).

A finding is reported in the file whose source the node comes from. The tree is the final
one of the run :mod:`.vtree` makes for the style rules (one Verilator run per file).
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

UNSIGNED_OPS = {"MUL": "*", "DIV": "/", "MODDIV": "%", "LT": "<", "LTE": "<=", "GT": ">",
                "GTE": ">="}
EXTENDS = ("EXTEND", "EXTENDS")


def _nodes(n: Any, parent: dict[str, Any] | None = None
           ) -> Iterator[tuple[dict[str, Any], dict[str, Any] | None]]:
    """Every node with its parent node."""
    if isinstance(n, dict):
        yield n, parent
        for v in n.values():
            if isinstance(v, (list, dict)):
                yield from _nodes(v, n)
    elif isinstance(n, list):
        for x in n:
            yield from _nodes(x, parent)


def _first(n: dict[str, Any], key: str) -> dict[str, Any] | None:
    v = n.get(key)
    return v[0] if isinstance(v, list) and v and isinstance(v[0], dict) else None


def _strip(n: dict[str, Any] | None) -> dict[str, Any] | None:
    while n is not None and n.get("type") in EXTENDS:
        n = _first(n, "lhsp")
    return n


def _dtypes(t: dict[str, Any]) -> dict[str, tuple[bool, int | None]]:
    """dtype address -> (signed, width). An ``int`` is signed here like any signed type:
    only a loop index is exempt, by variable (:func:`_index_vars`), not by its type."""
    out: dict[str, tuple[bool, int | None]] = {}
    for n, _ in _nodes(t):
        if n.get("type", "").endswith("DTYPE") and "addr" in n:
            width = None
            rng = n.get("range")
            if isinstance(rng, str) and ":" in rng:
                hi, lo = rng.split(":", 1)
                if hi.strip().lstrip("-").isdigit() and lo.strip().lstrip("-").isdigit():
                    width = abs(int(hi) - int(lo)) + 1
            out[n["addr"]] = (bool(n.get("signed")), width)
    return out


def _index_vars(t: dict[str, Any]) -> set[str]:
    """The loop indices of the tree: a ``for`` loop's variable (Verilator marks it
    ``isUsedLoopIdx``). Comparing one with an unsigned bound is how loops are written
    (``for (int i = 0; i < N; i++)``); every other ``int`` / ``integer`` variable or
    ``int'(...)`` cast is a signed value like any other. A genvar needs no entry: the
    elaborated tree holds each generate iteration with the genvar folded to a constant."""
    return {str(v.get("name")) for v, _ in _nodes(t) if v.get("type") == "VAR"
            and v.get("isUsedLoopIdx")}


def _where(loc: str, files: dict[str, Any]) -> tuple[str | None, int]:
    """'e,16:16,16:17' -> (real path of file e, 16)."""
    try:
        letter, rest = loc.split(",", 1)
        line = int(rest.split(":", 1)[0])
    except (ValueError, AttributeError):
        return None, 0
    f = files.get(letter) or {}
    return f.get("realpath") or f.get("filename"), line


def _name(n: dict[str, Any] | None) -> str:
    if n is None:
        return "an operand"
    if n.get("type") in ("VARREF", "VAR") and n.get("name"):
        return f"`{n['name']}`"
    return "a signed expression"


def check(t: dict[str, Any], meta: dict[str, Any], file: Path) -> list[tuple[int, str]]:
    """(line, message) for every S13 finding located in ``file``."""
    files = meta.get("files", {})
    want = str(Path(file).resolve())
    dt = _dtypes(t)
    index_vars = _index_vars(t)

    def signed(n: dict[str, Any] | None) -> bool:
        """A signed value: not a constant, and not built from loop indices alone
        (``N'(e) >= head`` with ``int e`` is how a loop compares its counter)."""
        if n is None or n.get("type") == "CONST" or not dt.get(n.get("dtypep", ""),
                                                                (False, None))[0]:
            return False
        refs = [v.get("name") for v, _ in _nodes(n) if v.get("type") == "VARREF"]
        return not refs or not all(r in index_vars for r in refs)

    def width(n: dict[str, Any] | None) -> int | None:
        return dt.get(n.get("dtypep", ""), (False, None))[1] if n else None

    found: list[tuple[int, str]] = []
    extended: set[str] = set()  # variables zero-extended straight into a wider variable
    sums: list[tuple[str, int, str]] = []  # (variable, line, op) assigned a same-width sum
    for n, parent in _nodes(t):
        typ = n.get("type", "")
        path, line = _where(n.get("loc", ""), files)
        if typ in UNSIGNED_OPS:
            for key in ("lhsp", "rhsp"):
                op = _strip(_first(n, key))
                if signed(op) and path == want:
                    found.append((line, f"signed {_name(op)} is taken as unsigned in "
                                        f"`{UNSIGNED_OPS[typ]}`: an operation is unsigned when "
                                        "any operand is; make both operands signed "
                                        "($signed()) or both unsigned on purpose"))
                    break
        elif typ == "SHIFTR":
            op = _strip(_first(n, "lhsp"))
            if signed(op) and path == want:
                found.append((line, f"`>>` on signed {_name(op)} is a logical shift (zero "
                                    "fill); use `>>>` for an arithmetic shift"))
        elif typ == "EXTEND":
            op = _first(n, "lhsp")
            if (op is not None and op.get("type") == "VARREF" and parent is not None
                    and parent.get("type") in ("ASSIGNW", "ASSIGN", "ASSIGNDLY")
                    and _first(parent, "rhsp") is n):
                extended.add(op.get("name", ""))
        elif typ in ("ASSIGNW", "ASSIGN"):
            rhs, lhs = _first(n, "rhsp"), _first(n, "lhsp")
            if (rhs is not None and lhs is not None and rhs.get("type") in ("ADD", "SUB")
                    and lhs.get("type") == "VARREF" and path == want):
                ops = [_strip(_first(rhs, k)) for k in ("lhsp", "rhsp")]
                natural = [width(o) for o in ops if o is not None and o.get("type") != "CONST"]
                w = width(rhs)
                if natural and w is not None and w == max(x or 0 for x in natural) \
                        and width(lhs) == w:
                    sums.append((lhs.get("name", ""), line,
                                 "+" if rhs["type"] == "ADD" else "-"))
    for var, line, op in sums:
        if var in extended:
            found.append((line, f"the carry of this `{op}` is dropped: `{var}` is as wide as "
                                "its operands and is zero-extended elsewhere; compute the "
                                "sum at the wider width"))
    return sorted(set(found))
