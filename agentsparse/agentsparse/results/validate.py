"""Record validation without third-party packages.

``schema.json`` is the single source of truth for the record shape. This module
interprets the small subset of JSON Schema that file uses (``type``, ``const``, ``enum``,
``required``, ``properties``, ``additionalProperties``, ``propertyNames``, ``items``,
``pattern``, ``minLength``) and adds the rules a schema cannot state (an estimate tier
must be marked ``estimated``).
"""

from __future__ import annotations

import json
import math
import re
from functools import cache
from pathlib import Path
from typing import Any

SCHEMA_PATH = Path(__file__).with_name("schema.json")

# Tiers that model a quantity rather than measure it; their records are always estimates
# (results contract, ``estimated``: yosys' est_fpga and csynth's est_hls are estimates).
ESTIMATE_TIERS = ("model", "est_fpga", "est_hls", "projection")


class RecordError(ValueError):
    """A record does not conform to the results contract. ``problems`` lists each one."""

    def __init__(self, problems: list[str], where: str = "") -> None:
        self.problems = problems
        self.where = where
        prefix = f"{where}: " if where else ""
        super().__init__(prefix + "; ".join(problems))


@cache
def schema() -> dict[str, Any]:
    return json.loads(SCHEMA_PATH.read_text())


def enum(field: str) -> tuple[str, ...]:
    """Allowed values of a top-level enum field (``visibility``, ``role``, ``link``, ``tier``)."""
    return tuple(schema()["properties"][field]["enum"])


REQUIRED: tuple[str, ...] = tuple(schema()["required"])


def _type_ok(value: Any, name: str) -> bool:
    if name == "object":
        return isinstance(value, dict)
    if name == "array":
        return isinstance(value, list)
    if name == "string":
        return isinstance(value, str)
    if name == "boolean":
        return isinstance(value, bool)
    if name == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if name == "number":  # NaN and the infinities are not JSON (RFC 8259)
        return (isinstance(value, int | float) and not isinstance(value, bool)
                and math.isfinite(value))
    if name == "null":
        return value is None
    raise ValueError(f"schema uses unsupported type {name!r}")


def _check(value: Any, sch: dict[str, Any], path: str, out: list[str]) -> None:
    if "const" in sch and value != sch["const"]:
        out.append(f"{path} must be {sch['const']!r}, got {value!r}")
        return
    if "enum" in sch and value not in sch["enum"]:
        out.append(f"{path} must be one of {sch['enum']}, got {value!r}")
        return
    if "type" in sch:
        types = sch["type"] if isinstance(sch["type"], list) else [sch["type"]]
        if not any(_type_ok(value, t) for t in types):
            out.append(f"{path} must be {' or '.join(types)}, got {type(value).__name__}")
            return
    if isinstance(value, str):
        if len(value) < sch.get("minLength", 0):
            out.append(f"{path} must not be empty")
        if "pattern" in sch and not re.search(sch["pattern"], value):
            out.append(f"{path} {value!r} does not match {sch['pattern']}")
    if isinstance(value, list) and "items" in sch:
        for i, item in enumerate(value):
            _check(item, sch["items"], f"{path}[{i}]", out)
    if isinstance(value, dict):
        for key in sch.get("required", []):
            if key not in value:
                out.append(f"{path}.{key} is required" if path else f"{key} is required")
        props = sch.get("properties", {})
        extra = sch.get("additionalProperties", True)
        names = sch.get("propertyNames")
        for key, item in value.items():
            sub = f"{path}.{key}" if path else key
            if names is not None:
                _check(key, names, f"{sub} (name)", out)
            if key in props:
                _check(item, props[key], sub, out)
            elif extra is False:
                out.append(f"{sub} is not a known field")
            elif isinstance(extra, dict):
                _check(item, extra, sub, out)


def _non_finite(value: Any, path: str, out: list[str]) -> None:
    """Every NaN or infinity in ``value`` (any depth, ``params`` and ``note`` included):
    ``json.dumps`` writes them as bare ``NaN`` / ``Infinity``, which is not JSON."""
    if isinstance(value, float) and not math.isfinite(value):
        out.append(f"{path or 'record'} is {value!r}: NaN and infinities are not JSON; "
                   "record no value (leave the metric out) or say why in the note")
    elif isinstance(value, dict):
        for k, v in value.items():
            _non_finite(v, f"{path}.{k}" if path else str(k), out)
    elif isinstance(value, list):
        for i, v in enumerate(value):
            _non_finite(v, f"{path}[{i}]", out)


def problems(rec: Any) -> list[str]:
    """Every way ``rec`` fails the contract; empty when it conforms."""
    out: list[str] = []
    nan: list[str] = []
    _non_finite(rec, "", nan)
    _check(rec, schema(), "", out)
    # the schema's type message for the same value says less: keep the NaN one
    paths = tuple(f"{n.split(' is ', 1)[0]} " for n in nan)
    out = nan + [p for p in out if not p.startswith(paths)] if nan else out
    if not isinstance(rec, dict):
        return out
    estimate_tier = rec.get("tier") in ESTIMATE_TIERS or rec.get("link") == "projection"
    if estimate_tier and rec.get("estimated") is False:
        out.append(
            f"estimated must be true for tier {rec.get('tier')!r} / link {rec.get('link')!r}"
        )
    return out


def validate(rec: Any, where: str = "") -> dict[str, Any]:
    """Return ``rec`` unchanged if it conforms, else raise ``RecordError``."""
    found = problems(rec)
    if found:
        raise RecordError(found, where)
    return rec
