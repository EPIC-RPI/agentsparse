"""Harnesses: stand-ins for landing spots (docs/contracts/harness.md).

Parameter hook. A study that sits in a harness (``[harness] name`` in study.toml) may use
the harness's parameters in its RTL: they are valid in a module's ``Parameters:`` tag, and
their header macros count as used parameters. :func:`parameter_macros` answers, for a
harness name, ``{macro: name}`` for every macro the harness's generated parameter header
defines (``MP_BEAT_W -> BEAT_W``); ``None`` means the harness is unknown or exposes none.
A new harness adds one entry to ``_PARAMETER_HOOKS``: a function returning that mapping,
computed from the harness's own ``model/config.py`` so it can never drift from the header.

This module stays import-light (no NumPy): ``asp lint`` asks it on every run.
"""

from __future__ import annotations

import re
from collections.abc import Callable

_DEFINE = re.compile(r"^\s*`define[ \t]+([A-Za-z_][A-Za-z0-9_]*)[ \t]+\S", re.MULTILINE)


def _from_header(text: str, prefix: str) -> dict[str, str]:
    return {m: m[len(prefix):] for m in _DEFINE.findall(text) if m.startswith(prefix)}


def _memory_path() -> dict[str, str]:
    from .memory_path.model import config

    return _from_header(config.header_text(config.params()), "MP_")


def _replay() -> dict[str, str]:
    from .replay.model import config

    return _from_header(config.params_svh(config.params(), 0), "RP_")


def _stream() -> dict[str, str]:
    from .stream.model import config

    return _from_header(config.header_text(config.params()), "ST_")


def _operator() -> dict[str, str]:
    from .memory_path.model import config as mp_config
    from .operator.model import config

    p = config.params()
    return {**_from_header(mp_config.header_text(p), "MP_"),
            **_from_header(config.header_text(p), "OP_")}


def _mem_ctrl() -> dict[str, str]:
    from .mem_ctrl.model import config

    return _from_header(config.header_text(config.params()), "MC_")


_PARAMETER_HOOKS: dict[str, Callable[[], dict[str, str]]] = {
    "memory-path": _memory_path,
    "replay": _replay,
    "stream": _stream,
    "operator": _operator,
    "mem-ctrl": _mem_ctrl,
}


# The reference unit each harness compares against: what `asp new --harness NAME` writes
# into [harness] baseline (the same value `asp harness init` sets).
DEFAULT_BASELINES: dict[str, str] = {
    "memory-path": "mp_passthrough",
    "replay": "mul_exact",
    "stream": "st_passthrough",
    "operator": "op_passthrough",
    "mem-ctrl": "mc_rd_pass",
}


def default_baseline(name: str | None) -> str | None:
    """The default ``[harness] baseline`` of harness ``name`` (``None``: none known)."""
    return DEFAULT_BASELINES.get(str(name or ""))


def harness_names() -> list[str]:
    """Harnesses that expose their parameters through :func:`parameter_macros`."""
    return sorted(_PARAMETER_HOOKS)


def parameter_macros(name: str | None) -> dict[str, str] | None:
    """``{macro: parameter name}`` of harness ``name`` (study.toml ``[harness] name``)."""
    hook = _PARAMETER_HOOKS.get(str(name or ""))
    return hook() if hook else None


def parameter_names(name: str | None) -> set[str] | None:
    """The parameter names of harness ``name`` valid in a ``Parameters:`` tag."""
    macros = parameter_macros(name)
    return None if macros is None else set(macros.values())
