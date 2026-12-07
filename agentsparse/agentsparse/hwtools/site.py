"""Site configuration: machine-specific tool locations, kept out of the repo.

A site file is JSON of the form::

    {
      "tools": {"verilator": "/path/to/verilator", "yosys": "/path/to/yosys",
                "vivado": "/opt/.../vivado", "vitis_hls": "...", "xbutil": "..."},
      "part": "xcu280-fsvh2892-2L-e",
      "authorization": "interactive",
      "firesim_root": "/path/to/firesim",
      "path_prepend": ["<conda prefix>/envs/asparse-hw/bin"],
      "env": {"LD_LIBRARY_PATH": "/some/lib"}
    }

looked up from ``$AGENTSPARSE_SITE`` or ``~/.config/agentsparse/site.json``.
Anything not listed under ``tools`` falls back to ``$PATH``. ``path_prepend``
and ``env`` are applied to every subprocess the wrappers spawn
(:func:`subprocess_env`), which is how hosts with several toolchains (e.g. two
Verilators) or required runtime variables are handled without touching the
user's shell. Wrappers must never hardcode a machine path; that is what this
file is for.

``authorization`` (overridden by ``$ASP_AUTH_MODE``) selects the pre-RTL
contract gate policy: ``"interactive"`` (the default: ``[contract]`` blocks Phase 5
hardware until a human writes ``Status: approved``, as the study's AGENTS.md says) or
``"autonomous"`` (a site that lets ``approved-by-agent`` pass, with a pending-gate
banner).
"""

from __future__ import annotations

import json
import os
import shutil
from functools import lru_cache
from pathlib import Path

AUTH_MODES = ("autonomous", "interactive")
_AUTH_ALIASES = {"autonomous": "autonomous", "lab-autonomous": "autonomous",
                 "interactive": "interactive"}


def site_path() -> Path | None:
    """The site file in effect, or None when running on $PATH alone."""
    for candidate in (os.environ.get("AGENTSPARSE_SITE"), "~/.config/agentsparse/site.json"):
        if candidate:
            path = Path(candidate).expanduser()
            if path.is_file():
                return path
    return None


@lru_cache(maxsize=1)
def load_site() -> dict:
    path = site_path()
    return json.loads(path.read_text()) if path else {}


def subprocess_env() -> dict[str, str]:
    """The environment wrappers spawn tools with: ``path_prepend`` ahead of
    PATH and ``env`` merged over the inherited environment."""
    site = load_site()
    env = dict(os.environ)
    env.update({k: str(v) for k, v in site.get("env", {}).items()})
    prepend = [str(p) for p in site.get("path_prepend", [])]
    if prepend:
        env["PATH"] = os.pathsep.join([*prepend, env.get("PATH", "")])
    return env


def tool_path(name: str) -> str | None:
    """Resolve a tool binary: site config first, then site-prepended PATH."""
    configured = load_site().get("tools", {}).get(name)
    if configured:
        return configured if Path(configured).exists() else None
    return shutil.which(name, path=subprocess_env().get("PATH"))


def authorization_mode() -> str:
    """Active pre-RTL contract authorization mode: ``"interactive"`` (default) or
    ``"autonomous"``. ``$ASP_AUTH_MODE`` overrides ``site.json`` ``"authorization"``."""
    raw = os.environ.get("ASP_AUTH_MODE")
    if raw is None or not raw.strip():
        site_val = load_site().get("authorization")
        raw = str(site_val) if site_val is not None else ""
    mode = raw.strip().lower()
    if not mode:
        return "interactive"  # the researcher approves the contract (AGENTS.md rule 0)
    if mode in _AUTH_ALIASES:
        return _AUTH_ALIASES[mode]
    raise ValueError(
        f"unknown authorization mode {raw!r}; expected one of {AUTH_MODES} "
        "(from $ASP_AUTH_MODE or site.json 'authorization')"
    )
