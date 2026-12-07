"""Refusing output paths inside a tool repository (``docs/system-check.md``, "Where files
go"): run outputs (check documents, run directories, dumps) never go into the framework,
the injector or the study template. A checkout is told by its top-level package marker,
not by its directory's name, so a clone, a worktree or a copy under any name is refused
alike.
"""

from __future__ import annotations

from pathlib import Path

from ..errors import BridgeError

#: (what, files that must all exist at the checkout's top)
MARKERS = (
    ("the agentsparse framework", ("pyproject.toml", "agentsparse/__init__.py")),
    ("the torch-model-injector", ("pyproject.toml", "torch_model_injector/__init__.py")),
    ("the study template", ("template.toml",)),
)


def tool_checkout(path: str | Path) -> tuple[str, Path] | None:
    """``(what, top)`` when ``path`` (existing or not) is inside a tool repository."""
    p = Path(path).expanduser().absolute().resolve()
    for d in (p, *p.parents):
        for what, files in MARKERS:
            if all((d / f).is_file() for f in files):
                return what, d
    return None


def refuse_tool_checkout(path: str | Path, what_for: str = "output") -> Path:
    """``path`` resolved, or :class:`BridgeError` when it is inside a tool repository."""
    hit = tool_checkout(path)
    if hit is not None:
        raise BridgeError(f"{what_for} {path} is inside {hit[0]} ({hit[1]}): run outputs "
                          "never go into a tool repository; write them under the study's "
                          "build directory")
    return Path(path).expanduser().absolute()


__all__ = ["MARKERS", "refuse_tool_checkout", "tool_checkout"]
