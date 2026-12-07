"""Where the injector (``torch-model-injector``, beside this package, installed from there) is,
for the code both sides share without torch: the shared-specification parser and its
quantization arithmetic (``torch_model_injector.sharedspec``) and the NumPy-only golden
models of studies, which live in the injector's study plugin tree (package
``tmi_studies`` under ``<checkout>/studies``: ``tmi_studies.units.spa_frame``, ...).

The injector's package ``__init__`` imports nothing heavy, so its torch-free modules import
in an environment without torch. When ``torch_model_injector`` is not importable as it is
(an environment where it is not installed), :func:`ensure` puts a checkout on
``sys.path``: ``$ASP_INJECTOR`` (a ``torch-model-injector`` checkout), else the checkout
beside this framework's (``<parent>/torch-model-injector``, which also finds a worktree's
sibling); ``ensure(studies=True)`` also puts the checkout's ``studies`` directory on the
path. One place, so studies import the injector's golden code with a plain import after
``ensure()`` instead of loading files by path::

    from agentsparse.bridge import injector
    injector.ensure(studies=True)
    from tmi_studies.units import spa_frame
"""

from __future__ import annotations

import importlib
import importlib.util
import os
import sys
from pathlib import Path
from types import ModuleType

from .errors import BridgeError

ENV = "ASP_INJECTOR"
PACKAGE = "torch_model_injector"
STUDIES = "studies"  # the injector's study plugin tree (package tmi_studies) in a checkout


def candidates() -> list[Path]:
    """Checkouts tried, in order: ``$ASP_INJECTOR``, then the sibling of this package's
    checkout."""
    out = []
    env = os.environ.get(ENV)
    if env:
        out.append(Path(env).expanduser())
    here = Path(__file__).resolve().parents[2]  # the agentsparse checkout (or worktree)
    out.append(here.parent / "torch-model-injector")
    return out


def ensure(studies: bool = False) -> Path:
    """Make ``torch_model_injector`` importable (and, with ``studies``, the checkout's study
    plugin tree ``tmi_studies``) and return the checkout. Raises :class:`BridgeError`
    naming what was tried."""
    root = _ensure()
    if studies:
        d = root / STUDIES
        if not (d / "tmi_studies" / "__init__.py").is_file():
            raise BridgeError(f"no study plugin tree at {d} (tmi_studies)")
        if str(d) not in sys.path:
            sys.path.append(str(d))
            importlib.invalidate_caches()
    return root


def _ensure() -> Path:
    spec = importlib.util.find_spec(PACKAGE) if PACKAGE not in sys.modules else None
    mod = sys.modules.get(PACKAGE)
    if mod is not None and getattr(mod, "__file__", None):
        return Path(mod.__file__).resolve().parents[1]
    if spec is not None and spec.origin:
        return Path(spec.origin).resolve().parents[1]
    tried = []
    for root in candidates():
        tried.append(str(root))
        if (root / PACKAGE / "__init__.py").is_file():
            sys.path.append(str(root))  # after everything installed: never shadows
            importlib.invalidate_caches()
            return root.resolve()
    raise BridgeError(
        f"the injector ({PACKAGE}) is not importable and no checkout was found (tried "
        f"{', '.join(tried)}): install it (pip install -e <checkout> --no-deps; torch is "
        f"not needed for its torch-free modules) or set {ENV} to a checkout")


def module(name: str) -> ModuleType:
    """``import_module(name)`` of a module of the injector (or of its study plugin tree,
    ``tmi_studies.*``) after :func:`ensure`; refuses one that imports torch in an
    environment without it (with the reason)."""
    ensure(studies=name.split(".")[0] == "tmi_studies")
    try:
        return importlib.import_module(name)
    except ImportError as exc:
        raise BridgeError(f"{name}: {exc} (is this module torch-free?)") from exc


__all__ = ["ENV", "candidates", "ensure", "module"]
