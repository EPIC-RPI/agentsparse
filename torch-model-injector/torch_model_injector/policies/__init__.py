"""Policy registry: the name → class map used by eval runners and agents.

Built-in policies are listed here; ``Policy.name`` is the registry key and
must match. Out-of-tree packages register theirs with an entry point in the
group ``torch_model_injector.policies`` (``name = "pkg.module:PolicyClass"``)
— no edit to this repo needed. Entry points are loaded lazily on first
lookup; a broken one is reported, not fatal.

Without installing anything, ``load_policy_path(path)`` imports a policy file or
every ``*.py`` in a directory and registers the ``Policy`` subclasses defined
there; the CLI's ``--policy-path`` and the ``TMI_POLICY_PATH`` environment
variable (``os.pathsep``-separated) call it before any policy lookup. The study
policies (``block_topk_attention``, ``scaled_page_attention``, ``sparq``) are such a
plugin tree, ``<checkout>/studies/tmi_studies``.
"""

from __future__ import annotations

import importlib
import importlib.metadata as _md
import inspect
import os
import sys
import warnings
from pathlib import Path

from ..attention import IdentityAttention
from ..policy import Identity, Policy
from ..unit import UnitModel
from .magnitude_prune import MagnitudePrune
from .topk_activation import TopKActivation

ENTRY_POINT_GROUP = "torch_model_injector.policies"
POLICY_PATH_ENV = "TMI_POLICY_PATH"
#: the repository's study plugin tree (named in messages; never imported by the core)
STUDIES = Path(__file__).resolve().parents[2] / "studies" / "tmi_studies"

BUILTIN_POLICIES: dict[str, type[Policy]] = {
    cls.name: cls
    for cls in (Identity, MagnitudePrune, TopKActivation, IdentityAttention, UnitModel)
}
POLICIES: dict[str, type[Policy]] = dict(BUILTIN_POLICIES)
_external_loaded = False
_env_loaded = False
_loaded_paths: dict[Path, list[str]] = {}
#: the code of each loaded policy path as it was imported (``provenance.code_state``)
_path_states: dict[Path, dict[str, object]] = {}
_loaded_modules: list[object] = []  # every module a policy path imported, in order


def register_policy(cls: type[Policy], *, replace: bool = False) -> type[Policy]:
    """Register a policy class in-process (also usable as a decorator)."""
    if not (isinstance(cls, type) and issubclass(cls, Policy)):
        raise TypeError(f"{cls!r} is not a Policy subclass")
    if cls.name in POLICIES and POLICIES[cls.name] is not cls and not replace:
        raise ValueError(f"policy name {cls.name!r} already registered by {POLICIES[cls.name]!r}")
    POLICIES[cls.name] = cls
    return cls


def load_entry_points() -> dict[str, type[Policy]]:
    """Import every policy advertised under ``ENTRY_POINT_GROUP``; idempotent."""
    global _external_loaded
    loaded: dict[str, type[Policy]] = {}
    if _external_loaded:
        return loaded
    _external_loaded = True
    for ep in _md.entry_points(group=ENTRY_POINT_GROUP):
        try:
            cls = ep.load()
            if cls.name != ep.name:
                warnings.warn(
                    f"entry point {ep.name!r} loads policy named {cls.name!r}; "
                    "using the class name",
                    stacklevel=2,
                )
            register_policy(cls)
            loaded[cls.name] = cls
        except Exception as e:  # noqa: BLE001 - a broken plugin must not break the registry
            warnings.warn(f"could not load policy entry point {ep.name!r}: {e}", stacklevel=2)
    return loaded


def _import_file(path: Path) -> object:
    """Import ``path`` as top-level module ``path.stem`` with its directory on ``sys.path``
    (so sibling imports work). Refuses a stem already imported from elsewhere: that is a
    name clash (``json.py``, ``utils.py``) that would silently load the wrong module."""
    stem, parent = path.stem, str(path.parent)
    existing = sys.modules.get(stem)
    if existing is not None:
        where = getattr(existing, "__file__", None)
        if where is None or Path(where).resolve() != path:
            raise ImportError(
                f"policy file {path} would import as module {stem!r}, which is already "
                f"loaded from {where or 'a built-in'}; rename the file"
            )
        return existing
    if parent not in sys.path:
        sys.path.insert(0, parent)
    return importlib.import_module(stem)


def _policies_in(module: object) -> list[type[Policy]]:
    name = getattr(module, "__name__", "")
    return [
        obj
        for _, obj in inspect.getmembers(module, inspect.isclass)
        if issubclass(obj, Policy) and obj.__module__ == name and "name" in obj.__dict__
    ]


def load_policy_path(path: str | os.PathLike[str]) -> list[str]:
    """Import a policy file, or every ``*.py`` of a directory (files starting with ``_`` or
    ``test_`` skipped), and register the ``Policy`` subclasses they define (classes that
    set their own ``name``). Idempotent per path. Returns the registered names.

    A directory that is a package (has ``__init__.py``) is imported as that package and
    its modules as submodules, so relative imports inside it work.
    """
    p = Path(path).expanduser().resolve()
    if p in _loaded_paths:
        return list(_loaded_paths[p])
    if not p.exists():
        raise FileNotFoundError(f"policy path {path} does not exist")
    from ..provenance import code_state

    _path_states[p] = code_state(p)  # the code this process imports from it
    modules: list[object] = []
    if p.is_file():
        if p.suffix != ".py":
            raise ImportError(f"policy path {path} is not a .py file or a directory")
        modules.append(_import_file(p))
    elif (p / "__init__.py").exists():
        if str(p.parent) not in sys.path:
            sys.path.insert(0, str(p.parent))
        pkg = importlib.import_module(p.name)
        modules.append(pkg)
        for f in sorted(p.glob("*.py")):
            if not f.name.startswith(("_", "test_")):
                modules.append(importlib.import_module(f"{p.name}.{f.stem}"))
    else:
        for f in sorted(p.glob("*.py")):
            if not f.name.startswith(("_", "test_")):
                modules.append(_import_file(f.resolve()))
    names: list[str] = []
    _loaded_modules.extend(m for m in modules if m not in _loaded_modules)
    for module in modules:
        for cls in _policies_in(module):
            register_policy(cls)
            names.append(cls.name)
    if not names:
        warnings.warn(f"policy path {path} defines no Policy subclass with a name", stacklevel=2)
    _loaded_paths[p] = names
    return names


def loaded_policy_paths() -> list[dict[str, object]]:
    """Every policy path this process loaded, in load order, with the code it imported
    (``provenance.code_state`` when loaded: path, sha256, files, commit, dirty)."""
    return [dict(_path_states[p]) for p in _loaded_paths if p in _path_states]


def loaded_modules() -> list[object]:
    """The modules policy paths have imported in this process (a plugin tree's modules may
    add ``tmi`` subcommands with ``register_cli``)."""
    return list(_loaded_modules)


def load_env_policy_paths() -> list[str]:
    """Load every entry of ``TMI_POLICY_PATH`` once per process."""
    global _env_loaded
    if _env_loaded:
        return []
    _env_loaded = True
    names: list[str] = []
    for entry in os.environ.get(POLICY_PATH_ENV, "").split(os.pathsep):
        if entry.strip():
            names += load_policy_path(entry.strip())
    return names


def all_policies() -> dict[str, type[Policy]]:
    load_env_policy_paths()
    load_entry_points()
    return dict(POLICIES)


def get_policy(name: str) -> type[Policy]:
    if name not in POLICIES:
        load_env_policy_paths()
    if name not in POLICIES:
        load_entry_points()
    try:
        return POLICIES[name]
    except KeyError:
        raise KeyError(
            f"unknown policy {name!r}; registered: {sorted(POLICIES)} (out-of-tree policies: "
            f"--policy-path DIR_OR_FILE or {POLICY_PATH_ENV}; the study policies "
            "block_topk_attention, scaled_page_attention and sparq: --policy-path "
            f"{STUDIES})"
        ) from None
