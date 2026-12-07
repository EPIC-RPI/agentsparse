"""The shared specification (``spec.json`` at the study root, contract ``bridge.md``).

Parsed by the injector's own parser, ``torch_model_injector.sharedspec`` (torch-free;
found through :mod:`agentsparse.bridge.injector`): one reader, so a file both tools accept
means the same thing to both. ``quant`` takes ``input`` and ``weight``, each with ``dtype``
(``int2``..``int16``, default ``int8``), ``scheme`` (``symmetric``) and ``scale``
(``per_row_absmax`` or ``per_tensor_absmax``, default ``per_tensor_absmax``), and an
optional ``law`` (the linear law: ``vllm``, the default since 2026-11-24, or ``div``, the
law before; ``Spec.law``, and ``Quant.codes`` is the input's code rule under it); unknown
keys are an error, because an ignored quantization field would change the numbers silently.
:class:`Spec` and :class:`Quant` are the parser's ``SharedSpec`` and ``QuantSpec``
(``spec.path`` is the resolved path as a string); its ``SpecError`` is raised here as
:class:`BridgeError`.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

from . import injector
from .docpaths import named_path
from .errors import BridgeError

if TYPE_CHECKING:
    from torch_model_injector.sharedspec import QuantSpec as Quant  # noqa: F401
    from torch_model_injector.sharedspec import SharedSpec as Spec

FORMAT = 1
SPEC_FILE = "spec.json"
ROLES = ("input", "weight")  # the operand entries of ``quant``


def quant_operands(quant: Any) -> dict[str, dict[str, Any]]:
    """The operand entries (``input``, ``weight``) of a raw ``quant`` block, without the
    keys beside them (``law``, a string): what to read per operand. Empty for no block."""
    if not isinstance(quant, dict):
        return {}
    return {r: quant[r] for r in ROLES if isinstance(quant.get(r), dict)}


def _parser() -> Any:
    return injector.module("torch_model_injector.sharedspec")


def __getattr__(name: str) -> Any:  # Spec, Quant: the parser's classes, on first use
    if name in ("Spec", "Quant"):
        sp = _parser()
        value = sp.SharedSpec if name == "Spec" else sp.QuantSpec
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def parse(raw: Any, path: Path | None = None, text: str | None = None) -> Spec:
    """A :class:`Spec` from an already-loaded object."""
    sp = _parser()
    try:
        return sp.parse_shared_spec(raw, path, text)
    except sp.SpecError as exc:
        raise BridgeError(str(exc)) from None


def load_spec(path: str | Path) -> Spec:
    """Parse the specification file at ``path``."""
    sp = _parser()
    try:
        return sp.load_shared_spec(Path(path))
    except sp.SpecError as exc:
        raise BridgeError(str(exc)) from None


def spec(study: Any = None) -> Spec | None:
    """The study's ``spec.json`` (``study``: a study directory, a ``Study``, or a spec
    file; default: the study at or above the working directory). ``None`` when the study
    has no spec.json."""
    from agentsparse import study as study_mod

    if study is None:
        root = study_mod.find_root()
    elif isinstance(study, study_mod.Study):
        root = study.root
    else:
        p = Path(study)
        if p.is_file():
            return load_spec(p)
        if (p / SPEC_FILE).is_file():
            return load_spec(p / SPEC_FILE)
        root = study_mod.find_root(p)
    f = root / SPEC_FILE
    return load_spec(f) if f.is_file() else None


def _capture_law(block: dict[str, Any]) -> str:
    """The linear law a capture's integers were made with: its manifest's ``spec.law``, or
    ``div`` for a capture written before the injector recorded it (the only law then; its
    spec file re-parses to today's default, which is not what ran)."""
    return str(block.get("law") or _parser().LEGACY_LAW)


def _law_hint(block: dict[str, Any]) -> str:
    if block.get("law"):
        return ""
    return (" (a capture written before laws were named: re-capture it, or set "
            "\"law\": \"div\" in the study spec's quant to keep using it)")


def law_written_since(path: str | Path, sha256: str, now: Spec, law: str) -> bool:
    """Whether the spec file at ``path`` changed since a capture took it (whose text had
    ``sha256``) only by stating the law that capture was made with: ``now`` names ``law``
    in ``quant.law``, and a version of the file in its git history has that sha256 and
    the same content without ``quant.law`` (a study that writes ``"law": "div"`` into a
    spec its old captures were taken with)."""
    quant = now.raw.get("quant") if isinstance(now.raw, dict) else None
    if not isinstance(quant, dict) or quant.get("law") != law:
        return False
    from agentsparse.hwtools import launch

    p = Path(path)
    log = launch.git(["-C", str(p.parent), "log", "--format=%H", "--", p.name], timeout=20)
    if not log.ok:
        return False
    for rev in str(log.stdout).split()[:200]:
        shown = launch.git(["-C", str(p.parent), "show", f"{rev}:./{p.name}"], timeout=20)
        if not shown.ok or hashlib.sha256(str(shown.stdout).encode()).hexdigest() != sha256:
            continue
        try:
            then = json.loads(shown.stdout)
        except ValueError:
            return False
        stripped = {**now.raw, "quant": {k: v for k, v in quant.items() if k != "law"}}
        return then == stripped
    return False


def _ci(params: dict[str, Any], name: str) -> str | None:
    if name in params:
        return name
    return next((k for k in params if k.lower() == name.lower()), None)


def check_spec(capture: Any, study_spec: Spec, *, policy: bool = True,
               params: dict[str, Any] | None = None) -> list[str]:
    """Disagreements between the specification a capture was taken with and the study's,
    on shared ``params`` and on ``quant`` / ``arithmetic``; plus (``policy``) policy
    configuration fields that the study's ``params`` name (case-insensitively, as the
    injector fills them: ``K`` fills ``k``) and set differently. Empty when they agree.

    ``params``: compare the capture spec's shared parameters with these (the effective
    parameters of the point being run, which a ``--set`` may legitimately override)
    instead of with ``spec.json``. ``asp bridge check`` leaves it out and is the strict,
    whole-study comparison; the agreement step passes the point's parameters and
    ``policy=False`` (it compares the policy configuration with the point itself)."""
    out: list[str] = []
    block = capture.manifest.get("spec")
    against = study_spec.params if params is None else params
    what = "study" if params is None else "this point"
    if block:
        theirs: Spec | None = None
        # relative to the manifest since 2026-12-02, absolute before (bridge.docpaths)
        cpath = named_path(getattr(capture, "manifest_path", None) or "", block.get("path"))
        if cpath and Path(cpath).is_file():
            try:
                theirs = load_spec(cpath)
            except BridgeError as exc:
                out.append(f"capture spec {cpath} unreadable: {exc}")
        if theirs is not None:
            if block.get("sha256") and theirs.sha256 != block["sha256"] and \
                    not law_written_since(cpath, block["sha256"], theirs, _capture_law(block)):
                out.append(f"capture spec {cpath} changed since the capture (sha256 differs)")
            for k in sorted(set(theirs.params) & set(study_spec.params)):
                key = k if params is None else _ci(against, k)
                if key is not None and theirs.params[k] != against[key]:
                    out.append(f"params.{k}: capture spec {theirs.params[k]!r} != {what} "
                               f"{against[key]!r}")
            for role in ("input", "weight"):
                a, b = getattr(theirs, role), getattr(study_spec, role)
                if (a and a.as_dict()) != (b and b.as_dict()):  # the code rule: quant.law
                    out.append(f"quant.{role}: capture spec {a and a.as_dict()} != study "
                               f"{b and b.as_dict()}")
            if theirs.fixed_point and study_spec.fixed_point and \
                    _capture_law(block) != study_spec.law:
                out.append(f"quant.law: capture {_capture_law(block)!r} != study "
                           f"{study_spec.law!r}" + _law_hint(block))
            if theirs.cell != study_spec.cell:
                out.append(f"arithmetic.cell: capture spec {theirs.cell!r} != study "
                           f"{study_spec.cell!r}")
            elif theirs.cell_params != study_spec.cell_params:
                out.append(f"arithmetic.params: capture spec {theirs.cell_params!r} != "
                           f"study {study_spec.cell_params!r}")
        elif block.get("numerics") and block["numerics"] != study_spec.describe():
            # describe() names any law but div, so this also catches a law difference
            out.append(f"numerics: capture {block['numerics']!r} != study "
                       f"{study_spec.describe()!r} (capture spec file not available)")
    pol = (capture.manifest.get("policy") or {}) if policy else {}
    for fname, value in sorted((pol.get("config") or {}).items()):
        key = _ci(study_spec.params, fname)
        if key is not None and study_spec.params[key] != value:
            out.append(f"policy {pol.get('name')} {fname}={value!r} != study params "
                       f"{key}={study_spec.params[key]!r}")
    return out
