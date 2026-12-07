"""A kernel holding units of several studies, built and simulated from ONE study's
directory (the *driving* study: the one whose tool commands run, whose records the runs
go into). Declared in the driving study's ``study.toml``::

    [harness.kernel]
    units = ["kvw", "../paged-attn::op_spa"]          # UNIT_SEL order after op_passthrough
    pins  = { "../paged-attn" = "71c6253" }            # the other study's commit or tag

- **Naming.** A unit of the driving study is named as in ``[study] units``; a unit of
  another study is ``"<that study's directory>::<unit>"`` (relative to the driving study,
  or absolute), as ``runtime.open`` and ``asp deploy build --unit`` take it. In the kernel,
  in ``build.json`` and in records each unit is its RTL name (unit names are unique in a
  kernel).
- **Pinning.** Every other study named in ``units`` has a pin: its checkout must be at the
  pinned commit (``git rev-parse`` of the pin equal to its ``HEAD``), with no modified
  source; otherwise the command stops and says which (:func:`check`). The driving study
  is pinned by its own records (``source.commit``).
- **Recorded.** ``build.json`` holds ``study_units`` (each unit's study, descriptor and
  source digests) and ``studies`` (each study's commit and dirty flag:
  ``fpga.build.provenance``), plus ``kernel`` (the declaration, the driving study and the
  pins). A scenario's record carries ``tools.study_commit:<study name>`` for every study
  (``bridge.scenario``); a ``asp harness sim`` record of a point in such a kernel carries
  ``tools.kernel_units`` and the same ``study_commit:<name>`` keys.
- **Fit gate.** ``asp deploy build`` checks every unit of the kernel in ITS OWN study's
  records (a large unit with no ``asp fit`` of a kernel holding it stops the link), the
  other study's unit included (``harness/cli.py fit_gate``).

``--unit`` on the command line replaces ``units`` (and needs no pin: a one-off).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from . import units as op_units

KEY = "kernel"  # [harness.kernel]


def declared(st: Any) -> dict[str, Any]:
    """``[harness.kernel]`` of a study (empty: none)."""
    return dict((st.harness or {}).get(KEY) or {})


def split(ref: str, root: Path | None) -> tuple[Path | None, str]:
    """``(study root or None for the driving study's own, unit name)`` of a reference."""
    if op_units.STUDY_REF not in ref:
        return None, ref
    where, _, unit = ref.rpartition(op_units.STUDY_REF)
    p = Path(where).expanduser()
    if not p.is_absolute() and root is not None:
        p = Path(root) / p
    return p.resolve(), unit


def absolute(ref: str, root: Path | None) -> str:
    """A reference with another study's directory made absolute (``units.get`` takes it
    from any working directory)."""
    other, unit = split(ref, root)
    return unit if other is None else f"{other}{op_units.STUDY_REF}{unit}"


def refs(st: Any, root: Path) -> list[str]:
    """The kernel's unit references from ``[harness.kernel] units``, absolute."""
    return [absolute(str(r), root) for r in declared(st).get("units") or []]


def _rev(root: Path, rev: str) -> str | None:
    from agentsparse.hwtools import launch

    out = launch.git(["-C", str(root), "rev-parse", f"{rev}^{{commit}}"], timeout=30)
    return out.stdout.strip() if out.ok else None


def check(st: Any, root: Path, names: list[str] | None = None) -> list[str]:
    """Why the declared kernel cannot be built from this study now (empty: it can): an
    other study without a pin, not a git checkout, not at its pin, or with a modified
    source. ``names``: the references in use (default: the declaration's)."""
    from agentsparse.harness.operator.fpga.build import _git

    decl = declared(st)
    pins = {str(Path(k).expanduser() if Path(k).expanduser().is_absolute()
                else (root / k)): str(v) for k, v in (decl.get("pins") or {}).items()}
    pins = {str(Path(k).resolve()): v for k, v in pins.items()}
    out = []
    seen: set[str] = set()
    for ref in names if names is not None else refs(st, root):
        other, unit = split(ref, root)
        if other is None or str(other) in seen or other == Path(root).resolve():
            continue
        seen.add(str(other))
        pin = pins.get(str(other))
        if pin is None:
            out.append(f"{unit}: {other} has no pin in [harness.kernel] pins (its commit or "
                       "tag, so the kernel is the same kernel next time)")
            continue
        head = _git(other)
        if head is None:
            out.append(f"{unit}: {other} is not a git checkout (a pin names a commit)")
            continue
        want = _rev(other, pin)
        if want is None:
            out.append(f"{unit}: pin {pin!r} is not a commit of {other}")
        elif want != head["commit"]:
            out.append(f"{unit}: {other} is at {head['commit'][:12]}, the pin {pin!r} is "
                       f"{want[:12]} (check out the pin, or move the pin with a decisions.md "
                       "entry)")
        if head["dirty"]:
            out.append(f"{unit}: {other} has modified sources (a pinned study is used as "
                       "committed)")
    return out


def describe(st: Any, root: Path) -> dict[str, Any]:
    """What ``build.json`` records of the declaration (``kernel``)."""
    decl = declared(st)
    if not decl:
        return {}
    return {"driving_study": str(Path(root).resolve()), "units": refs(st, root),
            "pins": {str((root / k).resolve() if not Path(k).is_absolute() else Path(k)): str(v)
                     for k, v in (decl.get("pins") or {}).items()}}


def unit_root(ref: str, root: Path | None) -> Path | None:
    """The study a reference's unit belongs to (the driving study for its own)."""
    other, _ = split(ref, root)
    return other if other is not None else (Path(root).resolve() if root else None)


def fits_holding(root: Path, names: list[str]) -> list[dict[str, Any]]:
    """The driving study's ``asp fit`` records of a kernel that held every unit of
    ``names`` (``tools.fit_units``)."""
    from agentsparse import results

    try:
        rows = results.active(results.load(root, check=False))
    except (OSError, ValueError):
        return []
    from agentsparse.flow import fit

    want = set(names)
    return [r for r in rows if fit.fit_evidence(r)  # a fit with no verdict is no fit
            and want <= set(str((r.get("tools") or {}).get("fit_units") or "").split(","))]


def fit_gate(root: Path, names: list[str]) -> str:
    """The fit gate's part for a kernel of several studies' units (``""``: go ahead; also
    when the kernel holds one study's units, which ``harness/cli.py fit_gate`` checks as
    before). Each unit is looked up in ITS OWN study's records: one at or above the
    threshold with no ``asp fit`` of a kernel holding it stops the link. Then the kernel as
    a whole: when its study units together synthesized at or above the threshold, an
    ``asp fit`` of a kernel holding all of them must be in the driving study's records (a
    fit of each unit alone says nothing of the two side by side)."""
    from agentsparse.flow import fit

    from . import kernel as op_kernel

    studies = {str(unit_root(n, root)) for n in names if n not in op_kernel.BUILTIN_UNITS}
    if len(studies) < 2:
        return ""
    total, held = 0, []
    for ref in names:
        if ref in op_kernel.BUILTIN_UNITS:
            continue
        ur, unit = unit_root(ref, root), split(ref, root)[1]
        s = fit.status(ur, unit)
        held.append(unit)
        total += int(s["lut"] or 0)
        if s["large"] and s["fit"] is None and not fits_holding(root, [unit]):
            return (f"{unit} ({ur.name}) synthesized at {s['lut']:,} LUT (at or above "
                    f"{s['threshold']:,}) and no asp fit record of a kernel holding it exists "
                    "in its study or this one: run `asp fit` on this kernel first (docs/fit.md), "
                    "or pass --no-fit-check")
    if total >= fit.FIT_LUT_THRESHOLD and not fits_holding(root, held):
        return (f"the kernel's units {held} from {len(studies)} studies synthesized at "
                f"{total:,} LUT together (at or above {fit.FIT_LUT_THRESHOLD:,}; each unit's "
                "latest synthesis in its own study) and this study has no asp fit record of a "
                "kernel holding all of them: run `asp fit` here first (it builds the "
                "[harness.kernel] kernel), or pass --no-fit-check")
    return ""


def record_tools(units: list[Any]) -> dict[str, str]:
    """``tools`` a record of a run in a kernel of several studies carries: ``kernel_units``
    and ``study_commit:<name>`` per study (commit, ``+dirty``)."""
    from agentsparse.bridge.scenario import kernel_studies

    roots = {str(u.root) for u in units if getattr(u, "root", None) is not None}
    if len(roots) < 2:
        return {}
    out = {"kernel_units": ",".join(u.name for u in units)}
    for _, s in sorted(kernel_studies(units).items()):
        out[f"study_commit:{s['name']}"] = str(s.get("commit") or "")[:12] + (
            "+dirty" if s.get("dirty") else "")
    return out


__all__ = ["KEY", "absolute", "check", "declared", "describe", "fit_gate", "fits_holding",
           "record_tools", "refs", "split", "unit_root"]
