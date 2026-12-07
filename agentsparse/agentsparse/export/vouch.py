"""What an export vouches for, checked before anything is packaged (``asp export``).

An exported closure is somebody else's starting point, so it is held to the checks a
regression of the same study holds its run to (``flow.regress``, step ``mirror`` and the
framework pin), and its manifest says what was packaged, read from the files:

- **the study's generated headers at the requested point.** The committed
  ``hw/rtl/gen/params.svh`` equals the render of ``model/config.py``'s parameters (the
  rule of ``flow.params.mirror_check``, read only: nothing in the study is written); the
  harness header and the slot headers (``op_params.svh``, ``mp_params.svh``, the write
  port's) are what the framework would write, in every macro the closure uses; at a
  ``--set`` point, ``config.py`` applies the overrides itself. A header the study's own
  script generates (any other file under ``gen/``, or one whose first five lines say
  "generated" or "do not edit" in any case) is one asp cannot render at another point:
  at a point whose parameters differ from the base ones it is refused unless study.toml
  declares what it depends on (``[gen] depends``, validated), and then only when one of
  those changes (:func:`point_generated_problem`: the one rule
  ``flow.params`` gets for export and deploy build); at the base point it is listed as
  the study's (the study's own test vouches for it).
- **the environment.** A non-empty ``ASP_PARAMS`` would reach the rendered headers
  without being in the request: refused (:func:`environment`).
- **the framework pin.** ``[study] framework`` refuses an export on another framework
  commit, as it refuses a record (``framework_pin = "warn"``: exported, and the manifest
  carries ``framework_off_pin``).
- **the tree.** The study's uncommitted or untracked sources (the records' rule,
  ``results.records.changed_paths``) are named in the manifest.
- **the packaged parameters.** :func:`packaged_params` reads the `` `define`` lines of the
  ``params.svh`` the closure includes; every requested build parameter must be there at
  its requested value (and, for a study unit, every parameter at its value at the point).

Every refusal is an :class:`.rtl.ExportError` (exit 1) saying how to repair it.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from .rtl import ExportError

DEFINE = re.compile(r"^\s*`define\s+(\w+)[ \t]*(.*?)\s*$", re.M)
MACRO_USE = re.compile(r"`(\w+)")
GEN_MARK = re.compile(r"generated|do not edit", re.I)  # in a header's first five lines
PARAMS_HEADER = "params.svh"


def _defines(text: str) -> dict[str, str]:
    return {m.group(1): m.group(2) for m in DEFINE.finditer(text)}


def _value(text: str) -> Any:
    for cast in (int, float):
        try:
            return cast(text)
        except ValueError:
            pass
    if len(text) >= 2 and text[0] == text[-1] == '"':
        return text[1:-1]
    return text


def _rel(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return str(path)


# -- the environment, the framework pin and the tree ------------------------------------------


def environment() -> None:
    """Refuse a non-empty ``ASP_PARAMS``: ``flow.params.effective`` layers it under
    ``--set``, so a point rendered here would hold values the manifest's ``requested``
    does not name (``ASP_PARAMS='{"LANES": 16}'`` with ``--set D=64`` packaged LANES 16).
    Not ``flow.params.effective(..., use_env=False)``: that rule ignores the environment
    where a package already names its point (``asp fit --kernel``); an export renders its
    point from the request, so an environment value would be silently dropped or silently
    taken, and refusing it is the only answer that keeps the manifest whole."""
    import os

    from agentsparse.flow import params as fp

    raw = os.environ.get(fp.ENV, "").strip()
    if raw and raw not in ("{}", "null"):
        raise ExportError(f"export refused: {fp.ENV} is set ({raw[:120]}); an export takes "
                          "its point from --set only, so the manifest names every value it "
                          f"packages. Unset {fp.ENV} and pass the values as --set K=V")


def pin(root: Path) -> dict[str, Any]:
    """The study's framework pin: ``{"framework_pin": pin or None}``, plus
    ``framework_off_pin`` (the framework that exported) when ``framework_pin = "warn"``
    lets an export off the pin through. Raises :class:`ExportError` when the pin refuses."""
    from agentsparse import study as study_mod
    from agentsparse.flow import framework

    st = study_mod.load(root)
    pinned = str((st.raw.get("study") or {}).get("framework") or "").strip() or None
    problem = framework.pin_problem(st)
    out: dict[str, Any] = {"framework_pin": pinned}
    if problem and framework.pin_mode(st) == "warn":
        out["framework_off_pin"] = framework.installed()
    elif problem:
        raise ExportError(f"export refused: {problem}")
    return out


def tree(root: Path) -> dict[str, Any]:
    """The study's checkout: commit (``-dirty`` when a source differs from it, untracked
    ones included) and the changed sources."""
    from agentsparse.hwtools import launch
    from agentsparse.results import records

    r = launch.git(["rev-parse", "HEAD"], cwd=root)
    commit = r.stdout.strip() if r.ok else None
    changed = records.changed_paths(root) if commit else None
    dirty = None if changed is None else bool(changed)
    return {"study_commit": f"{commit}-dirty" if dirty else commit, "study_dirty": dirty,
            "study_changed": (changed or [])[:50]}


# -- the study's generated headers -----------------------------------------------------------


def _slot_texts(root: Path) -> dict[str, str]:
    """The slot headers a study's ``hw/rtl/gen`` holds, as the framework writes them now."""
    from agentsparse.harness.memory_path.model import config as mp_config
    from agentsparse.harness.operator import hls as op_hls
    from agentsparse.harness.operator.model import config as op_config

    p = op_config.params()
    out = {"op_params.svh": op_config.header_text(p), "mp_params.svh": mp_config.header_text(p)}
    for rel, text in op_hls.slot_headers(root).items():
        out[Path(rel).name] = text
    return out


def point_generated_problem(root: Path, values: dict[str, Any], header: Path) -> str:
    """Why the committed generated ``header`` (not ``params.svh``, a slot or the harness
    header; :func:`headers` decides which headers come here: those the closure reads under
    ``gen/`` at any depth and those marked generated elsewhere) cannot stand at the point
    whose effective parameters are ``values``; ``""`` when it can. The one rule of
    ``asp export`` and ``asp deploy build``: ``flow.params.gen_header_problem`` (its
    declaration, ``study.toml [gen] depends``, validated by ``flow.params.gen_depends``)."""
    from agentsparse.flow import params as fp

    try:
        return fp.gen_header_problem(root, values, header)
    except fp.ParamError as exc:
        raise ExportError(f"export refused: {exc}") from None


def headers(root: Path, unit: Any, requested: dict[str, Any], read: list[Path],
            sources: list[Path], build: Path | None) -> dict[str, Any]:
    """Check every generated header of study ``root`` the closure reads (``read``: the
    headers Verilator read; ``sources``: the closure's sources; ``build``: where this
    export rendered the point's headers). Returns the manifest's ``generated`` entries;
    raises :class:`ExportError` on a stale or unrenderable one."""
    from agentsparse.flow import params as fp

    config = root / fp.CONFIG_REL
    if not config.is_file():
        return {"generated": []}
    base = fp.base(root)
    per_call = set(getattr(unit, "per_call", ()) or ())
    build_req = {k: v for k, v in requested.items() if k in base and k not in per_call}
    changed = {k: v for k, v in build_req.items() if v != base.get(k)}
    values = fp.effective(root, changed) if changed else base
    moved = sorted(k for k in values if values.get(k) != base.get(k))
    committed = root / fp.HEADER["rtl"]
    if committed.is_file() and committed.read_text() != fp.render("rtl", base):
        raise ExportError(f"export refused: {fp.HEADER['rtl']} is stale against "
                          "model/config.py (as asp regress would refuse it); regenerate with "
                          "`asp regress --regen` and commit it (never edit it by hand)")
    harness = fp.harness_name(root)
    if harness in fp.HARNESS_FOLLOWS:
        fname = fp.HARNESS_FOLLOWS[harness][0]
        hdr = committed.parent / fname
        if hdr.is_file() and hdr.read_text() != fp.harness_header_text(harness, base):
            raise ExportError(f"export refused: {_rel(hdr, root)} (the {harness} harness "
                              "header) is stale against model/config.py; regenerate with "
                              "`asp regress --regen` and commit it")
    requested_cfg = {k: v for k, v in requested.items() if k in base}
    if requested_cfg:
        want = fp.effective(root, requested_cfg)
        seen = fp.config_view(root, want)
        if seen != want:
            diff = {k: (seen.get(k), v) for k, v in want.items() if seen.get(k) != v}
            raise ExportError("export refused: model/config.py does not apply one-run "
                              f"overrides (config.PARAMS vs effective: {diff}); "
                              f"{fp.TAIL_HINT}")
    used = {m for s in sources for m in MACRO_USE.findall(Path(s).read_text(errors="replace"))}
    slot = _slot_texts(root)
    out = []
    for h in read:
        h = Path(h).resolve()
        if build is not None and h.is_relative_to(Path(build).resolve()):
            out.append({"from": h.name, "checked": f"rendered by this export at {changed}"})
            continue
        if not h.is_relative_to(root.resolve()):
            continue  # the framework's own headers: its own tests hold them
        rel = _rel(h, root)
        head = "\n".join(h.read_text(errors="replace").splitlines()[:5])
        in_gen = "gen" in h.relative_to(root.resolve()).parts[:-1]
        if not in_gen and not GEN_MARK.search(head):
            continue  # a hand-written header
        if h == committed.resolve():
            if moved:
                raise ExportError(f"export refused: the closure reads the committed {rel} "
                                  f"(the defaults), not one rendered at {changed}")
            out.append({"from": rel, "checked": "equal to the render of model/config.py"})
            continue
        if h.name in slot:
            mine, theirs = _defines(h.read_text()), _defines(slot[h.name])
            bad = sorted(k for k in used if k in mine or k in theirs
                         if mine.get(k) != theirs.get(k))
            if bad:
                raise ExportError(f"export refused: {rel} differs from the operator slot's "
                                  f"{h.name} in macros the closure uses ({', '.join(bad)}); "
                                  "`asp harness init` or `asp regress --regen` rewrites it")
            out.append({"from": rel, "checked": "the slot's header in every macro used"})
            continue
        if fp.harness_name(root) in fp.HARNESS_FOLLOWS and \
                h.name == fp.HARNESS_FOLLOWS[fp.harness_name(root)][0]:
            if moved:
                raise ExportError(f"export refused: {rel} (the harness header) is not "
                                  f"rendered at {changed}; export at the committed point")
            out.append({"from": rel, "checked": "the harness header of model/config.py"})
            continue
        problem = point_generated_problem(root, values, h)
        if problem:
            raise ExportError(f"export refused: {problem}")
        out.append({"from": rel, "checked": (
            "the study's own generated file, at the committed parameters; [gen] depends "
            "names what it is made of, none changed at this point" if moved else
            "the study's own generated file (asp does not re-derive it; the study's tests "
            "do)")})
    return {"generated": out}


# -- the packaged parameters ------------------------------------------------------------------


def packaged_params(read: list[Path], unit: Any, requested: dict[str, Any],
                    root: Path | None) -> dict[str, Any]:
    """The `` `define``s of the ``params.svh`` the closure includes (``read``), the
    requested build parameters checked against them, and for a study unit every parameter
    checked against its value at the point. Returns the manifest's ``params`` (what was
    packaged), ``requested`` and ``per_call``; raises :class:`ExportError` on a mismatch."""
    from agentsparse.flow import params as fp

    per_call = set(getattr(unit, "per_call", ()) or ())
    build_req = {k: v for k, v in requested.items() if k not in per_call}
    hdrs = [Path(h) for h in read if Path(h).name == PARAMS_HEADER]
    if len(hdrs) > 1:
        raise ExportError(f"the closure reads {len(hdrs)} files named {PARAMS_HEADER}: "
                          f"{[str(h) for h in hdrs]}; one design point has one")
    defs = _defines(hdrs[0].read_text(errors="replace")) if hdrs else {}
    if build_req and not hdrs:
        raise ExportError(f"--set {build_req}: the closure includes no {PARAMS_HEADER}, so "
                          "nothing packaged holds these build parameters")
    bad = {k: (v, defs.get(k)) for k, v in build_req.items()
           if defs.get(k) != fp._literal(v)}
    if bad:
        raise ExportError("the packaged headers are not at the requested point: " + "; ".join(
            f"{k} requested {v!r}, {PARAMS_HEADER} holds "
            f"{'no ' + k if got is None else got}" for k, (v, got) in bad.items()))
    if root is not None and (root / fp.CONFIG_REL).is_file() and hdrs:
        base = fp.base(root)
        changed = {k: v for k, v in build_req.items() if k in base and v != base.get(k)}
        values = fp.effective(root, changed) if changed else base
        off = {k: (fp._literal(v), defs.get(k)) for k, v in values.items()
               if defs.get(k) != fp._literal(v)}
        if off:
            raise ExportError(f"the packaged {PARAMS_HEADER} differs from model/config.py at "
                              f"the point {changed or 'default'}: " + "; ".join(
                                  f"{k} wants {w}, holds {g}" for k, (w, g) in off.items()))
    return {"params": {k: _value(v) for k, v in defs.items() if v},  # not include guards
            "requested": dict(requested),
            "per_call": {k: v for k, v in requested.items() if k in per_call}}
