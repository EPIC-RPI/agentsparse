"""Parameters: overrides, derived values, the generated headers and the mirror check.

``model/config.py`` defines ``PARAMS`` (and optionally ``derive(p) -> dict`` for values
computed from others, such as an index width from a length) and ends with::

    from agentsparse.flow.params import finalize

    finalize(globals())

(an import below code: the template's ``ruff.toml`` exempts ``model/config.py`` from
E402, so the tail needs no ``noqa``, which ruff's default rules would flag as unused).

``finalize`` applies the one-run overrides the flow passes in ``ASP_PARAMS`` (and the
shared ``spec.json`` parameters), then recomputes derived values that were not set
explicitly, so a golden model or testbench that reads ``config.PARAMS`` sees exactly the
parameters of the point being run. The driver side is :func:`effective`, which layers the
same sources through :func:`agentsparse.study.params` and derives the same way.

Generated headers: ``hw/rtl/gen/params.svh`` (``\\`define``; yosys's frontend cannot parse
``import pkg::*`` in a module header) and ``hw/hls/gen/params.h`` (``#define``). The
committed header must equal the render of the un-overridden parameters; an overridden run
renders into ``build/<point>/gen/`` instead and never touches the working tree. A harness
study's harness header in ``hw/rtl/gen/`` is kept with the same parameters
(:func:`harness_mirror`): the stream harness's ``st_params.svh`` follows them (checked,
regenerated, rendered per point). The memory-path harness's ``mp_params.svh`` takes no
study parameter (see :data:`HARNESS_FOLLOWS`).
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import os
import re
import sys
import tomllib
from collections.abc import Callable
from pathlib import Path
from typing import Any

ENV = "ASP_PARAMS"
CONFIG_REL = Path("model") / "config.py"
HEADER = {"rtl": Path("hw") / "rtl" / "gen" / "params.svh",
          "hls": Path("hw") / "hls" / "gen" / "params.h"}
TAIL_HINT = (
    "end model/config.py with:\n"
    "    from agentsparse.flow.params import finalize\n\n"
    "    finalize(globals())"
)


class ParamError(ValueError):
    """An override, a derived value or a generated header is wrong."""


# ── config.py side ───────────────────────────────────────────────────────────────────────


def _spec_params(config_file: Path) -> dict[str, Any]:
    spec = config_file.resolve().parent.parent / "spec.json"
    return json.loads(spec.read_text()).get("params", {}) if spec.is_file() else {}


def resolve(
    base: dict[str, Any],
    layers: list[tuple[str, dict[str, Any]]],
    derive: Callable[[dict[str, Any]], dict[str, Any]] | None,
) -> dict[str, Any]:
    """Apply override layers in order (an unknown name is an error), then fill derived
    values for every name no layer set explicitly."""
    values = dict(base)
    explicit: set[str] = set()
    for origin, layer in layers:
        unknown = sorted(set(layer) - set(values))
        if unknown:
            raise ParamError(f"{origin} sets parameters config.py does not define: {unknown}")
        values.update(layer)
        explicit |= set(layer)
    if derive is not None:
        derived = derive(dict(values))
        unknown = sorted(set(derived) - set(values))
        if unknown:
            raise ParamError(f"derive() returns names PARAMS does not define: {unknown}")
        values.update({k: v for k, v in derived.items() if k not in explicit})
    return values


def finalize(namespace: dict[str, Any]) -> dict[str, Any]:
    """Called at the bottom of ``model/config.py`` with ``globals()``: rewrites ``PARAMS``
    with spec.json parameters, ``ASP_PARAMS`` and derived values. Returns the result."""
    config_file = Path(namespace.get("__file__", CONFIG_REL))
    layers = [("spec.json", _spec_params(config_file))]
    raw = os.environ.get(ENV)
    if raw:
        layers.append((ENV, json.loads(raw)))
    namespace["PARAMS"] = resolve(namespace["PARAMS"], layers, namespace.get("derive"))
    return namespace["PARAMS"]


# ── driver side ──────────────────────────────────────────────────────────────────────────


def load_config(root: str | Path) -> Any:
    """Import ``model/config.py`` with ``ASP_PARAMS`` hidden (base values only)."""
    path = Path(root) / CONFIG_REL
    spec = importlib.util.spec_from_file_location("_asp_study_config", path)
    if spec is None or spec.loader is None:
        raise ParamError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    saved = os.environ.pop(ENV, None)
    no_pyc = sys.dont_write_bytecode
    sys.dont_write_bytecode = True  # never leave model/__pycache__ in a study tree
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = no_pyc
        if saved is not None:
            os.environ[ENV] = saved
    if not isinstance(getattr(module, "PARAMS", None), dict):
        raise ParamError(f"{path} defines no PARAMS dict")
    return module


def env_params() -> dict[str, Any]:
    """``ASP_PARAMS`` as a dict (``{}`` unset); invalid JSON is a :class:`ParamError`."""
    raw = os.environ.get(ENV)
    if not raw:
        return {}
    try:
        got = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ParamError(f"{ENV} is not valid JSON ({exc.msg} at column {exc.colno}): "
                         f"{raw[:80]!r}") from None
    if not isinstance(got, dict):
        raise ParamError(f"{ENV} must be a JSON object of NAME: value, got {raw[:80]!r}")
    return got


def effective(root: str | Path, overrides: dict[str, Any] | None = None, *,
              use_env: bool = True) -> dict[str, Any]:
    """The parameters of one run: config.PARAMS, spec.json, ``ASP_PARAMS`` (unless
    ``use_env`` is False: a point named elsewhere, such as a packaged kernel's), ``overrides``,
    then derived values (``config.derive``) for every name not set explicitly."""
    module = load_config(root)
    base = dict(module.PARAMS)
    layers = [("spec.json", _spec_params(Path(root) / CONFIG_REL))]
    raw = env_params() if use_env else {}
    if raw:
        layers.append((ENV, raw))
    layers.append(("--set", dict(overrides or {})))
    return resolve(base, layers, getattr(module, "derive", None))


def base(root: str | Path) -> dict[str, Any]:
    """The un-overridden parameters (what the committed headers must hold)."""
    module = load_config(root)
    layers = [("spec.json", _spec_params(Path(root) / CONFIG_REL))]
    return resolve(dict(module.PARAMS), layers, getattr(module, "derive", None))


def baseline_overrides(candidate: dict[str, Any], baseline: dict[str, Any],
                       values: dict[str, Any]) -> dict[str, Any]:
    """Overrides of the baseline run that stands for one candidate point, when the baseline
    is a point of the same unit (``study.toml [baseline] params``): the candidate's
    overrides, then the baseline's values. A value ``"@NAME"`` takes the candidate's value
    of parameter ``NAME`` (``K = "@N_IN"``: a dense baseline keeps every column).
    ``values`` are the candidate point's effective parameters."""
    out = dict(candidate)
    for name, v in baseline.items():
        if name not in values:
            raise ParamError(f"[baseline] params sets {name!r}, which config.py does not "
                             "define")
        if isinstance(v, str) and v.startswith("@"):
            if v[1:] not in values:
                raise ParamError(f"[baseline] params {name} = {v!r}: no parameter {v[1:]!r}")
            v = values[v[1:]]
        out[name] = v
    return out


def point_name(overrides: dict[str, Any] | None) -> str:
    """Build-directory name of a design point: ``default`` or ``K-32_N_IN-1024``."""
    if not overrides:
        return "default"
    parts = [f"{k}-{v}" for k, v in sorted(overrides.items())]
    return re.sub(r"[^A-Za-z0-9_.=-]", "_", "_".join(parts))


# ── headers ──────────────────────────────────────────────────────────────────────────────


def _literal(value: Any) -> str:
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return repr(value)
    return json.dumps(str(value))


def per_call(root: str | Path, values: dict[str, Any]) -> list[str]:
    """The names a call carries at run time rather than the hardware: ``config.PER_CALL``
    and every derived value (``config.derive``) that changes with one of them (``OUT_BYTES``
    from ``VERIFY``). The hls header leaves them out: a stage must not read a call's value
    at its build value."""
    module = load_config(root)
    names = [str(n) for n in getattr(module, "PER_CALL", ()) or () if n in values]
    derive = getattr(module, "derive", None)
    if not names or derive is None:
        return names
    out = list(names)
    base = {k: v for k, v in values.items()}
    try:
        ref = derive(dict(base))
    except Exception:  # noqa: BLE001 - a derive that cannot take a probe value: names only
        return out
    for n in names:
        v = base[n]
        for probe in ((0, 1) if isinstance(v, bool | int) else ()):
            if probe == v:
                continue
            try:
                got = derive({**base, n: probe})
            except Exception:  # noqa: BLE001
                continue
            out += [k for k in got if got.get(k) != ref.get(k) and k not in out]
    return out


def render(flavor: str, values: dict[str, Any], *, point: str = "default",
           hidden: list[str] | tuple[str, ...] = ()) -> str:
    """The generated parameter header for ``flavor`` (``rtl`` or ``hls``); ``hidden``: the
    per-call names (:func:`per_call`) an hls header leaves out, named in a comment."""
    origin = "model/config.py" if point == "default" else f"model/config.py, point {point}"
    head = [f"// GENERATED by asp from {origin}. Do not edit by hand.",
            "// Regenerate with: asp regress --regen"]
    if flavor == "rtl":
        body = ["`ifndef PARAMS_SVH", "`define PARAMS_SVH"]
        body += [f"`define {k} {_literal(v)}" for k, v in values.items()]
        body += ["`endif"]
    elif flavor == "hls":
        if hidden:
            head.append("// Per call (cfg_user at run time), not in this header: "
                        + ", ".join(hidden))
        body = ["#ifndef PARAMS_H", "#define PARAMS_H"]
        body += [f"#define {k} {_literal(v)}" for k, v in values.items() if k not in hidden]
        body += ["#endif"]
    else:
        raise ParamError(f"unknown flavor {flavor!r}")
    return "\n".join(head + body) + "\n"


def still_per_call(root: Path, flavor: str) -> list[str]:
    """The per-call names an hls study's committed header still defines (rendered before
    they were left out; ``asp regress --regen`` drops them); [] otherwise."""
    if flavor != "hls" or not (root / HEADER[flavor]).is_file():
        return []
    base_values = base(root)
    hidden = per_call(root, base_values)
    text = (root / HEADER[flavor]).read_text()
    return hidden if hidden and text == render(flavor, base_values) else []


def write_header(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.is_file() or path.read_text() != text:
        path.write_text(text)


def mirror_check(
    root: Path, flavor: str, overrides: dict[str, Any], gen_dir: Path, *, regen: bool = False
) -> dict[str, Any]:
    """Committed header == render(base params); write the point's header into ``gen_dir``;
    and, for an overridden point, prove config.py applies the overrides itself (a golden
    model that silently ignored them would vouch for the wrong design)."""
    committed = root / HEADER[flavor]
    base_values = base(root)
    hidden = per_call(root, base_values) if flavor == "hls" else []
    want = render(flavor, base_values, hidden=hidden)
    if regen or not committed.is_file():
        write_header(committed, want)
    elif hidden and committed.read_text() == render(flavor, base_values):
        pass  # written before 2026-11-24 with the per-call names (still_per_call says so)
    elif committed.read_text() != want:
        raise ParamError(
            f"{HEADER[flavor]} is stale against model/config.py; regenerate with "
            "`asp regress --regen` and commit it (never edit it by hand)"
        )
    values = effective(root, overrides)
    harness_mirror(root, base_values, values, gen_dir if overrides else None, regen=regen)
    if overrides:
        name = point_name(overrides)
        write_header(gen_dir / HEADER[flavor].name, render(
            flavor, values, point=name,
            hidden=per_call(root, values) if flavor == "hls" else ()))
        seen = config_view(root, values)
        if seen != values:
            diff = {k: (seen.get(k), v) for k, v in values.items() if seen.get(k) != v}
            raise ParamError(
                "model/config.py does not apply one-run overrides "
                f"(config.PARAMS vs effective: {diff}); {TAIL_HINT}"
            )
    return values


# ── harness headers ──────────────────────────────────────────────────────────────────────
# A harness study's RTL also includes the harness's own header from hw/rtl/gen (written by
# asp harness init). The stream harness takes IN_W, OUT_W and CFG_W from the study's
# model/config.py (its starter, its testbench helper, asp harness sim), so its header
# follows the study's parameters: checked against the base values like params.svh,
# rewritten by --regen, rendered into the point's gen/ for an overridden point. The
# memory-path harness takes its parameters from `asp harness sim --set` only: its header
# (MP_*) and a study's testbenches (harness/memory_path/tb/common.py) stay at the harness's
# values whatever the study's config.py says, and the study's own macros of the same names
# (ADDR_W, BEAT_W, ...) are unprefixed, so a study value never reaches the harness through
# asp sim / regress / synth and nothing is checked there.
HARNESS_FOLLOWS = {"stream": ("st_params.svh", "agentsparse.harness.stream.model.config")}


def harness_name(root: str | Path) -> str:
    """``[harness] name`` of the study at ``root`` (``none`` without a study.toml; a bad
    study.toml is reported by ``agentsparse.study.load``, not here)."""
    path = Path(root) / "study.toml"
    try:
        raw = tomllib.loads(path.read_text()) if path.is_file() else {}
    except tomllib.TOMLDecodeError:
        return "none"
    return str((raw.get("harness") or {}).get("name") or "none")


def harness_header_text(harness: str, values: dict[str, Any]) -> str:
    """The text of the following harness header (:data:`HARNESS_FOLLOWS`) at the study's
    ``values``: the harness's parameters of the same names, then its own defaults."""
    cfg = importlib.import_module(HARNESS_FOLLOWS[harness][1])
    try:
        return cfg.header_text(cfg.params({k: v for k, v in values.items()
                                           if k in cfg.PARAMS}))
    except ValueError as exc:
        raise ParamError(f"the {harness} harness refuses the study's parameters: {exc}") \
            from None


def harness_mirror(root: str | Path, base_values: dict[str, Any], values: dict[str, Any],
                   point_dir: Path | None, *, regen: bool = False) -> None:
    """Keep the harness header of the study at ``root`` with its parameters (see the
    comment above :data:`HARNESS_FOLLOWS`): ``base_values`` the un-overridden ones,
    ``values`` the point's, ``point_dir`` the point's gen/ (None at the default point)."""
    harness = harness_name(root)
    gen = Path(root) / HEADER["rtl"].parent
    if harness in HARNESS_FOLLOWS:
        fname = HARNESS_FOLLOWS[harness][0]
        committed = gen / fname
        want = harness_header_text(harness, base_values)
        if regen or not committed.is_file():
            write_header(committed, want)
        elif committed.read_text() != want:
            raise ParamError(
                f"{committed.relative_to(root)} (the {harness} harness header) is stale "
                "against model/config.py; regenerate with `asp regress --regen` and commit "
                "it (never edit it by hand)")
        if point_dir is not None:
            write_header(point_dir / fname, harness_header_text(harness, values))


def derived_names(root: str | Path) -> list[str]:
    """The names ``config.derive`` computes (a ``--set`` of one would package a design
    inconsistent with its own derivation)."""
    module = load_config(root)
    derive = getattr(module, "derive", None)
    if derive is None:
        return []
    return sorted(derive(dict(base(root))))


#: headers in a study's hw/rtl/gen that a harness writes itself (its slot headers) or that
#: asp renders per point: no study declaration needed for them
SLOT_HEADERS = ("params.svh", "params.h", "op_params.svh", "mp_params.svh",
                "op_wr_params.svh", "st_params.svh")


def gen_depends(root: str | Path) -> dict[str, list[str]] | None:
    """``study.toml [gen] depends``, validated: header -> the parameters it is generated
    from (``[]``: declared independent of every parameter); None when the study declares
    nothing. A header is named by its path relative to ``hw/rtl/gen`` (``exp_rom.svh``,
    ``rom/x.svh``) or, outside it, relative to the study root. A value that is not a list of
    strings, a ``depends`` that is not a table, or a parameter name ``model/config.py``
    does not define is a :class:`ParamError`."""
    path = Path(root) / "study.toml"
    try:
        raw = tomllib.loads(path.read_text()) if path.is_file() else {}
    except tomllib.TOMLDecodeError:
        return None  # agentsparse.study.load reports a broken study.toml
    gen = raw.get("gen")
    if gen is None:
        return None
    if not isinstance(gen, dict):
        raise ParamError("study.toml [gen] must be a table")
    dep = gen.get("depends")
    if dep is None:
        return None
    example = '{ "exp_rom.svh" = ["EXP_W", "EXP_F"] }'
    if not isinstance(dep, dict):
        raise ParamError(f"study.toml [gen] depends must be a table of header -> list of "
                         f"parameter names, e.g. {example}; got {type(dep).__name__}")
    for k, v in dep.items():
        if not isinstance(v, list) or not all(isinstance(x, str) for x in v):
            raise ParamError(f"study.toml [gen] depends.\"{k}\" must be a list of parameter "
                             f"names ([] when the header depends on none), got {v!r}")
    known = set(base(root))
    unknown = sorted({x for v in dep.values() for x in v} - known)
    if unknown:
        raise ParamError(f"study.toml [gen] depends names parameters model/config.py does not "
                         f"define: {unknown}")
    named: dict[Path, str] = {}
    for k in dep:  # every key names exactly one header, and no header has two keys
        h = _key_target(Path(root), str(k))
        if h in named:
            raise ParamError(f"study.toml [gen] depends keys {named[h]!r} and {str(k)!r} name "
                             f"one header ({_names(Path(root), h)[-1]}): keep one")
        named[h] = str(k)
    return {str(k): list(v) for k, v in dep.items()}


def generated_headers(root: str | Path) -> list[Path]:
    """The study's generated headers a ``[gen] depends`` key may name: every header under
    ``hw/rtl/gen`` (subdirectories included) and every one elsewhere under ``hw/`` that
    :func:`generated_header` marks."""
    root = Path(root)
    gen = root / HEADER["rtl"].parent
    pats = ("*.svh", "*.vh", "*.h")
    out = {h.resolve() for pat in pats for h in gen.rglob(pat)
           if not (h.parent == gen and h.name in SLOT_HEADERS)} if gen.is_dir() else set()
    hw = root / "hw"
    if hw.is_dir():
        out |= {h.resolve() for pat in pats for h in hw.rglob(pat)
                if h.name not in SLOT_HEADERS and generated_header(h)}
    return sorted(out)


def _names(root: Path, h: Path) -> list[str]:
    """The keys that may name ``h``: its path relative to ``hw/rtl/gen`` (when under it) and
    its path relative to the study root."""
    gen = (root / HEADER["rtl"].parent).resolve()
    out = []
    for base_dir in (gen, root.resolve()):
        if h.resolve().is_relative_to(base_dir):
            out.append(h.resolve().relative_to(base_dir).as_posix())
    return out


def _key_target(root: Path, key: str) -> Path:
    """The one header a ``[gen] depends`` key names: a path relative to ``hw/rtl/gen``
    (subdirectories allowed) or to the study root; a bare file name only when exactly one
    generated header (:func:`generated_headers`) has it. Anything else is a ParamError
    naming the candidates."""
    found = generated_headers(root)  # only these: never a slot header or a plain file
    exact = [h for h in found if key in _names(root, h)]
    if len(exact) == 1:
        return exact[0]
    by_name = [h for h in found if h.name == key] if "/" not in key and not exact else []
    if len(by_name) == 1:
        return by_name[0]
    many = exact or by_name
    cands = sorted({_names(root, h)[-1] for h in (many or found)})
    why = (f"is ambiguous: it names {len(many)} generated headers" if len(many) > 1 else
           "names no generated header")
    raise ParamError(f"study.toml [gen] depends key {key!r} {why}: name it by its path "
                     f"relative to hw/rtl/gen or to the study root (candidates: {cands})")


#: what marks a header written by a generator (looked for in its first five lines)
GENERATED_MARKERS = ("generated", "do not edit")


def generated_header(path: str | Path) -> bool:
    """A header a generator wrote: ``GENERATED`` (any case) or ``do not edit`` in its first
    five lines. For callers that pass headers from outside ``hw/rtl/gen``."""
    try:
        head = "\n".join(Path(path).read_text(errors="replace").splitlines()[:5]).lower()
    except OSError:
        return False
    return any(m in head for m in GENERATED_MARKERS)


_INCLUDE = re.compile(r'^\s*`include\s+"([^"]+)"', re.M)


def included_headers(sources: list[str | Path], include_dirs: list[str | Path]) -> list[Path]:
    """Every header the ``sources`` reach through `` `include "..."`` (headers included by
    headers too), each resolved as a compiler does: beside the including file, then along
    ``include_dirs`` in order. Unresolved names are left out."""
    dirs = [Path(d) for d in include_dirs]
    seen: dict[Path, None] = {}
    todo = [Path(x) for x in sources]
    while todo:
        f = todo.pop()
        try:
            text = f.read_text(errors="replace")
        except OSError:
            continue
        for name in _INCLUDE.findall(text):
            for d in (f.parent, *dirs):
                h = (d / name)
                if h.is_file():
                    h = h.resolve()
                    if h not in seen:
                        seen[h] = None
                        todo.append(h)
                    break
    return sorted(seen)


def _changed(root: str | Path, values: dict[str, Any]) -> dict[str, tuple[Any, Any]]:
    base_values = base(root)
    return {k: (base_values[k], v) for k, v in values.items()
            if k in base_values and base_values[k] != v}


def _header_path(root: Path, header: str | Path) -> Path:
    """``header`` as a path: absolute as given, else relative to ``hw/rtl/gen`` when it
    is there, else to the study root."""
    h = Path(header)
    if h.is_absolute():
        return h
    gen = root / HEADER["rtl"].parent
    return (gen / h) if (gen / h).exists() else (root / h)


def _deps_for(root: Path, header: Path, declared: dict[str, list[str]] | None
              ) -> tuple[str, list[str] | None]:
    """(the name messages use for ``header``, the parameters ``[gen] depends`` declares for
    it, None when undeclared), by the key rule of :func:`_key_target`."""
    names = _names(root, header)
    label = names[-1] if names else header.name  # relative to the study root
    for key, deps in (declared or {}).items():
        if _key_target(root, key) == header.resolve():
            return label, deps
    return label, None


def gen_header_problem(root: str | Path, values: dict[str, Any], header: str | Path) -> str:
    """Why one generated ``header`` cannot go into a build at ``values`` (``""``: it can).
    ``header``: a path (absolute, or relative to ``hw/rtl/gen``, else to the study root).
    At the base point nothing is refused. At another point the header is refused unless
    ``study.toml [gen] depends`` (:func:`gen_depends`) declares what it depends on, and then
    when one of those parameters differs from the base point. Raises :class:`ParamError`
    for an invalid declaration."""
    root = Path(root)
    declared = gen_depends(root)  # a broken declaration is reported at every point
    changed = _changed(root, values)
    return _problem(root, header, changed, declared) if changed else ""


def _problem(root: Path, header: str | Path, changed: dict[str, tuple[Any, Any]],
             declared: dict[str, list[str]] | None) -> str:
    key, deps = _deps_for(root, _header_path(root, header), declared)
    if deps is None and _layout_header(root, _header_path(root, header)):
        return ""  # a kernel's layouts (asp kernel streams emit): no parameter goes in
    if deps is None:
        at = point_name({k: v[1] for k, v in changed.items()})
        return (f"{key} is generated by the study, not rendered by asp at this point ({at}): "
                f"declare the parameters it depends on in study.toml [gen] depends "
                f"(\"{key}\" = [...], [] when none), or build at the base point")
    return "; ".join(f"{key} depends on {k}, which this point changes ({changed[k][0]} -> "
                     f"{changed[k][1]}): the committed header is generated at the base point; "
                     "regenerate it for this point and commit, or build at the base point"
                     for k in deps if k in changed)


def _layout_header(root: Path, path: Path) -> bool:
    """A header ``asp kernel streams emit`` wrote from a layout file this study pins
    (``[[depends]]`` with ``streams``; the golden step holds it to the pin): it reads the
    study's parameters through its own parameter header, so it is right at every point
    (2026-11-27). A stamped header no pin declares is checked like any other."""
    from agentsparse.flow import depends
    from agentsparse.kernel.emit import read_stamp

    try:
        raw = tomllib.loads((Path(root) / "study.toml").read_text())
        mine = {(Path(root) / rel).resolve() for d in depends.declared(raw)
                for rel in depends.layout_files(d)}
        return path.resolve() in mine and read_stamp(path.read_text(errors="replace")) \
            is not None
    except (OSError, tomllib.TOMLDecodeError, depends.DependsError):
        return False


def gen_header_check(root: str | Path, values: dict[str, Any],
                     headers: list[str | Path] | None = None) -> list[str]:
    """Why the study's generated headers cannot go into a build at ``values`` (``[]``: they
    can): :func:`gen_header_problem` for each of ``headers``, by default every header under
    ``hw/rtl/gen``, its subdirectories included (``gen/rom/x.svh`` reached by a relative
    include), but ``params.svh`` and the harness's slot headers (:data:`SLOT_HEADERS`), which
    asp renders. A caller with headers outside ``hw/rtl/gen`` (found with
    :func:`generated_header`) passes them. asp renders only ``params.svh`` per point; a header
    the study's own script generates (a ROM table from two parameters) stays at the base
    point. A stopgap until one design digest identifies a staged design (every staged source
    and header, the top, the defines, the effective parameters); used by ``asp deploy build``
    of the operator harness, to be adopted by every producer that packages a point."""
    root = Path(root)
    gen = root / HEADER["rtl"].parent
    if headers is None:
        if not gen.is_dir():
            return []
        found = [h for pat in ("*.svh", "*.vh", "*.h") for h in gen.rglob(pat)]
        headers = sorted(h for h in found if not (h.parent == gen and h.name in SLOT_HEADERS))
    declared = gen_depends(root)  # a broken declaration is reported at every point
    changed = _changed(root, values)
    if not changed or not headers:
        return []
    return [x for x in (_problem(root, h, changed, declared) for h in headers) if x]


def config_view(root: Path, values: dict[str, Any]) -> dict[str, Any]:
    """``config.PARAMS`` as a golden test sees it when the driver passes ``values``."""
    code = "import json, config; print(json.dumps(config.PARAMS))"
    env = run_env(root, values)
    from agentsparse.hwtools import launch

    proc = launch.python(["-c", code], exe=sys.executable, cwd=root / "model", env=env,
                         timeout=120)
    if proc.returncode != 0:
        raise ParamError(f"importing model/config.py failed:\n"
                         f"{(proc.stderr or proc.why())[-2000:]}")
    return json.loads(proc.stdout.strip().splitlines()[-1])


def package_root() -> Path:
    """The directory that holds the ``agentsparse`` package (for PYTHONPATH)."""
    return Path(__file__).resolve().parent.parent.parent


def run_env(root: Path, values: dict[str, Any], extra_paths: list[Path] | None = None,
            base_env: dict[str, str] | None = None) -> dict[str, str]:
    """Environment for a golden-test or testbench process of one point: ``ASP_PARAMS``
    carries every effective value, and ``model/`` plus this package are importable."""
    env = dict(base_env if base_env is not None else os.environ)
    env[ENV] = json.dumps(values)
    paths = [*(str(p) for p in extra_paths or []), str(root / "model"), str(package_root())]
    if env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(paths)
    env.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    return env
