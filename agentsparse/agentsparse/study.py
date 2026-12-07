"""The study description: ``study.toml`` and ``model/config.py`` (docs/contracts/study.md).

A study root is the directory holding ``study.toml``. Everything that needs to know the
study's name, visibility, flavor, top, target or harness reads it through ``load()``;
everything that needs a hardware parameter reads it through ``params()``, which applies
one-run overrides (``ASP_PARAMS`` or explicit ``overrides``) on top of ``config.PARAMS``
and, when ``spec.json`` exists, the parameters shared with the policy.
"""

from __future__ import annotations

import math
import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

STUDY_FILE = "study.toml"
VISIBILITIES = ("open", "private")
FLAVORS = ("rtl", "hls")
# [baseline] keys: the point (params, variant label) and, optionally, the metric a
# candidate is paired with the baseline at and the largest relative gap (dossier.match).
BASELINE_KEYS = frozenset({"params", "variant", "match", "tolerance"})

DEFAULTS: dict[str, dict[str, Any]] = {
    "study": {"visibility": "open", "flavor": "rtl", "package": ""},
    "target": {"clk_mhz": 300, "part": "site", "asic": "asap7"},
    "harness": {"name": "none", "baseline": "none"},
    "style": {"max_module_statements": 120, "waivers": []},
}


class StudyError(ValueError):
    """study.toml is missing, unreadable or invalid."""


@dataclass
class Study:
    root: Path
    name: str
    visibility: str
    flavor: str
    top: str
    package: str
    target: dict[str, Any]
    harness: dict[str, Any]
    style: dict[str, Any]
    seam: dict[str, Any] | None
    raw: dict[str, Any] = field(repr=False, default_factory=dict)
    # [baseline]: the baseline as a point of this same unit (``params``: the values that
    # make it the baseline; every other parameter is the candidate's), optional ``variant``
    baseline: dict[str, Any] = field(default_factory=dict)

    @property
    def baseline_params(self) -> dict[str, Any]:
        return dict(self.baseline.get("params") or {})

    @property
    def records_path(self) -> Path:
        return self.root / "results" / "records.jsonl"

    @property
    def build_dir(self) -> Path:
        """:func:`build_root` of this study."""
        return build_root(self.root)


BUILD_ENV = "ASP_BUILD_DIR"


SITE_BUILD_KEY = "build_root"  # site.json: the host's root for study build directories


def build_root(root: str | Path) -> Path:
    """Where the study's build outputs go (study.md, "Build directory"): ``[build] dir``
    of its study.toml (``~`` and ``$VAR`` expanded; relative to the study), else
    ``$ASP_BUILD_DIR/<study directory>-<8 hex of its path>`` (one directory per checkout,
    so two clones never share builds), else the same under the site file's ``build_root``
    (a host default: no host path in a tracked file, no variable to forget; a study found it,
    contract study.md since 2026-11-27), else ``<study>/build``. Every command that
    builds for a study (``build/<point>/...``) builds under this directory."""
    root = Path(root)
    try:
        raw = tomllib.loads((root / STUDY_FILE).read_text()).get("build")
    except (OSError, tomllib.TOMLDecodeError):
        raw = None
    if isinstance(raw, dict) and raw.get("dir"):
        d = Path(os.path.expandvars(str(raw["dir"]))).expanduser()
        return d if d.is_absolute() else root / d
    env = os.environ.get(BUILD_ENV, "").strip()
    base = Path(os.path.expandvars(env)).expanduser() if env else site_build_root()
    if base is not None:
        import hashlib

        where = root.resolve()
        tag = hashlib.sha256(str(where).encode()).hexdigest()[:8]
        return base / f"{where.name}-{tag}"
    return root / "build"


class SiteConfigError(StudyError):
    """The site file holds a value the tools cannot use (a ``build_root`` that is not an
    absolute path): ``asp`` says so in one line, exit 2, and ``asp check`` on its line."""


def site_build_root() -> Path | None:
    """The site file's ``build_root``, ``~`` and ``$VAR`` expanded (None when unset).
    Raises :class:`StudyError` when it is not an absolute path once expanded (a relative
    value would land beside whatever directory a command runs in; a variable the
    environment lacks stays literal): a site-configuration error, said so."""
    raw = _site_build_root()
    if not raw:
        return None
    p = Path(os.path.expandvars(raw)).expanduser()
    if "$" in str(p) or not p.is_absolute():
        raise SiteConfigError(f"site.json {SITE_BUILD_KEY} = {raw!r} is not an absolute path "
                         f"once ~ and $VAR are expanded (got {str(p)!r}): give an absolute "
                         "directory, or set the variable it names (docs/site-setup.md)")
    return p


NO_SITE_BUILD_ENV = "ASP_NO_SITE_BUILD_ROOT"  # "1": ignore the site's build_root (a suite)


def _site_build_root() -> str:
    """The site file's ``build_root`` (``""`` when unset or unreadable, or with
    ``ASP_NO_SITE_BUILD_ROOT=1``: the package's test suite builds its studies in place)."""
    if os.environ.get(NO_SITE_BUILD_ENV) == "1":
        return ""
    try:
        from agentsparse.hwtools.site import load_site

        return str(load_site().get(SITE_BUILD_KEY) or "").strip()
    except Exception:  # noqa: BLE001 - an unreadable site file is reported by asp check
        return ""


def find_root(start: str | Path | None = None) -> Path:
    """The nearest directory at or above ``start`` that holds a study.toml."""
    here = Path(start or Path.cwd()).resolve()
    for cand in (here, *here.parents):
        if (cand / STUDY_FILE).is_file():
            return cand
    raise StudyError(f"no {STUDY_FILE} at or above {here}")


def load(start: str | Path | None = None) -> Study:
    root = find_root(start)
    try:
        raw = tomllib.loads((root / STUDY_FILE).read_text())
    except tomllib.TOMLDecodeError as exc:
        raise StudyError(f"{root / STUDY_FILE}: {exc}") from exc
    merged = {k: {**v, **raw.get(k, {})} for k, v in DEFAULTS.items()}
    st = merged["study"]
    problems = []
    for key in ("name", "top"):
        if not st.get(key):
            problems.append(f"[study] {key} is required")
    if st["visibility"] not in VISIBILITIES:
        problems.append(f"[study] visibility must be one of {VISIBILITIES}")
    if st["flavor"] not in FLAVORS:
        problems.append(f"[study] flavor must be one of {FLAVORS}")
    base = raw.get("baseline", {})
    if not isinstance(base, dict) or not isinstance(base.get("params", {}), dict):
        problems.append("[baseline] must be a table with params = {NAME = VALUE, ...}")
    elif set(base) - BASELINE_KEYS:
        extra = sorted(set(base) - BASELINE_KEYS)
        problems.append(f"[baseline] takes {', '.join(sorted(BASELINE_KEYS))}, not {extra}")
    elif "match" in base and not isinstance(base["match"], str):
        problems.append("[baseline] match must name a metric (a string)")
    elif "tolerance" in base and (isinstance(base["tolerance"], bool) or not isinstance(
            base["tolerance"], int | float) or base["tolerance"] < 0):
        problems.append("[baseline] tolerance must be a number >= 0 (a relative gap)")
    if "io_delay_ns" in merged["target"] and io_delay_of(merged["target"]) is None:
        problems.append("[target] io_delay_ns must be [IN, OUT]: two finite delays in ns >= 0 "
                        "(inputs IN ns after the clock edge, outputs needed OUT ns before it)")
    if problems:
        raise StudyError(f"{root / STUDY_FILE}: " + "; ".join(problems))
    return Study(
        root=root,
        name=st["name"],
        visibility=st["visibility"],
        flavor=st["flavor"],
        top=st["top"],
        package=str(st.get("package", "")),
        target=merged["target"],
        harness=merged["harness"],
        style=merged["style"],
        seam=raw.get("seam"),
        raw=raw,
        baseline=dict(base) if isinstance(base, dict) else {},
    )


def io_delay_of(target: dict[str, Any]) -> tuple[float, float] | None:
    """``[target] io_delay_ns = [IN, OUT]`` (study.md): the study's default delays for its
    timed ports, as two floats; None when absent or not two finite numbers >= 0 (``load``
    refuses the latter)."""
    raw = target.get("io_delay_ns")
    if not isinstance(raw, list) or len(raw) != 2 or any(
            isinstance(v, bool) or not isinstance(v, int | float) or not math.isfinite(v)
            or v < 0 for v in raw):
        return None  # nan and inf are refused too (nan < 0 is false)
    return float(raw[0]), float(raw[1])


def parse_sets(pairs: list[str] | None) -> dict[str, Any]:
    """``["K=32", "MODE=fast"]`` -> ``{"K": 32, "MODE": "fast"}`` (ints where they parse)."""
    out: dict[str, Any] = {}
    for pair in pairs or []:
        if "=" not in pair:
            raise StudyError(f"--set expects NAME=VALUE, got {pair!r}")
        key, value = pair.split("=", 1)
        try:
            out[key] = int(value, 0)
        except ValueError:
            out[key] = value
    return out


def params(root: str | Path, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Effective parameters: config.PARAMS, then spec.json ``params``, then ``ASP_PARAMS``,
    then ``overrides``, then values from ``config.derive`` for names not set explicitly.
    An override of a name config.py does not define is an error."""
    from .flow import params as flow_params

    try:
        return flow_params.effective(Path(root), overrides)
    except flow_params.ParamError as exc:
        raise StudyError(str(exc)) from exc
