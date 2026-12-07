"""What the ASIC flows synthesize: sources, top, include path, clock port, parameters.

A ``Design`` comes either from a study (``from_study``: ``hw/rtl/*.sv`` and
``hw/rtl/gen``, parameters from ``model/config.py`` with one-run overrides written into
a private header under ``build/``) or from explicit sources (``explicit``), which is how
projects that predate the study layout are run.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agentsparse.study import build_root

from .. import study as study_mod

HEADER = "params.svh"
HARNESS_LIB = Path(__file__).resolve().parent.parent / "harness" / "lib" / "rtl"  # for tests


@dataclass
class Design:
    sources: list[Path]
    top: str
    include_dirs: list[Path] = field(default_factory=list)
    clk_port: str = "clk"
    params: dict[str, Any] = field(default_factory=dict)
    unit: str = ""
    study_name: str = ""
    visibility: str = "open"
    harness: str = "none"
    variant: str = ""
    role: str = "candidate"
    root: Path | None = None  # study root, when there is one
    point: str = "default"
    # A baseline declared as a point of this unit (study.toml [baseline] params) is built
    # at its own parameters (``params``) but recorded with the candidate point's
    # (``record_params``), so vs_baseline pairs the two; ``record_note`` says so.
    record_params: dict[str, Any] | None = None
    record_note: str = ""

    def __post_init__(self) -> None:
        self.sources = [Path(s).resolve() for s in self.sources]
        self.include_dirs = [Path(d).resolve() for d in self.include_dirs]
        self.unit = self.unit or self.top
        self.study_name = self.study_name or self.unit

    def missing(self) -> list[str]:
        return [str(s) for s in self.sources if not s.is_file()]


def explicit(
    sources: list[str | Path],
    top: str,
    *,
    include_dirs: list[str | Path] | None = None,
    clk_port: str = "clk",
    params: dict[str, Any] | None = None,
    point: str = "default",
    **meta: Any,
) -> Design:
    """A design given by its files, for projects without a study.toml.

    Without ``params``, the integer ``define``s of a ``params.svh`` in the include
    directories become the record's parameters, so sweep points stay distinguishable.
    """
    if params is None:
        params = header_params(include_dirs or [])
    return Design(sources=list(sources), top=top, include_dirs=list(include_dirs or []),
                  clk_port=clk_port, params=dict(params or {}), point=point, **meta)


def header_params(include_dirs: list[str | Path]) -> dict[str, Any]:
    """Integer macros of the first ``params.svh`` found in ``include_dirs``."""
    for d in include_dirs:
        header = Path(d) / HEADER
        if header.is_file():
            found = re.findall(r"^`define\s+(\w+)\s+(-?\d+)\s*$", header.read_text(), re.M)
            return {name: int(value) for name, value in found}
    return {}


def from_study(start: str | Path | None = None, overrides: dict[str, Any] | None = None,
               *, clk_port: str = "clk") -> Design:
    """The rtl-flavor design of the study at or above ``start``, at the point ``asp
    regress`` would build: parameters from ``flow.params.effective`` and, for an
    overridden point, the header rendered into ``build/<point>/gen/`` (the committed one
    is never touched)."""
    from ..flow import hls as flow_hls
    from ..flow import params as flow_params

    st = study_mod.load(start)
    if st.flavor != "rtl" and not flow_hls.has_rtl_view(st.root):
        raise study_mod.StudyError(
            f"{st.root}: asic flows read hw/rtl sources; for flavor {st.flavor!r} pass the "
            "emitted RTL explicitly (asic.design.explicit / asp asic --sources)")
    rtl = st.root / "hw" / "rtl"
    # hls: the wrapper and the default point's generated RTL (flow.hls.rtl_sources)
    sources = (flow_hls.rtl_sources(st.root) if st.flavor == "hls" and not overrides
               else sorted(rtl.glob("*.sv")))
    if st.flavor == "hls" and overrides:
        raise study_mod.StudyError("asic flows of an hls study run at the default point "
                                   "(its generated RTL is in build/default/hls/rtl)")
    if not sources:
        raise study_mod.StudyError(f"no SystemVerilog sources under {rtl}")
    overrides = dict(overrides or {})
    try:
        values = flow_params.effective(st.root, overrides)
    except flow_params.ParamError as exc:
        raise study_mod.StudyError(str(exc)) from exc
    point = flow_params.point_name(overrides)
    committed = st.root / flow_params.HEADER["rtl"].parent
    includes = [committed]
    if overrides:
        # The point's header first, then the committed gen directory, which can hold
        # other headers the sources include (a harness's parameter header, say): only
        # params.svh is shadowed.
        private = build_root(st.root) / point / "gen"
        flow_params.write_header(private / HEADER,
                                 flow_params.render("rtl", values, point=point))
        try:  # the harness header of the same point (st_params.svh), as asp regress does
            flow_params.harness_mirror(st.root, flow_params.base(st.root), values, private)
        except flow_params.ParamError as exc:
            raise study_mod.StudyError(str(exc)) from exc
        includes = [private, committed]
    origin = flow_hls.record_tools(flow_hls.read_manifest(build_root(st.root) / "default")) \
        if st.flavor == "hls" else {}
    return Design(sources=sources, top=st.top, include_dirs=includes, clk_port=clk_port,
                  params=values, study_name=st.name, visibility=st.visibility,
                  harness=st.harness.get("name", "none"), root=st.root, point=point,
                  record_note=f"RTL {origin['rtl_origin']}; directives sha256 "
                  f"{origin['hls_directives_sha256']}" if origin else "")


def baseline_point(start: str | Path | None, overrides: dict[str, Any] | None,
                   *, clk_port: str = "clk") -> Design | None:
    """The design ``--role baseline`` builds when ``study.toml [baseline] params`` declares
    the baseline as a point of this unit, as ``asp regress --role baseline`` does: built
    at the baseline's values (``flow.params.baseline_overrides``), recorded with the
    candidate point's parameters. None when the study declares no such point."""
    from ..flow import params as flow_params

    st = study_mod.load(start)
    bparams = st.baseline_params
    if not bparams:
        return None
    overrides = dict(overrides or {})
    try:
        candidate = flow_params.effective(st.root, overrides)
        run_at = flow_params.baseline_overrides(overrides, bparams, candidate)
    except flow_params.ParamError as exc:
        raise study_mod.StudyError(str(exc)) from exc
    d = from_study(start, run_at, clk_port=clk_port)
    d.record_params = candidate
    d.record_note = ("baseline: this unit at "
                     + ", ".join(f"{k}={v}" for k, v in bparams.items())
                     + f" (study.toml [baseline]), built at {d.point}; recorded with the "
                     "candidate point's parameters")
    d.variant = str(st.baseline.get("variant") or "")
    return d


def with_library(design: Design) -> Design:
    """Add the harness-library sources (``asp_ram_sdp``, ``asp_fifo``) the design
    instantiates but does not list (``agentsparse.harness.lib.with_library``: comments
    ignored, nested library use followed)."""
    from ..harness import lib as harness_lib

    design.sources = [Path(p).resolve() for p in harness_lib.with_library(design.sources)]
    return design


def source_info(path: Path | None) -> dict[str, Any]:
    """``{"commit", "dirty", "package"}`` for the checkout holding ``path``, by the rule of
    ``agentsparse.results.source``: tracked files only, the records file excluded (an
    untracked build directory or the records just appended must not mark a run dirty)."""
    from ..results import source

    if path is None:
        return source(Path.cwd())
    where = path if path.is_dir() else path.parent
    return source(where)


def elaborate_vendored(design: Design, out_dir: Path) -> str:
    """When the design holds a vendored library cell (``harness.lib.is_vendored``), swap
    its sources for one plain-Verilog file elaborated through slang by the site yosys
    (``hwtools.synth.slang_elaborate``), so the ASIC yosys, which has no ``read_slang``
    and whose own parser rejects the PULP cells, reads it. The memories the ASIC flow
    swaps for macros or stubs (``asp_ram_sdp``, ``asp_fifo``) stay instances and keep
    their own sources. Returns a note ("" when nothing was done); raises RuntimeError
    when slang fails. The RTL simulation of the design (activity) keeps the originals."""
    from ..harness import lib as harness_lib
    from ..hwtools import synth as hw_synth
    from . import memory

    if not any(harness_lib.is_vendored(s) for s in design.sources):
        return ""
    keep_mods = (memory.RAM_MODULE, memory.FIFO_MODULE)
    keep = [s for s in design.sources if any(memory.defines(s, m) for m in keep_mods)]
    out = Path(out_dir) / f"{design.top}_elaborated.v"
    r = hw_synth.slang_elaborate(design.sources, design.top, out, design.include_dirs,
                                 blackbox=[m for m in keep_mods
                                           if any(memory.defines(s, m) for s in keep)])
    if not r["ok"]:
        raise RuntimeError(f"slang elaboration of {design.top} failed:\n{r['log_tail']}")
    design.sources = [Path(r["path"]).resolve(), *keep]
    return ("vendored library cells read through slang (site yosys) and elaborated to "
            "plain Verilog before synthesis")
