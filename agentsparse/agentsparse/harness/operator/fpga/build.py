"""Bitstream build of the operator kernel: package (.xo, about a minute) and link for the
site card (v++, 45 to 90 minutes, detached). The link, its status and the achieved clock
are the memory-path harness's (``memory_path.fpga.build``: ``start_link``, ``status``),
used as they are; what differs is the kernel: three AXI4 masters, each bound by the link
configuration to the HBM range of :data:`config.PARAMS` ``HBM_RANGE``.

    python -m agentsparse.harness.operator.fpga.build --build-dir B prepare|package|link|status \\
        [--units op_passthrough op_dense_small] [--src extra.sv ...] [--include DIR ...]

Pitfalls encoded (beyond the memory-path ones):
- every master needs its own ``sp=`` line, or the link succeeds and that master reaches no
  memory; one range for all three so any card tensor can be any operand (the platform's
  HBM switch routes each request to the pseudo-channel holding its address);
- the synthetic kernel arguments that carry the ``sp=`` binding sit at 0x800 and up,
  outside the shell's register map, so a stray host write there is dropped;
- buffers are allocated by memory index (``host/memory.py`` reads the xclbin's memory
  topology), because ``xrtKernelArgGroupId`` does not work on a user-managed kernel.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

from agentsparse.harness.memory_path.fpga import build as mp_build

from .. import kernel
from .. import memory_plan as mplan

ARGS = (("in_mem", "m_axi_in", 0x800), ("res_mem", "m_axi_res", 0x808),
        ("out_mem", "m_axi_out", 0x810))


ARGS_WIDE = 0xC00  # more than 16 engines: their banks fill 0x400..0xBFF, arguments above


def engine_args(spec: Any) -> tuple[tuple[str, str, int], ...]:
    """The kernel arguments of an engine array's masters (``e<k>_mem`` on ``m_axi_e<k>``),
    after the shell's three: offsets 0x818 + 8k, still outside the register map (more
    than 16 engines: 0xC18 + 8k, :func:`kernel_args`)."""
    if spec is None:
        return ()
    first = 0x818 if spec.n <= 16 else ARGS_WIDE + 0x18
    return tuple((f"e{k}_mem", f"m_axi_e{k}", first + 8 * k) for k in range(spec.n))


def kernel_args(spec: Any) -> tuple[tuple[str, str, int], ...]:
    """Every master's kernel argument: the shell's three (:data:`ARGS`; above the engine
    banks when more than 16 engines need 0x400..0xBFF), then the engines'."""
    shell = ARGS if spec is None or spec.n <= 16 else tuple(
        (a, port, off - 0x800 + ARGS_WIDE) for a, port, off in ARGS)
    return shell + engine_args(spec)


def kernel_xml(name: str, p: dict[str, Any], args: tuple[tuple[str, str, int], ...] = ARGS
               ) -> str:
    ports = "\n".join(
        f'      <port name="{port}" mode="master" range="0xFFFFFFFFFFFFFFFF" '
        f'dataWidth="{p["BEAT_W"]}" portType="addressable" base="0x0"/>' for _, port, _ in args)
    args = "\n".join(
        f'      <arg name="{arg}" addressQualifier="1" id="{k}" port="{port}" size="0x8" '
        f'offset="{off:#x}" hostOffset="0x0" hostSize="0x8" type="ulong*"/>'
        for k, (arg, port, off) in enumerate(args))
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<root versionMajor="1" versionMinor="6">
  <kernel name="{name}" language="ip" vlnv="agentsparse.org:harness:{name}:1.0"
          attributes="" preferredWorkGroupSizeMultiple="0" workGroupSize="1"
          interrupt="false" hwControlProtocol="user_managed">
    <ports>
      <port name="s_axi_control" mode="slave" range="0x1000" dataWidth="32"
            portType="addressable" base="0x0"/>
{ports}
      <port name="ap_clk" mode="slave" dataWidth="1" portType="clock"/>
      <port name="ap_rst_n" mode="slave" dataWidth="1" portType="reset"/>
    </ports>
    <args>
{args}
    </args>
  </kernel>
</root>
"""


def _defines(text: str) -> dict[str, str]:
    # [ \t], not \s: \s+ crossed the newline after a bare guard (`define PARAMS_SVH), took
    # the next line as its value and hid that macro from the comparison
    return dict(re.findall(r"^[ \t]*`define[ \t]+(\w+)[ \t]+(.*?)[ \t]*$", text, re.M))


def merge_headers(build: Path, first: Path, include_dirs: list[str | Path],
                  sources: list[str | Path] = ()) -> list[str]:
    """The extra include directories as one directory of copies, leaving out any header
    whose name an earlier directory already has (a unit package carries its own copy of
    ``mp_params.svh``; the packager adds every header of every include directory, and two
    files of one name in the project would shadow each other unpredictably). The shell's
    header wins; a shadowed copy may differ only in macros no source uses, or the build
    stops (a stale copy of a header the unit reads is a wrong build)."""
    if not include_dirs:
        return []
    used = "".join(Path(x).read_text(errors="replace") for x in sources)
    out = build / "gen_units"
    out.mkdir(exist_ok=True)
    seen = {h.name: h for h in Path(first).glob("*.svh")}
    for inc in include_dirs:
        for h in sorted(Path(inc).glob("*.svh")) + sorted(Path(inc).glob("*.vh")):
            if h.name in seen:
                a, b = _defines(h.read_text()), _defines(seen[h.name].read_text())
                diff = sorted(k for k in a.keys() | b.keys() if a.get(k) != b.get(k))
                bad = [k for k in diff if f"`{k}" in used]
                if bad:
                    raise ValueError(f"{h} differs from {seen[h.name]} in {bad}, which the "
                                     "sources use: regenerate the unit's copy")
                continue
            (out / h.name).write_text(h.read_text())
            seen[h.name] = h
    return [str(out)]


LINK_OPTIONS = ("strategy", "slr", "profile", "ila", "phys_opt", "memory")


def check_link_options(opts: dict[str, Any] | None) -> dict[str, Any]:
    """Link options (``asp deploy build``), checked: ``strategy`` (a Vivado implementation
    strategy name), ``slr`` (``SLR0``..``SLR2``: the compute unit's placement), ``profile``
    (AXI performance monitors on every master), ``ila`` (a system ILA on the kernel's
    interfaces, inserted at link time: no ``mark_debug`` in the RTL), ``phys_opt``
    (post-route physical optimisation)."""
    opts = {k: v for k, v in (opts or {}).items() if v not in (None, False, "")}
    bad = sorted(set(opts) - set(LINK_OPTIONS))
    if bad:
        raise ValueError(f"unknown link options {bad} (known: {list(LINK_OPTIONS)})")
    if "slr" in opts and opts["slr"] not in ("SLR0", "SLR1", "SLR2"):
        raise ValueError(f"slr {opts['slr']!r}: SLR0, SLR1 or SLR2 (U280)")
    if "strategy" in opts and not re.fullmatch(r"[A-Za-z0-9_]+", str(opts["strategy"])):
        raise ValueError(f"strategy {opts['strategy']!r}: a Vivado strategy name")
    if "memory" in opts:  # the shell's masters bound away from HBM_RANGE (memory_plan.py)
        bad = sorted(set(opts["memory"]) - set(mplan.SHELL_PORTS))
        if bad:
            raise ValueError(f"memory: {bad} are not shell masters {mplan.SHELL_PORTS} "
                             "(an engine's channel is its pcs entry)")
        for mem in opts["memory"].values():
            mplan.parse(mem)
    return opts


def link_cfg(name: str, p: dict[str, Any], spec: Any = None,
             options: dict[str, Any] | None = None) -> str:
    """``sp=`` per master: the shell's three on ``HBM_RANGE``; an engine array's master k
    on its own pseudo-channel alone (``spec.pcs[k]``: no switch crossing, no sharing), or
    the DDR bank it names; ``options["memory"]`` binds a shell master elsewhere
    (``memory_plan.py``, checked there).
    ``options`` (:func:`check_link_options`) add their sections; none: as before."""
    opts = check_link_options(options)
    plan = mplan.plan(spec, opts.get("memory"), p)
    sp = "\n".join(f"sp={name}_1.{arg}:{plan.binding(port[6:])}" for arg, port, _ in ARGS)
    if spec is not None:
        sp += "".join(f"\nsp={name}_1.{arg}:{plan.binding(f'e{k}')}"
                      for k, (arg, _, _) in enumerate(engine_args(spec)))
    cu = f"{name}_1"
    extra = ""
    if "slr" in opts:
        sp += f"\nslr={cu}:{opts['slr']}"
    props = []
    if "strategy" in opts:
        props.append(f"prop=run.impl_1.STRATEGY={opts['strategy']}")
    if opts.get("phys_opt"):
        props.append("prop=run.impl_1.STEPS.PHYS_OPT_DESIGN.IS_ENABLED=true")
    if props:
        extra += "\n[vivado]\n" + "\n".join(props) + "\n"
    if opts.get("profile"):  # AXI monitors on every master; read with xrt.ini device_counters
        extra += "\n[profile]\ndata=all:all:all\n"
    if opts.get("ila"):
        extra += f"\n[debug]\nchipscope={cu}\n"
    return (f"# v++ link configuration for {name} (generated).\n[connectivity]\n{sp}\n\n"
            f"[advanced]\nparam=general.maxThreads={mp_build.MAX_LINK_THREADS}\n{extra}")


def prepare(build_dir: str | Path, *, units: list[str], name: str = kernel.NAME,
            extra_sources: list[str | Path] = (), include_dirs: list[str | Path] = (),
            overrides: dict[str, Any] | None = None, clk_mhz: int | None = None,
            soft_reset: bool = False, study_units: dict[str, Any] | None = None,
            engines: dict[str, Any] | None = None,
            link_options: dict[str, Any] | None = None,
            sequencer: bool = False, unit_values: dict[str, dict[str, Any]] | None = None,
            study_params: dict[str, Any] | None = None) -> dict[str, Any]:
    """Write the kernel's sources, headers, kernel.xml, link.cfg and ``build.json``.
    ``soft_reset`` adds ``op_soft_reset`` (recorded as ``"soft_reset": true``; without it
    the generated files are those of every earlier bitstream). ``study_units`` (unit name
    -> ``units.registration(unit)``) records where each study unit came from, so a
    runtime in another process (the injector's) finds it by name. ``engines``
    (opt-in, ``kernel.write_build``): an engine array, its masters in kernel.xml and
    link.cfg, recorded as ``"engines"``; absent, every file is as before.
    ``unit_values`` (unit -> its build parameters at the point packaged) replace a unit's
    defaults in ``unit_params``; ``study_params`` (the study parameters the build was asked
    for) are kept as ``study_params`` with the point's name (``point``)."""
    if sequencer and not soft_reset:  # ABORT ends a running call by SOFT_RESET
        raise ValueError("a kernel with the sequencer needs soft_reset (op_soft_reset): "
                         "without it ABORT cannot end a running call")
    build = Path(build_dir).resolve()
    build.mkdir(parents=True, exist_ok=True)
    lopts = check_link_options(link_options)
    if engines and lopts.get("memory"):  # engines keep off what the shell's masters reach
        p0 = kernel.config.params(overrides)
        shell = sorted({c for port in mplan.SHELL_PORTS for c in mplan.parse(
            lopts["memory"].get(port, mplan.default_shell(p0)))})
        engines = {u: ({"n": h} if isinstance(h, int) else dict(h)) | {"shell": shell}
                   for u, h in engines.items()}
    gen = kernel.write_build(build, units, overrides, name=name, extra_sources=extra_sources,
                             soft_reset=soft_reset, engines=engines, sequencer=sequencer)
    p = gen["params"]
    spec = gen.get("engines")
    args = kernel_args(spec)
    for src in gen["sources"]:
        if not Path(src).is_file():
            raise FileNotFoundError(src)
    (build / "sources.txt").write_text("\n".join(str(s) for s in gen["sources"]) + "\n")
    (build / "kernel.xml").write_text(kernel_xml(name, p, args))
    (build / "link.cfg").write_text(link_cfg(name, p, spec, lopts))
    from .. import units as op_units

    fixed = {}
    for u in units:
        try:
            ou = op_units.get(u)
        except KeyError:
            continue
        if ou.build_keys:
            at = (unit_values or {}).get(u) or {}
            fixed[u] = {k: at.get(k, ou.param_defaults[k]) for k in ou.build_keys}
    prep = {"build_dir": str(build), "name": name, "units": list(units), "params": p,
            "unit_params": fixed,
            "harness": "operator", "clk_mhz": clk_mhz or p["CLK_MHZ"],
            "sources": [str(s) for s in gen["sources"]],
            # the vendored cells' include roots are added when the IP is staged
            # (memory_path.fpga.build.include_roots), for every harness kernel
            "include_dir": ",".join([str(gen["include_dir"]),
                                     *merge_headers(build, gen["include_dir"], include_dirs,
                                                    gen["sources"])]),
            "xo": str(build / f"{name}.xo"), "xclbin": str(build / f"{name}.xclbin"),
            "args": [{"name": a, "port": port, "offset": off} for a, port, off in args]}
    if spec is not None:
        prep["engines"] = spec.to_json()
    if lopts:
        prep["link_options"] = lopts
    if lopts.get("memory"):  # the runtime places operands on what each master reaches
        prep["memory"] = dict(lopts["memory"])
    if lopts.get("memory") or spec is not None:  # checked once more, as linked
        plan = mplan.plan(spec, lopts.get("memory"), p)
        prep["memory_capacity"] = {port: sum(mplan.capacity(c) for c in plan.channels(port))
                                   for port in plan.mem}
    if soft_reset:
        prep["soft_reset"] = True
    if sequencer:
        prep["sequencer"] = gen["sequencer"]
    if study_units:
        prep["study_units"] = study_units
    if study_params:
        from agentsparse.flow.params import point_name

        prep["study_params"] = dict(study_params)
        prep["point"] = point_name(study_params)
    prep.update(provenance(prep, study_units))
    (build / "build.json").write_text(json.dumps(prep, indent=1, default=list))
    return prep


FRAMEWORK_DIR = Path(__file__).resolve().parents[4]  # the agentsparse checkout's directory


def _git(root: Path, *, here_only: bool = False) -> dict[str, Any] | None:
    """``{"commit", "dirty"}`` of the git checkout holding ``root`` (None outside one);
    ``here_only``: dirty by the files under ``root`` alone (the framework in a repository
    that also holds the template and the injector: an edit there is not the framework's)."""
    from agentsparse.hwtools import launch

    head = launch.git(["-C", str(root), "rev-parse", "HEAD"], timeout=30)
    if not head.ok:
        return None
    st = launch.git(["-C", str(root), "status", "--porcelain", "--untracked-files=no",
                     *(["--", "."] if here_only else [])], timeout=60)
    return {"commit": head.stdout.strip(), "dirty": bool(st.ok and st.stdout.strip())}


def provenance(prep: dict[str, Any], study_units: dict[str, Any] | None) -> dict[str, Any]:
    """What identifies a build in ``build.json`` (readers of older files find none of
    these keys): ``build_id`` (kernel name, UTC time, a digest of the sources),
    ``requested_mhz`` (``clk_mhz`` keeps that meaning), the package's checkout
    (``agentsparse``: commit, dirty) and each study's (``studies``: root -> commit,
    dirty). The achieved clock is the bitstream's (:func:`status` reads it)."""
    import hashlib
    import time

    h = hashlib.sha256()
    for src in prep["sources"]:
        h.update(Path(src).read_bytes())
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    out: dict[str, Any] = {"build_id": f"{prep['name']}-{stamp}-{h.hexdigest()[:10]}",
                           "requested_mhz": prep["clk_mhz"]}
    # not a git checkout (a downloaded archive): the commit cannot be determined, said
    # as null rather than by a missing key
    out["agentsparse"] = _git(FRAMEWORK_DIR, here_only=True) or {"commit": None,
                                                                  "dirty": None}
    roots = sorted({str(r["study"]) for r in (study_units or {}).values()
                    if isinstance(r, dict) and r.get("study")})
    studies = {r: g for r in roots if (g := _git(Path(r))) is not None}
    if studies:
        out["studies"] = studies
    return out


def package_xo(prep: dict[str, Any], timeout: int = 1800) -> dict[str, Any]:
    """Vivado packages the kernel through the memory-path build's script (one
    ``package_kernel.tcl`` for every harness kernel), with the operator's three masters;
    the .xo is checked."""
    masters = tuple(a["port"] for a in prep["args"])  # the shell's three, then engines'
    return mp_build.package_xo(prep, timeout, masters=masters,
                               description="operator harness kernel")


def start_link(prep: dict[str, Any], detach: bool = True) -> dict[str, Any]:
    return mp_build.start_link(prep, detach=detach)


def status(build_dir: str | Path) -> dict[str, Any]:
    """The link's state (``memory_path.fpga.build.status``), with the achieved clock read
    from the bitstream (``.xclbin.info``) once the link is done. Nothing is written: a
    query or a card run never changes a build directory;
    ``build.json`` keeps what the build wrote (``requested_mhz``)."""
    return mp_build.status(build_dir)


def main(argv: list[str] | None = None) -> int:
    from ..build_options import add_build_options, build_options

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("step", choices=("prepare", "package", "link", "status"))
    ap.add_argument("--build-dir", required=True)
    ap.add_argument("--units", nargs="+", default=list(kernel.BUILTIN_UNITS))
    ap.add_argument("--src", nargs="*", default=[], help="extra unit sources")
    ap.add_argument("--include", nargs="*", default=[], help="extra include directories")
    ap.add_argument("--soft-reset", action="store_true", help="add op_soft_reset")
    ap.add_argument("--wait", action="store_true", help="link in the foreground")
    add_build_options(ap)  # --engines, --bind, link options (as asp deploy build)
    args = ap.parse_args(argv)
    if args.step == "status":
        print(json.dumps(status(args.build_dir), indent=1))
        return 0
    from .. import units as op_units

    srcs, incs = list(args.src), list(args.include)
    for name in args.units:  # a registered unit package brings its sources and headers
        if name not in kernel.BUILTIN_UNITS:
            u = op_units.get(name)
            srcs += [str(x) for x in u.sources if str(x) not in srcs]
            incs += [str(x) for x in u.include_dirs if str(x) not in incs]
    engines, lopts = build_options(args)
    prep = prepare(args.build_dir, units=args.units, extra_sources=srcs, include_dirs=incs,
                   soft_reset=args.soft_reset, engines=engines, link_options=lopts,
                   sequencer=bool(getattr(args, "sequencer", False)))
    if args.step == "prepare":
        print(json.dumps({k: prep[k] for k in ("build_dir", "units", "xo")}))
        print(Path(prep["build_dir"], "link.cfg").read_text())
        return 0
    res = package_xo(prep)
    print(json.dumps(res, indent=1, default=str))
    if not res.get("ok"):
        return 1
    if args.step == "link" and not args.package_only:
        print(json.dumps(start_link(prep, detach=not args.wait), indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
