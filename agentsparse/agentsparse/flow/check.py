"""``asp check``: what this host can run for the study flow, and with which versions.

It only resolves binaries (site config first, then ``$PATH``) and reads version strings;
it never installs, patches or exercises hardware. Every binary is probed once.
"""

from __future__ import annotations

import argparse
import importlib
from pathlib import Path
from typing import Any

from agentsparse.hwtools._probe import probe
from agentsparse.hwtools.site import load_site, site_path

FLOW_TOOLS = {
    # step -> (binary, version args, version pattern); every binary a command launches
    "sim_rtl / lint S11": [("verilator", ["--version"], None),
                           ("cocotb-config", ["--version"], None), ("make", ["--version"], None)],
    "est_fpga (yosys estimate)": [("yosys", ["--version"], r"Yosys")],
    "synth_fpga / route_fpga": [("vivado", ["-version"], r"^vivado v")],
    "gls --synth vivado": [("xsim", ["--version"], r"Vivado Simulator")],
    "sim_c": [("g++", ["--version"], None)],
    "sim_c / hls / cosim (hls)": [("vitis_hls", ["-version"], r"Vitis HLS")],
    "asic (synth_asic / route_asic)": [("yosys_asic", ["--version"], r"Yosys"),
                                       ("sta", ["-version"], None),
                                       ("openroad", ["-version"], r"\S"),
                                       ("orfs_root", [], None)],
    "deploy build (link)": [("v++", ["--version"], r"v\+\+ v"),
                            ("xclbinutil", ["--version"], r"XRT Build Version")],
    "deploy run (card)": [("xbutil", ["--version"], r"Version")],
    "doc (design browser)": [("dot", ["-V"], r"graphviz")],
}


def _resolve(name: str) -> str | None:
    """Where the commands find ``name``: the site config or PATH, else the place the
    command derives it from (yosys for ASAP7 falls back to yosys; xsim beside Vivado; v++
    in the Vitis install of the settings script; xclbinutil beside xbutil)."""
    from agentsparse.hwtools.site import tool_path

    if name == "yosys_asic":
        return tool_path("yosys_asic") or tool_path("yosys")
    if name == "xsim":
        from agentsparse.verify.replay import xsim_bin

        return xsim_bin("xsim")
    if name == "dot":  # the design browser's layout engine (optional, agentsparse.browser)
        try:
            from agentsparse.browser.layout import dot_binary
        except ImportError:
            return None
        return dot_binary()
    found = tool_path(name)
    if found or name not in ("v++", "xclbinutil"):
        return found
    if name == "v++":
        from agentsparse.harness.memory_path.fpga.build import vendor_paths

        settings = vendor_paths().get("vitis_settings")
        cand = Path(settings).parent / "bin" / "v++" if settings else None
    else:
        xbutil = tool_path("xbutil")
        cand = Path(xbutil).parent / "xclbinutil" if xbutil else None
    return str(cand) if cand is not None and cand.exists() else None


def _probe(name: str, args: list[str], pattern: str | None) -> dict[str, Any]:
    if name == "orfs_root":  # a directory from the site config, not a binary
        root = load_site().get("orfs_root")
        ok = bool(root) and Path(str(root)).expanduser().is_dir()
        return {"ok": ok, "path": root, "version": None,
                **({} if ok or not root else {"error": f"{root} is not a directory"})}
    path = _resolve(name)
    if path is None:
        return {"ok": False, "path": None, "version": None}
    return probe(name, args, pattern=pattern, path=path)


def commands() -> dict[str, list[str] | None]:
    """For every subpackage the CLI knows (``agentsparse.cli.SUBPACKAGES``), the commands it
    adds (``harness: ['harness init|sim', 'deploy build|status|run']``), or ``None`` when the
    subpackage is not installed. Read from the parsers themselves, so it cannot drift."""
    from agentsparse import cli

    parser = argparse.ArgumentParser(prog="asp")
    sub = parser.add_subparsers(dest="command")
    out: dict[str, list[str] | None] = {}
    for name in cli.SUBPACKAGES:
        try:
            module = importlib.import_module(f"agentsparse.{name}.cli")
        except ModuleNotFoundError as exc:
            if exc.name in (f"agentsparse.{name}", f"agentsparse.{name}.cli"):
                out[name] = None
                continue
            raise
        before = {c: set(p._option_string_actions) for c, p in sub.choices.items()}
        module.register(sub)
        found = []
        for cmd in [c for c in sub.choices if c not in before]:
            inner = [a for a in sub.choices[cmd]._actions
                     if isinstance(a, argparse._SubParsersAction)]
            subs = "|".join(inner[0].choices) if inner else ""
            found.append(f"{cmd} {subs}".strip())
        for cmd, opts in before.items():  # options added to another package's command
            new = sorted(o for o in set(sub.choices[cmd]._option_string_actions) - opts
                         if o.startswith("--"))
            if new:
                found.append(f"{cmd} {new[0]}" + (" ..." if len(new) > 1 else ""))
        out[name] = found
    return out


def contracts_dir() -> Path | None:
    """The binding contracts (``docs/contracts``) of this agentsparse checkout, or None when
    the package was installed without them."""
    here = Path(__file__).resolve().parents[2] / "docs" / "contracts"
    return here if (here / "README.md").is_file() else None


def package_dir() -> Path:
    """The agentsparse checkout this ``asp`` imported (the directory above the package)."""
    return Path(__file__).resolve().parents[2]


def template_apart(template: str | None, package: Path) -> str:
    """Why the site's template may not be the one beside the framework this ``asp`` runs,
    or ``""`` (2026-11-29, a fresh user cloned framework and template side by side, while
    ``asp`` ran the site's checkout and its template with no warning)."""
    if not template:
        return ""
    t = Path(template).expanduser().resolve()
    if t.parent == package.parent:
        return ""
    beside = package.parent / "agentsparse-hw-template"
    return (f"the site's template ({t}) is not beside the framework this asp imported "
            f"({package})" + (f"; one is: {beside} (asp new --template {beside})"
                              if (beside / "template.toml").is_file() else ""))


def _template_beside(template: str | None) -> str | None:
    """The template checkout beside the framework that ``asp new`` uses when no site
    template is set (``flow.new.beside``), or None."""
    from .new import MANIFEST, beside

    return str(beside()) if not template and (beside() / MANIFEST).is_file() else None


def run() -> dict[str, Any]:
    from agentsparse.lint import tools as lint_tools

    steps: dict[str, Any] = {}
    for step, binaries in FLOW_TOOLS.items():
        steps[step] = {name: _probe(name, args, pat) for name, args, pat in binaries}
    site = load_site()
    return {
        "site_config": str(site_path()) if site_path() else None,
        "part": site.get("part"),
        "template": site.get("template"),
        "package": str(package_dir()),
        "template_apart": template_apart(site.get("template"), package_dir()),
        "template_beside": _template_beside(site.get("template")),
        "steps": steps,
        "formatter": lint_tools.verible_status(),  # S11 and the site's verible_format
        "contracts_dir": str(contracts_dir() or "") or None,
        "subpackages": commands(),
        "study_drift": _study_drift(),
        "framework": _quiet_site(_framework),
        "injector_python": _injector_python(),
        "depends": _depends(),
        "build_root": _build_root(),
    }


def _quiet_site(probe: Any) -> Any:
    """``probe()``, or None when the site's configuration stops it (its own line says why:
    ``build_root``)."""
    from agentsparse import study as study_mod

    try:
        return probe()
    except study_mod.SiteConfigError:
        return None


def _build_root() -> dict[str, str] | None:
    """The site's ``build_root`` (agentsparse.study.site_build_root), or its error; None
    when unset."""
    from agentsparse import study as study_mod

    try:
        p = study_mod.site_build_root()
    except study_mod.StudyError as exc:
        return {"error": str(exc)}
    return {"path": str(p)} if p is not None else None


def _depends() -> list[dict[str, str]] | None:
    """The study's pinned files of other studies (``flow.depends``); None outside a study
    or with none declared."""
    from agentsparse import study as study_mod

    from . import depends

    try:
        st = study_mod.load()
        deps = depends.declared(st.raw)
    except study_mod.StudyError:
        return None
    except depends.DependsError as exc:
        return [{"kind": "mismatch", "text": str(exc)}]
    return [{"kind": f.kind, "text": f.text} for f in depends.check(st.root, deps)] or None


def _injector_python() -> dict[str, Any]:
    """The interpreter golden tests that need the injector's environment run with
    (``asp regress``'s golden step; site ``injector_python`` / ``ASP_INJECTOR_PYTHON``)."""
    from .regress import injector_python

    exe = injector_python()
    return {"path": exe, "ok": bool(exe and Path(exe).is_file())}


def _framework() -> dict[str, Any] | None:
    """The study here against the framework: its pin (``[study] framework``) and the
    installed framework against its last passing regression (``flow.framework``); None
    outside a study."""
    from agentsparse import results
    from agentsparse import study as study_mod

    from . import framework

    try:
        st = study_mod.load()
    except study_mod.StudyError:
        return None
    try:
        rows = results.active(results.load(st.root))
    except (OSError, ValueError):
        rows = []
    return {"installed": framework.installed(), "pin": framework.pin_problem(st),
            "drift": framework.drift(st.root, rows)}


def _study_drift() -> list[str] | None:
    """What the study here differs from the package in (AGENTS.md, skills;
    ``agentsparse.guide.skills.drift``); None outside a study."""
    from agentsparse import study as study_mod

    try:
        root = study_mod.find_root()
    except study_mod.StudyError:
        return None
    from agentsparse.guide import skills

    return skills.drift(root)


def render(report: dict[str, Any]) -> str:
    lines = [f"agentsparse: {report.get('package') or '?'} (the checkout this asp imported)",
             f"site config: {report['site_config'] or 'none (PATH only)'}",
             f"part: {report['part'] or 'not set'}   template: "
             + (report['template'] or (f"{report['template_beside']} (beside the framework; "
                                       "no site 'template')" if report.get("template_beside")
                                       else "not set"))]
    if report.get("template_apart"):
        lines.append(f"WARNING {report['template_apart']}")
    for step, tools in report["steps"].items():
        for name, p in tools.items():
            if not p["ok"] and p.get("path"):  # on disk, but its version call failed
                state = f"BROKEN ({p.get('error') or 'version probe failed'}) at {p['path']}"
            else:
                state = p["version"] or ("found" if p["ok"] else "MISSING (step skipped)")
            lines.append(f"  {step:<34} {name:<14} {state}")
    fmt = report.get("formatter")
    if fmt is not None:
        state = (f"{fmt.get('version')} at {fmt.get('path')}" if fmt.get("ok")
                 else fmt.get("message") or "MISSING")
        lines.append(f"  {'formatter (lint rule S11)':<34} {'verible':<14} {state}")
    ip = report.get("injector_python")
    if ip is not None:
        lines.append("injector interpreter (golden tests needing torch): " + (
            ip["path"] if ip["ok"] else f"NOT FOUND at {ip['path']}" if ip["path"] else
            "not set: such tests are skipped (site.json injector_python or "
            "ASP_INJECTOR_PYTHON; a study may declare them in [golden] expected_skips)"))
    if "contracts_dir" in report:
        where = report["contracts_dir"] or "not found (installed without docs/)"
        lines.append(f"contracts: {where}  (binding: read every file before writing "
                     "hardware)")
    drift = report.get("study_drift")
    if drift is not None:
        lines.append("study vs package (AGENTS.md, skills): " + (
            "in step" if not drift else f"{len(drift)} difference(s); `asp skill sync` "
            "brings them in step"))
        lines += [f"  {d}" for d in drift]
    br = report.get("build_root")
    if br:
        lines.append("study builds: " + (f"under {br['path']} (site build_root)" if "path" in br
                                         else f"SITE CONFIG ERROR: {br['error']}"))
    deps = report.get("depends")
    if deps:  # study.toml [[depends]]: files of another study, pinned (flow.depends)
        lines.append("pinned files of other studies (asp depends check):")
        lines += [f"  {d['kind'].upper():9s} {d['text']}" for d in deps]
    fw = report.get("framework")
    if fw is not None:
        if fw.get("pin"):
            lines.append(f"framework PIN NOT MET: {fw['pin']}")
        d = fw.get("drift")
        if d and d.get("unknown"):
            from .framework import UNKNOWN

            lines.append(f"framework: {fw['installed']}: {UNKNOWN}; whether it changed since "
                         "the study's last passing regression cannot be said")
        elif d:
            from .framework import drift_lines

            lines.append("framework MOVED since the study's last passing regression: run "
                         f"asp regress --through {d['last']['through']} --no-record")
            lines += [f"  {ln}" for ln in drift_lines(d)]
        else:
            lines.append(f"framework: {fw['installed']} (the study's last passing regression "
                         "ran on it, or none passed yet)")
    lines.append("subpackages (commands they provide):")
    for name, cmds in report["subpackages"].items():
        what = ("NOT INSTALLED" if cmds is None else
                ", ".join(f"asp {c}" for c in cmds) if cmds else "options on other commands")
        lines.append(f"  {name:<16} {what}")
    lines += [f"next: {n}" for n in next_steps(report)]
    return "\n".join(lines)


def next_steps(report: dict[str, Any]) -> list[str]:
    """What a newcomer does next when the host is not set up (2026-11-28, a first-hour
    audit: a clean account saw a wall of MISSING, exit 0, and no pointer)."""
    out = []
    if not report.get("site_config"):
        out.append("no site config: write ~/.config/agentsparse/site.json (or point "
                   "$AGENTSPARSE_SITE at one) naming the tools, the FPGA part and the study "
                   "template: docs/site-setup.md")
    if not report.get("template") and not report.get("template_beside"):
        out.append("asp new needs the study template (agentsparse-hw-template) and finds "
                   "none beside the framework: put it there, or set 'template' in the site "
                   "config, or pass asp new --template DIR")
    missing = sorted({name for tools in report.get("steps", {}).values()
                      for name, p in tools.items() if not p.get("ok")})
    if missing:
        out.append(f"{len(missing)} tool(s) not found ({', '.join(missing)}): their steps are "
                   "skipped; Verilator, cocotb, yosys and verible come with the template's "
                   "hardware environment (its docs/INSTALL.md), the vendor tools from their "
                   "installers; name each in the site config's tools if it is not on PATH")
    return out
