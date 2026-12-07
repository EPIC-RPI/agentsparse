"""What a finished v++ link keeps for later readings: the routed checkpoint and the
reports, and nothing else of its temporary directory.

v++ deletes its temporary directory (``--temp_dir``, ``_x``) after a successful link
unless it runs with ``--save-temps``, and with it keeps everything: about 1 GB for the
U280 operator kernel (an engine study's link: ``_x`` 956 MB, of which the routed checkpoint
``level0_wrapper_routed.dcp`` 230 MB and the reports a few MB). The readings that come
later need only part of it:

- ``asp fit link`` / ``asp synth explain --from-link``: the routed checkpoint, the
  ``runme.log`` beside it (the placer's and router's congestion) and the timing reports;
- the kernel's instance names: ``_x/link/int/xclbin_orig.xml``;
- ``asp deploy status``: the routed timing summary.

:func:`prune` keeps exactly those (:data:`KEEP`, at their paths, so every reader finds
them where v++ put them) and deletes the rest of ``<build>/_x``; it writes
``_x/KEPT.txt`` (what was kept, what was deleted, the bytes of each). A failed link is
never pruned: everything is evidence then. ``asp deploy build`` runs it at the end of its
link script (``ASP_LINK_KEEP=all`` when the link script is written keeps everything), and
``asp slots run --keep-link DIR -- v++ --link ...`` after an outside link
(:func:`with_save_temps` adds ``--save-temps`` to a ``v++ --link`` command line; a
script must pass it itself).

    python -m agentsparse.hwtools.linkkeep BUILD_DIR [--dry-run]
"""

from __future__ import annotations

import datetime as _dt
import fnmatch
import os
import sys
from pathlib import Path
from typing import Any

TEMP = "_x"
IMPL = "link/vivado/vpl/prj/prj.runs/impl_1"
#: (directory under ``_x``, file patterns kept there); everything else under ``_x`` goes
KEEP: tuple[tuple[str, tuple[str, ...]], ...] = (
    (IMPL, ("*_routed.dcp", "*_routed_error.dcp", "*.rpt", "runme.log", "clockInfo.txt")),
    ("link/int", ("xclbin_orig.xml", "address_map.xml", "systemDiagramModel.json")),
    ("link/vivado/vpl", ("vivado.log",)),
)
ENV = "ASP_LINK_KEEP"
MANIFEST = "KEPT.txt"


def _size(p: Path) -> int:
    try:
        return p.stat().st_size
    except OSError:
        return 0


def kept(temp: Path) -> list[Path]:
    """The files of ``temp`` (a link's ``_x``) that :func:`prune` keeps."""
    out = []
    for sub, pats in KEEP:
        d = temp / sub
        if not d.is_dir():
            continue
        for f in sorted(d.iterdir()):
            if f.is_file() and any(fnmatch.fnmatch(f.name, p) for p in pats):
                out.append(f)
    return out


def prune(build: str | Path, *, dry_run: bool = False) -> dict[str, Any]:
    """Delete what a successful link's ``<build>/_x`` holds beyond :data:`KEEP`. Returns
    the counts and bytes kept and deleted (``{"skipped": why}`` when there is nothing to
    prune: no ``_x``, ``--save-temps`` not given, or already pruned)."""
    build = Path(build).resolve()
    temp = build / TEMP
    if not temp.is_dir():
        return {"skipped": f"no {temp} (v++ deletes it without --save-temps: nothing kept)",
                "build": str(build)}
    keep = {p.resolve() for p in kept(temp)}
    if not any(p.suffix == ".dcp" for p in keep):
        return {"skipped": f"no routed checkpoint under {temp / IMPL}: not pruned",
                "build": str(build)}
    kept_b = sum(_size(p) for p in keep)
    gone_n = gone_b = 0
    for dirpath, dirnames, filenames in os.walk(temp, topdown=False):
        d = Path(dirpath)
        for name in filenames:
            f = d / name
            if f.resolve() in keep or (d == temp and name == MANIFEST):
                continue
            gone_n += 1
            gone_b += _size(f) if not f.is_symlink() else 0
            if not dry_run:
                f.unlink(missing_ok=True)
        if not dry_run:
            for name in dirnames:
                sub = d / name
                if sub.is_symlink():
                    sub.unlink()
                elif sub.is_dir() and not any(sub.iterdir()):
                    sub.rmdir()
    res = {"build": str(build), "kept_files": len(keep), "kept_bytes": kept_b,
           "deleted_files": gone_n, "deleted_bytes": gone_b, "dry_run": dry_run,
           "kept": [str(p.relative_to(build)) for p in sorted(keep)]}
    if not dry_run:
        (temp / MANIFEST).write_text(
            f"# asp: the rest of this link's temporary directory was deleted "
            f"{_dt.datetime.now().isoformat(timespec='seconds')} (agentsparse.hwtools."
            f"linkkeep): {gone_n} files, {gone_b / 2**20:.0f} MB; kept {len(keep)} files, "
            f"{kept_b / 2**20:.0f} MB:\n" + "".join(f"{k}\n" for k in res["kept"]))
    return res


def summary(res: dict[str, Any]) -> str:
    if res.get("skipped"):
        return f"link temporaries: {res['skipped']}"
    verb = "would delete" if res["dry_run"] else "deleted"
    return (f"link temporaries: kept {res['kept_files']} files, "
            f"{res['kept_bytes'] / 2**20:.0f} MB (routed checkpoint, reports, runme.log, "
            f"instance names), {verb} {res['deleted_files']} files, "
            f"{res['deleted_bytes'] / 2**20:.0f} MB, under {res['build']}/{TEMP}")


def with_save_temps(cmd: list[str]) -> tuple[list[str], str]:
    """``cmd`` with ``--save-temps`` when it is a ``v++ --link`` (``-l``) without it, and
    a note; a script or another command is returned as it is, with a note that it must
    pass ``--save-temps`` to v++ itself."""
    if not cmd:
        return cmd, ""
    if Path(cmd[0]).name != "v++":
        return cmd, (f"{Path(cmd[0]).name} is not v++: the link inside it must run with "
                     "--save-temps for anything to be kept")
    if not any(a in ("--link", "-l") for a in cmd[1:]):
        return cmd, "v++ without --link: nothing to keep"
    if any(a in ("--save-temps", "-s") for a in cmd[1:]):
        return cmd, ""
    return [cmd[0], "--save-temps", *cmd[1:]], "added --save-temps to the v++ link"


def link_script_lines(build: str | Path) -> str:
    """The lines a link script runs after a successful link (``asp deploy build``): this
    module with the Python and the package that wrote the script, its output in
    ``link_keep.log``; ``ASP_LINK_KEEP=all`` at writing time: none."""
    if os.environ.get(ENV, "").strip().lower() == "all":
        return "# ASP_LINK_KEEP=all: the whole temporary directory is kept\n"
    import shlex

    pkg = str(Path(__file__).resolve().parents[2])
    return (f"if [ \"$rc\" = 0 ]; then PYTHONPATH={shlex.quote(pkg)} "
            f"{shlex.quote(sys.executable)} -m agentsparse.hwtools.linkkeep "
            f"{shlex.quote(str(build))} > link_keep.log 2>&1 || true; fi\n")


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    dry = "--dry-run" in args
    args = [a for a in args if a != "--dry-run"]
    if len(args) != 1:
        print("usage: python -m agentsparse.hwtools.linkkeep BUILD_DIR [--dry-run]")
        return 2
    print(summary(prune(args[0], dry_run=dry)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
