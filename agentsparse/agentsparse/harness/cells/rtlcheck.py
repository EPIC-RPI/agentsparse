"""Twin-versus-RTL check of a cell: every input pair at 8x8 through Verilator.

The cocotb test (``tb/cell/test_cell.py``) takes every expected value from the twin and
writes a summary (pairs checked, mismatches, first mismatches) to ``summary.json``; this
module writes the Makefile, runs it through :func:`agentsparse.hwtools.sim.run_testbench`
and returns the verdict with the summary merged in.

Pitfall encoded here: cocotb's ``sim_build`` is reused when only a header, a parameter or
the cell changes, so each run gets a directory named after a hash of the sources and the
settings; a stale model can never be simulated.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

from agentsparse.hwtools import sim, sim_init
from agentsparse.hwtools.site import subprocess_env, tool_path

if TYPE_CHECKING:
    from . import Cell

PACKAGE_ROOT = Path(__file__).resolve().parents[3]  # the directory holding agentsparse/
TB_DIR = Path(__file__).resolve().parent / "tb" / "cell"


def sim_available() -> tuple[bool, str]:
    """Whether a cocotb + Verilator run is possible here, and why not."""
    for tool in ("verilator", "cocotb-config", "make"):
        if not tool_path(tool):
            return False, f"{tool} not found (site config or PATH)"
    return True, ""


def digest(*parts: Any) -> str:
    """Short content hash of files (``Path``) and settings (anything JSON-serializable)."""
    h = hashlib.sha1()
    for part in parts:
        if isinstance(part, Path):
            h.update(str(part).encode())
            h.update(part.read_bytes())
        else:
            h.update(json.dumps(part, sort_keys=True, default=str).encode())
    return h.hexdigest()[:12]


def write_makefile(
    run_dir: Path,
    *,
    top: str,
    sources: list[Path],
    test_module: str,
    test_dirs: list[Path],
    include_dirs: list[Path] | None = None,
    env: dict[str, str] | None = None,
    top_params: dict[str, int] | None = None,
) -> Path:
    """A cocotb Makefile in ``run_dir`` that runs ``test_module`` against ``top``. The
    PYTHONPATH gives the test the package it runs from and its own directory;
    ``top_params`` override parameters of ``top`` (Verilator ``-G``)."""
    run_dir.mkdir(parents=True, exist_ok=True)
    init = sim_init.initial_state(subprocess_env())  # seeded random start, as in the flow
    extra = (["-Wall", "--assert", *init["compile_args"]]
             + [f"+incdir+{d}" for d in include_dirs or []]
             + [f"-G{k}={int(v)}" for k, v in (top_params or {}).items()])
    pypath = ":".join(str(p) for p in [*test_dirs, PACKAGE_ROOT])
    exports = "".join(f"export {k} := {v}\n" for k, v in (env or {}).items())
    text = (
        "SIM ?= verilator\n"
        "TOPLEVEL_LANG = verilog\n"
        f"VERILOG_SOURCES = {' '.join(str(s) for s in sources)}\n"
        f"COCOTB_TOPLEVEL = {top}\n"
        f"COCOTB_TEST_MODULES = {test_module}\n"
        f"EXTRA_ARGS += {' '.join(extra)}\n"
        f"COCOTB_PLUSARGS += {' '.join(init['plusargs'])}\n"
        f"export PYTHONPATH := {pypath}:$(PYTHONPATH)\n"
        f"{exports}"
        "include $(shell cocotb-config --makefiles)/Makefile.sim\n"
    )
    path = run_dir / "Makefile"
    path.write_text(text)
    # the source list, the sources' and headers' content: a stale model is never simulated
    sim_init.invalidate_stale_build(run_dir / "sim_build", path, init, sources=sources,
                                    include_dirs=include_dirs or [])
    return path


def makefile_hdl(run_dir: Path) -> list[Path]:
    """The HDL the Makefile in ``run_dir`` hands to the simulator: its ``VERILOG_SOURCES``
    and the headers (``*.svh``, ``*.vh``) of its ``+incdir+`` directories."""
    path = run_dir / "Makefile"
    if not path.is_file():
        return []
    out: list[Path] = []
    for line in path.read_text().splitlines():
        if line.startswith("VERILOG_SOURCES ="):
            out += [Path(s) for s in line.partition("=")[2].split()]
        elif line.startswith("EXTRA_ARGS"):
            for arg in line.partition("=")[2].split():
                if arg.startswith("+incdir+"):
                    d = Path(arg[len("+incdir+"):])
                    out += sorted(p for p in d.glob("*") if p.suffix in (".svh", ".vh"))
    return out


def run_cocotb(run_dir: Path, *, timeout: int = 1800) -> dict[str, Any]:
    """Run the Makefile in ``run_dir``; verdict plus ``summary.json`` if the test wrote it.
    The package HDL it compiles is registered first (``results.pkgsrc``), so the records
    the run makes go stale when a package cell or the replay core changes."""
    from agentsparse.results import pkgsrc

    pkgsrc.use(makefile_hdl(run_dir))
    verdict = sim.run_testbench(run_dir, timeout=timeout)
    summary = run_dir / "summary.json"
    if summary.is_file():
        verdict["summary"] = json.loads(summary.read_text())
    verdict["run_dir"] = str(run_dir)
    return verdict


def cells_search(c: Cell) -> list[Path]:
    """The twin's import directories, for a testbench process's PYTHONPATH."""
    from . import twin_search

    return twin_search(c.meta_path)


def check_digest(cell: str | Path | Cell) -> str:
    """What a twin-against-RTL check of ``cell`` ran on: the RTL, the sidecar, the twin's
    file, the testbench, the cell's headers and its parameter point (twelve hex digits).
    The check's record carries it (``tools.cell_digest``), so a later consumer (the
    accuracy link) can tell whether a passing check is a check of the sources it uses."""
    from . import include_dirs, load

    c = load(cell)
    twin = c.twin or c.numerical
    return digest(c.sv, c.meta_path, Path(twin.__code__.co_filename), TB_DIR / "test_cell.py",
                  *(h for d in include_dirs(c) for h in sorted(d.glob("*.svh"))), c.point)


def rtl_check(cell: str | Path | Cell, build_dir: str | Path, *, timeout: int = 1800
              ) -> dict[str, Any]:
    """Simulate the cell's RTL on every input pair (8x8) and compare with its twin.

    Returns ``{"ok": None, "skipped": why}`` when Verilator or cocotb is absent; otherwise
    the cocotb verdict with ``summary`` = ``{"vectors", "mismatches", "examples"}``.
    """
    from . import include_dirs, load

    c = load(cell)
    ok, why = sim_available()
    if not ok:
        return {"ok": None, "skipped": why}
    build_dir = Path(build_dir).resolve()
    key = check_digest(c)
    run_dir = build_dir / f"cell_{c.slug}_{key}"
    write_makefile(
        run_dir,
        top=c.name,
        sources=[c.sv],
        test_module="test_cell",
        test_dirs=[TB_DIR, *cells_search(c)],
        include_dirs=include_dirs(c),
        env={"ASP_CELL": str(c.meta_path), "ASP_TB_OUT": str(run_dir / "summary.json"),
             "ASP_CELL_PARAMS": json.dumps(c.point, separators=(",", ":"))},
        top_params=c.point,
    )
    verdict = run_cocotb(run_dir, timeout=timeout)
    summ = verdict.get("summary") or {}
    verdict["ok"] = bool(verdict.get("ok")) and summ.get("mismatches") == 0
    verdict["digest"] = key
    return verdict
