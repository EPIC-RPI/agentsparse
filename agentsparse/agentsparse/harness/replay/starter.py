"""``asp harness init`` for the replay harness: give a study an arithmetic cell to start from.

Writes, into a study created by ``asp new <dir> --flavor rtl --harness replay``:

- ``hw/rtl/<cell>.sv``: a parameterised cell to the cell contract and the style contract
  (the exact signed product with its ``T`` low bits cleared; ``T = 0`` is exact), its
  defaults from the study's generated ``params.svh``;
- ``hw/rtl/<cell>.toml``: its sidecar (``[params] T``: a settable cell parameter);
- ``model/<cell>.py``: the twin ``numerical(a, b, T=...)``;
- ``model/test_<cell>.py``: its golden tests (by hand, the drift check, the error metrics);
- ``tb/<cell>/test_<cell>.py``: the package's cell testbench (every input pair against the
  twin) at the study's parameter point;
- ``model/config.py`` and ``hw/rtl/gen/params.svh``: ``W`` and ``T``;
- ``captures/synthetic``: a synthetic capture so ``asp replay run`` works at once (replace
  it with a real one: ``tmi capture``, docs/bridge.md);
- a walkthrough section for the cell;

removes the template's worked example (the streaming ``sparsify`` unit) where it is still
unmodified, and sets ``[harness] name = "replay"``, ``baseline = "mul_exact"``,
``cell = "hw/rtl/<cell>.toml"``, ``capture = "captures/synthetic"`` and ``[study] top`` in
study.toml. Existing files of the study (other than the worked example, ``config.py`` and
``params.svh`` when they are still the template's) are never overwritten.

Then ``asp regress``, ``asp replay run --through sim``, ``asp replay run --grid T=0,2,4``.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

# The template's worked example (agentsparse-hw-template, flavor rtl): a streaming unit a
# replay study does not need. Removed only while git says it is unmodified.
WORKED_EXAMPLE = (
    "hw/rtl/abs_mag.sv", "hw/rtl/keep_filter.sv", "hw/rtl/kept_counter.sv",
    "hw/rtl/sparsify_unit.sv", "model/sparsify.py", "model/test_sparsify.py",
    "tb/abs_mag/test_abs_mag.py", "tb/keep_filter/test_keep_filter.py",
    "tb/kept_counter/test_kept_counter.py", "tb/sparsify_unit/test_sparsify_unit.py",
    # the example's property files (hw/fv): removed with it, or asp prove would bind them
    # to modules that are gone
    "hw/fv/keep_filter_props.sv", "hw/fv/kept_counter_props.sv",
    "hw/fv/sparsify_unit_props.sv",
)
TEMPLATE_PARAM = "DATA_W"  # a template config.py still holds it: safe to replace

CONFIG = '''"""Parameters of this replay study: the only place a parameter is defined.

``W`` is the cell's operand width (the replay core takes 8x8 -> 16 cells). Every other
entry that the cell's sidecar lists under ``[params]`` is a cell parameter: the RTL takes
its default from hw/rtl/gen/params.svh (rendered from PARAMS, checked by ``asp regress``),
and the replay harness passes the value of the run to the module and to the twin.

One run at another point: ``asp regress --set T=4`` or ``asp replay run --set T=4``; a
sweep: ``asp sweep --grid T=0,2,4`` (regression) and ``asp replay run --grid T=0,2,4``
(the harness, baseline once).
"""

PARAMS: dict[str, int] = {{
    "W": 8,  # operand bits (two's complement); products are 2*W bits
    "T": 2,  # cell parameter of {cell}: low product bits cleared (0: exact)
}}


from agentsparse.flow.params import finalize  # noqa: E402

finalize(globals())
'''

RTL = '''// Module:     {cell}
// Function:   Starter replay cell (replace it, golden function first): the exact signed
//             product a * b with its T least significant bits cleared, so T = 0 is the
//             exact multiplier and every T > 0 rounds the product towards minus infinity.
// Golden:     model/{cell}.py::numerical
// Latency:    combinational
// Interfaces: a, b (two's complement operands, no handshake); y (product, no handshake)
// Parameters: W, T (module parameters; OUT_W = 2*W derived)

`include "params.svh"

module {cell} #(
    parameter  int W     = `W,    // operand bits
    parameter  int T     = `T,    // low product bits cleared (0: exact)
    localparam int OUT_W = 2 * W  // product bits
) (
    input  logic [    W-1:0] a,
    input  logic [    W-1:0] b,
    output logic [OUT_W-1:0] y
);

  localparam logic [OUT_W-1:0] KEEP = ~OUT_W'((1 << T) - 1);  // product bits T and above

  logic [OUT_W-1:0] prod;  // exact product

  // Both operands signed, so the context width (OUT_W) sign-extends them before the multiply.
  assign prod = $signed(a) * $signed(b);
  assign y = prod & KEEP;

endmodule : {cell}
'''

SIDECAR = '''# Sidecar of {cell}.sv (cell contract: docs/contracts/harness.md, section "replay").
name = "{cell}"
op = "mul"
class = "approximate"
signed = true
widths = {{ a = 8, b = 8, y = 16 }}
latency = 0
twin = "{cell}:numerical"   # model/{cell}.py (the study's model/ is on the import path)
description = "Starter cell: the exact signed product with its T low bits cleared (T = 0: exact)."
source = "Starter written by asp harness init; replace it with the study's cell."
references = []

[params]   # cell parameters: settable when the module has them as parameters
T = 2
'''

TWIN = '''"""Twin of hw/rtl/{cell}.sv: the exact signed product with its T low bits cleared.

``numerical(a, b, T=...)`` is the golden function of the cell: vectorized NumPy, signed
int64 in and out, bit-accurate. The replay harness and the injector call it with the
cell parameters of the run as keywords.
"""

from __future__ import annotations

import numpy as np

NAME = "{cell}"
W_A, W_B, W_Y = 8, 8, 16


def numerical(a: np.typing.ArrayLike, b: np.typing.ArrayLike,
              T: int = 2) -> np.ndarray:  # noqa: N803 (named as the RTL parameter)
    """``a * b`` with bits ``T-1..0`` cleared (an arithmetic shift down and back up)."""
    a64 = np.asarray(a, dtype=np.int64)
    b64 = np.asarray(b, dtype=np.int64)
    for x, name in ((a64, "a"), (b64, "b")):
        if x.size and (x.min() < -(1 << (W_A - 1)) or x.max() > (1 << (W_A - 1)) - 1):
            raise ValueError(f"{{name}} outside the signed 8-bit range")
    return (a64 * b64 >> T) << T
'''

TEST = '''"""Golden tests of model/{cell}.py: they define correctness before any hardware."""

from pathlib import Path

import numpy as np
import pytest
from {cell} import numerical

from agentsparse.harness import cells

SIDECAR = Path(__file__).resolve().parents[1] / "hw" / "rtl" / "{cell}.toml"


def test_t0_is_the_exact_product():
    a, b = cells.all_pairs(cells.load(SIDECAR))
    assert (numerical(a, b, T=0) == a * b).all()


def test_by_hand():
    # 7 * 3 = 21 = 0b10101; clearing 2 bits gives 0b10100 = 20; -21 rounds down to -24
    assert int(numerical(7, 3, T=2)) == 20
    assert int(numerical(-7, 3, T=2)) == -24


def test_module_sidecar_and_twin_agree():
    assert cells.check(SIDECAR) == []


@pytest.mark.parametrize("t", [0, 2, 4])
def test_error_is_the_cleared_bits(t):
    a, b = cells.all_pairs(cells.load(SIDECAR))
    err = numerical(a, b, T=t) - a * b
    assert (err == -np.mod(a * b, 1 << t)).all()  # always <= 0: rounds towards -infinity
    rep = cells.characterize(cells.load(SIDECAR, {{"T": t}}))
    assert rep["wce"] == (1 << t) - 1 and rep["bias"] <= 0
'''

TB = '''"""{cell} against model/{cell}.py on every input pair: the package's cell testbench
(agentsparse/harness/cells/tb/cell), run by ``asp regress`` at the study's parameter point
(the module takes the point's values from params.svh, the twin from config.PARAMS)."""

import json
import os
from pathlib import Path

from config import PARAMS
from {cell} import numerical

from agentsparse.harness import cells

os.environ["ASP_CELL"] = str(Path(__file__).resolve().parents[2] / "hw" / "rtl" / "{cell}.toml")
os.environ["ASP_CELL_PARAMS"] = json.dumps(PARAMS)
# The package bench takes every expected value from the sidecar's twin: this function.
assert cells.load(os.environ["ASP_CELL"]).twin is numerical

from agentsparse.harness.cells.tb.cell.test_cell import (  # noqa: E402, F401  (the test)
    twin_matches_rtl_on_every_pair,
)
'''

WALK = '''

## {cell}

**What it does.** (Starter cell from `asp harness init`.) The exact signed product of two
8-bit operands with its `T` least significant bits cleared. Golden: `numerical` in
`model/{cell}.py`.

**Why this shape.** A stand-in to show the replay harness's path end to end: `T` is a
cell parameter (`[params]` in the sidecar, a module parameter, a keyword of the twin), so
`asp replay run --grid T=0,2,4` costs and checks three points against `mul_exact` with the
baseline run once. Replace it with the study's cell, golden function first.

**Timing.** Combinational; the replay core puts it between an operand and a product
register.
'''


def _git_clean(root: Path, rel: str) -> bool:
    """True when ``rel`` is tracked and unmodified (or the study is not a git checkout)."""
    from agentsparse.hwtools import launch

    tracked = launch.git(["ls-files", "--error-unmatch", rel], cwd=root, timeout=30)
    if not tracked.ran:
        return False
    if tracked.returncode != 0:
        inside = launch.git(["rev-parse", "--is-inside-work-tree"], cwd=root,
                            timeout=30).returncode == 0
        return not inside
    return launch.git(["diff", "--quiet", "HEAD", "--", rel], cwd=root,
                      timeout=30).returncode == 0


def _set(toml: str, section: str, key: str, value: str) -> str:
    """Set ``key`` in ``[section]`` (adding it when absent), keeping comments."""
    lines = toml.splitlines(keepends=True)
    start = next((i for i, ln in enumerate(lines) if ln.strip() == f"[{section}]"), None)
    if start is None:
        return toml.rstrip("\n") + f'\n\n[{section}]\n{key} = "{value}"\n'
    end = next((i for i in range(start + 1, len(lines)) if lines[i].lstrip().startswith("[")),
               len(lines))
    for i in range(start + 1, end):
        if re.match(rf"\s*{key}\s*=", lines[i]):
            comment = re.search(r"\s+#.*$", lines[i].rstrip("\n"))
            pad = re.match(rf"(\s*{key}\s*=\s*)", lines[i])
            assert pad is not None
            lines[i] = f'{pad.group(1)}"{value}"' + (comment.group(0) if comment else "") + "\n"
            return "".join(lines)
    while end > start + 1 and not lines[end - 1].strip():
        end -= 1
    lines.insert(end, f'{key:<8} = "{value}"\n')
    return "".join(lines)


def init(study_root: str | Path, cell: str = "mul_starter") -> dict[str, Any]:
    """Write the starter cell into the study at ``study_root`` (see the module docstring)."""
    from agentsparse.flow import params as flow_params

    from . import capture

    root = Path(study_root).resolve()
    if not re.fullmatch(r"[a-z][a-z0-9_]*", cell):
        raise ValueError(f"cell name {cell!r}: lower case, digits and '_'")
    written: list[str] = []
    kept: list[str] = []
    removed: list[str] = []
    for rel in WORKED_EXAMPLE:
        path = root / rel
        if not path.is_file():
            continue
        if _git_clean(root, rel):
            path.unlink()
            removed.append(rel)
            if path.parent.name != "rtl" and path.parent.name != "model" \
                    and not any(path.parent.iterdir()):
                path.parent.rmdir()
        else:
            kept.append(rel)
    config_path = root / "model" / "config.py"
    files = {
        root / "hw" / "rtl" / f"{cell}.sv": RTL.format(cell=cell),
        root / "hw" / "rtl" / f"{cell}.toml": SIDECAR.format(cell=cell),
        root / "model" / f"{cell}.py": TWIN.format(cell=cell),
        root / "model" / f"test_{cell}.py": TEST.format(cell=cell),
        root / "tb" / cell / f"test_{cell}.py": TB.format(cell=cell),
    }
    replace_config = (not config_path.is_file()
                      or TEMPLATE_PARAM in config_path.read_text())
    if replace_config:
        files[config_path] = CONFIG.format(cell=cell)
    else:
        kept.append(str(config_path))
    for path, text in files.items():
        if path.exists() and path != config_path:
            kept.append(str(path))
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        written.append(str(path))
    if replace_config:
        header = root / "hw" / "rtl" / "gen" / "params.svh"
        values = flow_params.effective(root)
        flow_params.write_header(header, flow_params.render("rtl", values))
        written.append(str(header))
    cap_dir = root / "captures"
    if not (cap_dir / "synthetic.capture.json").is_file():
        written.append(str(capture.write_synthetic(cap_dir, "synthetic", samples=8, n_in=256,
                                                   n_out=64, seed=0)))
    walk = root / "walkthrough.md"
    if walk.is_file() and f"## {cell}" not in walk.read_text():
        text = walk.read_text()
        if "sparsify_unit" in text and removed:
            text = (f"# Walkthrough: {root.name} (replay cell)\n\nOne section per module, "
                    "headed by its name (contract `hardware-style.md`, rule G4).\n")
        walk.write_text(text.rstrip("\n") + WALK.format(cell=cell))
        written.append(str(walk))
    toml_path = root / "study.toml"
    toml = toml_path.read_text()
    toml = _set(toml, "study", "top", cell)
    for key, value in (("name", "replay"), ("baseline", "mul_exact"),
                       ("cell", f"hw/rtl/{cell}.toml"), ("capture", "captures/synthetic")):
        toml = _set(toml, "harness", key, value)
    toml_path.write_text(toml)
    return {"written": written, "kept": kept, "removed": removed, "cell": cell}
