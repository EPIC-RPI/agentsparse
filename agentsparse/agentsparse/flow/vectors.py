"""Golden vectors for an HLS C testbench (read by ``data/hls/hls_tb.h``).

A study's ``model/gen_vectors.py`` computes the cases from its golden model and writes
them with :func:`write`; ``asp regress`` runs it as ``python model/gen_vectors.py --out DIR``
with the point's parameters in the environment. Layout::

    DIR/cases.txt              one case name per line
    DIR/<case>/<array>.bin     raw little-endian array (dtype as given)
    DIR/<case>/meta.json       flat JSON of integer scalars (n, thresholds, golden counts)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def write(out: str | Path, cases: dict[str, tuple[dict[str, Any], dict[str, int]]]) -> list[str]:
    """``cases``: name -> (arrays by name, integer scalars). Returns the case names."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for name, (arrays, meta) in cases.items():
        d = out / name
        d.mkdir(parents=True, exist_ok=True)
        for array_name, array in arrays.items():
            array.tofile(d / f"{array_name}.bin")
        (d / "meta.json").write_text(json.dumps({"case": name, **{k: int(v) for k, v in
                                                                  meta.items()}}) + "\n")
    (out / "cases.txt").write_text("".join(f"{c}\n" for c in cases))
    return list(cases)


def cli_out(description: str | None = None) -> Path:
    """Parse the ``--out DIR`` argument the driver passes to ``gen_vectors.py``."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args().out


def read_cases(vec: str | Path) -> list[dict[str, Any]]:
    """The meta.json of every case listed in ``vec/cases.txt``."""
    vec = Path(vec)
    if not (vec / "cases.txt").is_file():
        return []
    return [json.loads((vec / n / "meta.json").read_text())
            for n in (vec / "cases.txt").read_text().split()]
