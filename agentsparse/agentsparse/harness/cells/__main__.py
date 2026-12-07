"""``python -m agentsparse.harness.cells``: the cell catalogue from the command line.

Prints every library cell at its catalogue points (:data:`catalogue.POINTS`) with class,
operation, parameters, exhaustive error metrics and, with ``--records``, the FPGA cost
between registers from the cell-scope Vivado synthesis records of ``asp replay run``.
``--grid OP`` prints the ``asp replay run`` cell and grid arguments that measure the
catalogue points of one operation. Exit code 1 when a cell fails the drift check.
"""

from __future__ import annotations

import argparse
import sys

from . import catalogue, check, names


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m agentsparse.harness.cells",
                                description=__doc__.splitlines()[0])
    p.add_argument("--records", help="records file or study directory with cell-scope "
                   "synth_fpga records (cost columns)")
    p.add_argument("--markdown", action="store_true", help="a Markdown table")
    p.add_argument("--grid", metavar="OP", choices=("mul", "add"),
                   help="print the asp replay run arguments for OP's catalogue points")
    args = p.parse_args(argv)
    if args.grid:
        print(" ".join(catalogue.grid_args(args.grid)))
        return 0
    bad = {n: problems for n in names() if (problems := check(n))}
    for n, problems in bad.items():
        print(f"{n}: drift check failed: {'; '.join(problems)}", file=sys.stderr)
    recs = catalogue.load_records(args.records) if args.records else []
    print(catalogue.table(catalogue.rows(recs), markdown=args.markdown))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
