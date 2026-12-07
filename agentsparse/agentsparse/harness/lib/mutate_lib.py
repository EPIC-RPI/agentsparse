"""Mutation testing of a library module's own bench, with ``asp mutate``'s mutant engine.

``asp mutate`` mutates a study's ``hw/rtl``; a library module has no study around it, so
this applies the same single-point mutants (:func:`agentsparse.verify.mutate.candidates`,
``sample``, ``apply``) to ``rtl/<module>.sv`` and runs the module's cocotb bench
(``tb/<module>/``) on each mutant at one parameter point through the library runner:
**killed** (the bench fails), **survived** (it passes: a finding about the bench),
**invalid** (the mutant does not build under Verilator -Wall; not counted).

``python -m agentsparse.harness.lib.mutate_lib <module> --set P=V ... [--max N] [-j J]
[--write]``; ``--write`` stores the counts and the survivors in the data sheet under
``mutation``, with ``design``: the digest of the RTL, bench and golden model it ran.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from agentsparse.harness import lib
from agentsparse.harness.lib import cocotb_run
from agentsparse.verify import mutate as engine


def run(module: str, params: dict[str, Any], *, gparams: dict[str, Any] | None = None,
        n: int | None = 40, seed: int = 1, jobs: int = 8) -> dict[str, Any]:
    src = lib.RTL_DIR / f"{module}.sv"
    text = src.read_text()
    muts = engine.sample(engine.candidates(text, f"rtl/{module}.sv"), n, seed)
    # a library file named lib:<path> (a vendored cell's ROM) as this installation's path
    gparams = {k: lib.param_value(v)
               for k, v in (params if gparams is None else gparams).items()}

    def one(m: engine.Mutant) -> engine.Mutant:
        with tempfile.TemporaryDirectory() as tmp:
            mutated = Path(tmp) / f"{module}.sv"
            mutated.write_text(engine.apply(text, m))
            r = cocotb_run.run(top=module, sources=[mutated], test_module=f"test_{module}",
                               test_dir=lib.TB_DIR / module, build_dir=Path(tmp) / "b",
                               parameters=gparams, env={"ASP_TB_PARAMS": json.dumps(params)},
                               timeout=600)
        if r.get("ok"):
            m.status = "survived"
        elif "no results.xml" in str(r.get("error", "")):
            m.status = "invalid"
        else:
            m.status = "killed"
        return m

    with ThreadPoolExecutor(jobs) as ex:
        done = list(ex.map(one, muts))
    counts = {s: sum(1 for m in done if m.status == s) for s in ("killed", "survived",
                                                                  "invalid")}
    from agentsparse.harness.lib import measure

    return {"module": module, "point": params, "sampled": len(done), **counts,
            "survivors": [m.describe() for m in done if m.status == "survived"],
            "engine": "agentsparse.verify.mutate (asp mutate's operators)", "seed": seed,
            # what it ran: the RTL, the bench and the golden model, byte for byte (the
            # survivors name line numbers); tests/test_lib_catalogue.py checks it
            "design": measure.identity(module, params, bench=True)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m agentsparse.harness.lib.mutate_lib")
    ap.add_argument("module")
    ap.add_argument("--set", action="append", default=[], metavar="P=V")
    ap.add_argument("--max", type=int, default=40)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("-j", "--jobs", type=int, default=8)
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args(argv)
    params = {k: (int(v) if re.fullmatch(r"-?\d+", v) else v)
              for k, _, v in (kv.partition("=") for kv in args.set)}
    res = run(args.module, params, n=args.max, seed=args.seed, jobs=args.jobs)
    print(json.dumps(res, indent=2))
    if args.write:
        from agentsparse.harness.lib import catalogue

        path = catalogue.CATALOGUE / f"{args.module}.json"
        sheet = json.loads(path.read_text())
        sheet["mutation"] = res
        path.write_text(json.dumps(sheet, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
