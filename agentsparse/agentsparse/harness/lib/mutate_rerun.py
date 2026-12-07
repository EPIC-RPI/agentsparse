"""Re-measure a data sheet's mutation entry after an edit that should change only its
digest (a comment in a measured file).

``python -m agentsparse.harness.lib.mutate_rerun <module> "<what changed>" [-j J]`` runs
:func:`agentsparse.harness.lib.mutate_lib.run` at the entry's own point, sample size and
seed, and writes the entry only when the counts and the survivors come out the same: the
new digest (``design``), the hand-written fields kept (``argued``, ``initial_state``,
``note``, ...) and the reason added to ``rerun``. A result that moved is not written (exit
3): measure it afresh with ``mutate_lib --write`` and read its survivors again.

A module of its own, not an option of ``mutate_lib``: that file is among the files a
mutation entry's digest covers (it runs the mutants), so editing it stales every entry.
2026-11-29: this was a one-off script after the comment edits of 2026-11-28.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

# what a re-measure must reproduce for the sheet to keep its reading of the survivors
SAME = ("module", "point", "sampled", "killed", "survived", "invalid", "survivors", "engine",
        "seed")


def merge(old: dict[str, Any], new: dict[str, Any], why: str
          ) -> tuple[dict[str, Any] | None, list[str]]:
    """``(the merged entry, [])`` when ``new`` reproduces ``old`` in :data:`SAME`: the new
    measured fields, the old hand-written ones, ``rerun`` extended by ``why``, in the old
    entry's key order; ``(None, the fields that moved)`` otherwise. A field one of the two
    lacks counts as moved (an entry written before the field existed cannot be shown to
    reproduce it: measure it afresh)."""
    moved = [k for k in SAME if (k in old) != (k in new) or old.get(k) != new.get(k)]
    if moved:
        return None, moved
    merged = {**new, **{k: v for k, v in old.items() if k not in new and k != "rerun"}}
    merged["rerun"] = (str(old["rerun"]) + "; " if old.get("rerun") else "") + why
    order = list(old) + [k for k in merged if k not in old]
    return {k: merged[k] for k in order if k in merged}, []


def rerun(module: str, why: str, *, jobs: int = 8) -> int:
    from agentsparse.harness.lib import catalogue, mutate_lib

    path = catalogue.CATALOGUE / f"{module}.json"
    sheet = json.loads(path.read_text())
    old = sheet.get("mutation")
    if not old:
        print(f"{module}: no mutation entry to re-measure (mutate_lib --write)",
              file=sys.stderr)
        return 2
    new = mutate_lib.run(module, dict(old["point"]), n=old["sampled"], seed=old["seed"],
                         jobs=jobs)
    merged, moved = merge(old, new, why)
    if merged is None:
        print(json.dumps(new, indent=2))
        print(f"{module}: NOT WRITTEN, the result moved in {', '.join(moved)}: measure it "
              "afresh with mutate_lib --write and read its survivors again", file=sys.stderr)
        return 3
    sheet["mutation"] = merged
    path.write_text(json.dumps(sheet, indent=2) + "\n")
    print(f"{module}: the same counts and survivors; written with the new digest")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m agentsparse.harness.lib.mutate_rerun")
    ap.add_argument("module")
    ap.add_argument("why", help="what changed in the measured files (kept in 'rerun')")
    ap.add_argument("-j", "--jobs", type=int, default=8)
    args = ap.parse_args(argv)
    if not args.why.strip():
        ap.error("give what changed")
    return rerun(args.module, args.why.strip(), jobs=args.jobs)


if __name__ == "__main__":
    sys.exit(main())
