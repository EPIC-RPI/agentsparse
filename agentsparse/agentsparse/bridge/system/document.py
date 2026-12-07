"""The check document (``system-check`` 1, JSON) and its ``check.md`` (``docs/system-check.md``,
"What a check writes").

``check.json`` is what an auditor reads: the inputs and their digests, the command line
and the exact re-run command, the tolerance tables as applied, the verdict and errors of
every block, every tie with its location, margin and method, every defect, every control
with its result and error, the separation line, the divergence and the metrics the
record carries. ``check.md`` shows the same in tables, so nobody rebuilds them by hand.
"""

from __future__ import annotations

import json
import shlex
from pathlib import Path
from typing import Any

JSON_FILE, MD_FILE = "check.json", "check.md"


def _f(x: Any) -> str:
    if x is None:
        return ""
    if isinstance(x, float):
        return "0" if x == 0 else f"{x:.3g}"
    return str(x)


def _table(head: list[str], rows: list[list[Any]]) -> list[str]:
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(_f(c) for c in r) + " |" for r in rows]
    return out


def markdown(doc: dict[str, Any]) -> str:
    m = doc["metrics"]
    lines = [f"# System check: {doc['verdict']}", ""]
    inp = doc["inputs"]
    lines += [f"- manifest `{inp['manifest']['path']}` sha256 `{inp['manifest']['sha256'][:16]}`",
              f"- run `{inp['run']['path']}` ({inp['run']['executor']}, "
              f"{inp['run']['steps']} steps)"]
    if "emulator" in inp:
        lines.append(f"- emulator `{inp['emulator']['spec']}` sha256 "
                     f"`{inp['emulator']['sha256'][:16]}`; audit record: "
                     f"{inp['emulator']['audit_record'] or 'none (not audited)'}")
    if "against" in inp:
        lines.append(f"- against `{inp['against']['path']}`")
    lines += [f"- re-run: `{doc.get('rerun', '')}`", ""]
    if doc.get("failures"):
        lines += ["## Failures", ""] + [f"- {f}" for f in doc["failures"]] + [""]
    if doc.get("gaps"):
        lines += ["## Gaps", ""] + [f"- {g}" for g in doc["gaps"]] + [""]
    if "pair" in doc:
        p = doc["pair"]
        lines += ["## Byte-for-byte comparison", "",
                  f"{p['probes_equal']} of {p['probes_compared']} probes and guarded regions "
                  "equal.", ""]
        lines += _table(["probe", "first differing index", "why"],
                        [[d["probe"], d["index"], d["why"]] for d in p["differences"]])
        return "\n".join(lines) + "\n"
    lines += ["## Blocks", ""]
    lines += _table(["checked", "exact", "clean", "tie", "failed", "error median", "p95",
                     "max"], [[m["blocks_checked"], m["blocks_exact"], m["blocks_clean"],
                               m["blocks_tie"], m["blocks_failed"], m["block_err_median"],
                               m["block_err_p95"], m["block_err_max"]]])
    bad = [b for b in doc["blocks"] if b["verdict"] != "exact" and b["verdict"] != "clean"]
    if bad:
        lines += ["", "Blocks that are not exact or clean:", ""]
        lines += _table(["step", "layer", "verdict", "error", "before ties", "ties", "why"],
                        [[b["step"], b["layer"], b["verdict"], b["err"], b["err_before_ties"],
                          b["ties"], b["why"]] for b in bad[:200]])
    lines += ["", "## Ties", ""]
    lines += _table(["step", "layer", "quantiser", "index", "value (code)", "margin",
                     "kernel", "emulator", "method"],
                    [[t["step"], t["layer"], t["quantiser"], t["index"], f"{t['value']:.7g}",
                      t["margin"], t["card"], t["emulator"], t["method"]]
                     for t in doc["ties"][:500]])
    lines += ["", "Tie budget per quantiser:", ""]
    lines += _table(["quantiser", "codes checked", "ties", "rate", "expected rate",
                     "at most", "within"],
                    [[b["quantiser"], b["elements"], b["observed"], b["rate"],
                      b["expected_rate"], b["bound"], "yes" if b["ok"] else "**NO**"]
                     for b in doc["tie_budget"]])
    if doc["defects"]:
        lines += ["", "## Defects", ""]
        lines += _table(["step", "layer", "probe", "index", "kernel", "emulator", "margin",
                         "why"], [[d["step"], d["layer"], d["probe"], d["index"], d["card"],
                                   d["emulator"], d["margin"], d["why"]]
                                  for d in doc["defects"][:200]])
    lines += ["", "## Tokens", "",
              f"{m['argmax_equal']} argmax equal, {m['logit_ties']} logit ties, "
              f"{m['tokens_failed']} failed; guarded bytes changed {m['guard_bytes_changed']}."]
    dv = doc.get("divergence")
    lines.append("")
    lines.append("Free-running: " + ("no divergence." if dv is None else
                                     f"first divergence at step {dv['step']} (kernel "
                                     f"{dv['card']}, emulator {dv['emulator']}), "
                                     f"{'explained' if dv['explained'] else 'UNEXPLAINED'}: "
                                     f"{dv['why']}."))
    lines += ["", "## Controls", ""]
    lines += _table(["control", "result", "step", "layer", "probe", "error", "reason"],
                    [[c["control"], c["status"], (c["caught_at"] or {}).get("step"),
                      (c["caught_at"] or {}).get("layer"), (c["caught_at"] or {}).get("probe"),
                      c["error"], c["reason"]] for c in doc["controls"]])
    s = doc["separation"]
    lines += ["", f"Separation: clean {_f(s['clean_max'])}, rule {_f(s['rule'])}, weakest "
              f"control {_f(s['weakest_control'])}" + (f" ({s['flag']})" if s["flag"] else "")
              + "."]
    return "\n".join(lines) + "\n"


def rerun_command(argv: list[str] | None) -> str:
    return shlex.join(["asp", *argv]) if argv else ""


def write(out: Path, doc: dict[str, Any], argv: list[str] | None = None) -> tuple[Path, Path]:
    """Write ``check.json`` and ``check.md`` into ``out``."""
    out.mkdir(parents=True, exist_ok=True)
    doc.setdefault("command", list(argv or []))
    doc.setdefault("rerun", rerun_command(argv))
    j, md = out / JSON_FILE, out / MD_FILE
    j.write_text(json.dumps(doc, indent=1, default=str) + "\n")
    md.write_text(markdown(doc))
    return j, md


__all__ = ["JSON_FILE", "MD_FILE", "markdown", "rerun_command", "write"]
