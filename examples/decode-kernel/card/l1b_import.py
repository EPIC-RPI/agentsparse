#!/usr/bin/env python3
"""One l1b card call as a record of this study: the run record `asp xclbin run` wrote while it
held the card (its card identity, `card_xclbin_check`, its timings) joined with the comparison
of the call's read-back against the emulator's reference (card/l1b_read.py), appended to
results/records.jsonl.

    python card/l1b_import.py CALL_OUT [REF_RUN | --expect-status N] [--to RECORDS] [--dry-run]

CALL_OUT: card/l1b_call.py's directory after `asp xclbin run CALL_OUT/job.toml` (its buf/
holds the run record and the buffers). REF_RUN: the reference run (card_l1b_hadq_m2/runs/<call>/
emu): l1b_read.py's verdict decides `ok`. --expect-status N: a call that must be refused (no
reference): `ok` when the status block's status word is N. The rate is the host's kernel time
over the call's steps, labelled "host-measured, N steps, one call": not a kernel cycle count.

The record: tier fpga, harness foreign, link function (outputs against a reference), the run
record's tools (the card identity) plus `compare` (what decided `ok`), metrics the run's plus
steps_checked, steps_total and, for a passing call, tok_per_s_host. The comparison is a
script (l1b_read.py), not `asp bridge system check`: the note says so.
"""
from __future__ import annotations

import argparse
import json
import re
import struct
import subprocess
import sys
from pathlib import Path

STUDY = Path(__file__).resolve().parents[1]
PY = sys.executable


def git(*a) -> str:
    return subprocess.run(["git", "-C", str(STUDY), *a], capture_output=True, text=True).stdout.strip()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("ref", type=Path, nargs="?")
    ap.add_argument("--expect-status", type=int)
    ap.add_argument("--to", type=Path, default=STUDY / "results" / "records.jsonl")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if (a.ref is None) == (a.expect_status is None):
        raise SystemExit("give REF_RUN or --expect-status, one of them")
    runs = [json.loads(ln) for ln in (a.out / "buf" / "records.jsonl").read_text().splitlines() if ln.strip()]
    run = runs[-1]
    if run.get("tier") != "fpga" or run["tools"].get("backend") != "card":
        raise SystemExit("the run record is not a card run's")
    n = int(run["params"]["n_steps"])
    if a.ref is not None:
        p = subprocess.run([PY, str(STUDY / "card" / "l1b_read.py"), str(a.out), str(a.ref)],
                           capture_output=True, text=True)
        log = p.stdout + p.stderr
        ok = p.returncode == 0 and "L1B PASS" in log
        m = re.search(r"steps_done (\d+)", log)
        done = int(m.group(1)) if m else 0
        verdict = next((ln for ln in log.splitlines() if ln.startswith("L1B ")), "no verdict line")
        compare = f"card/l1b_read.py against {a.ref.parent.parent.name}/{a.ref.parent.name}/{a.ref.name}"
        fields = [ln for ln in log.splitlines() if re.match(r"^\w+: (equal|DIFF)", ln)]
        note = (f"{'PASS' if ok else 'FAIL'}: {verdict}; " + "; ".join(fields)
                + ". Comparison by script (l1b_read.py), not asp bridge system check.")
    else:
        sbb = (a.out / "buf" / "sbb.bin").read_bytes()
        base = int(re.search(r"SBB_STAT_BASE (\d+)", (STUDY / "hw/tapa/gen/kernel_l1b/params.h").read_text()).group(1))
        w = struct.unpack("<4Q", sbb[base:base + 32])
        ok = (w[0] >> 32) == 0x444B5354 and w[1] & 0xFF == a.expect_status
        done = int(w[2])
        compare = f"the status block's status word against {a.expect_status} (refused scalars)"
        note = (f"{'PASS' if ok else 'FAIL'}: status word 0x{w[1]:x}, steps_done {w[2]}, "
                f"expected status {a.expect_status}. Checked by script (l1b_import.py).")
    metrics = dict(run["metrics"])
    metrics["steps_checked"] = {"value": done if a.ref is not None else 0, "unit": "count"}
    metrics["steps_total"] = {"value": n, "unit": "count"}
    k_us = run["metrics"]["kernel_us"]["value"]
    if ok and a.ref is not None:
        metrics["tok_per_s_host"] = {"value": round(n / (k_us * 1e-6), 2), "unit": "tok/s"}
        note += f" tok_per_s_host: host-measured, {n} steps, one call (the host's kernel time)."
    tools = dict(run["tools"])
    tools.update({"executor": "card", "compare": compare, "run_record": run["id"]})
    if "tok_per_s_host" in metrics:
        tools["rate"] = f"host-measured, {n} steps, one call"
    dirty = bool(git("status", "--porcelain", "--", "card", "sim", "hw", "model"))
    rec = {"schema": 1, "id": run["id"], "ts": run["ts"], "study": "dk-seq", "visibility": "open",
           "unit": "decode-kernel-l1b", "role": "candidate",
           "params": run["params"], "harness": "foreign", "workload": run["workload"],
           "link": "function", "tier": "fpga", "estimated": False, "ok": bool(ok),
           "metrics": metrics, "tools": tools,
           "source": {"commit": git("rev-parse", "--short", "HEAD"), "dirty": dirty,
                      "package": run["source"].get("package")},
           "artifacts": run.get("artifacts", []), "note": note}
    line = json.dumps(rec, sort_keys=False)
    print(line[:400] + ("..." if len(line) > 400 else ""))
    if a.dry_run:
        return 0 if ok else 1
    ids = {json.loads(ln).get("id") for ln in a.to.read_text().splitlines() if ln.strip()}
    if rec["id"] in ids:
        raise SystemExit(f"{rec['id']} is already in {a.to}")
    with open(a.to, "a") as f:
        f.write(line + "\n")
    print(f"appended {rec['id']} to {a.to} (ok {ok})")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
