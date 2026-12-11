#!/usr/bin/env python3
"""A card call of the l1b kernel as a system-run directory (executor ``card``), so that
`asp bridge system check MANIFEST RUN_DIR` compares the CARD's own outputs with the kernel's
NumPy emulator, every probe the dump holds included (at probe level 2 the activation taps'
codes and zero points, so the rounding rule is exercised wherever a value lands on an exact
half).

    python card/l1b_sysrun.py CALL_OUT REF_RUN MANIFEST OUT_RUN

CALL_OUT: card/l1b_call.py's directory after `asp xclbin run` (buf/) and after
`card/l1b_read.py CALL_OUT REF_RUN --rundir CALL_OUT/probes` (the decoded probes as .npy).
REF_RUN: the reference run the call's images were packed from (dk-export runs/<call>/
emu); its prompt state is the run's (the K/V image the card loaded is packed from it).
MANIFEST: the system-check manifest bound to the call (dk-export lc/system_l1b_<call>.toml).
The card identity comes from the job's run record (buf/records.jsonl). Guarded regions are not
read back (the paged image is not decoded here): the check reports that gap. A script; the
check writes the record.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


def main(argv=None) -> int:
    from agentsparse.bridge.system import manifest as mf
    from agentsparse.bridge.system import rundir

    out, ref, man, dst = (Path(x) for x in (argv or sys.argv[1:]))
    m = mf.load(man)
    call = json.loads((out / "call.json").read_text())
    n = int(call["n_steps"])
    probes = {}
    for p in m.probes:
        f = out / "probes" / f"{p.name}.npy"
        if f.is_file():
            probes[p.name] = np.load(f).astype(p.dtype)
        elif not p.optional:
            raise SystemExit(f"{f}: missing (run card/l1b_read.py with --rundir first)")
    run = [json.loads(ln) for ln in (out / "buf" / "records.jsonl").read_text().splitlines() if ln.strip()][-1]
    ident = {k: str(v) for k, v in run["tools"].items()}
    rj = json.loads((ref / "run.json").read_text())
    ps = ref.parent / "prompt_state.npz"
    p = rundir.write(dst, m, executor="card", steps=n, probes=probes, prompt_state=ps,
                     kernel={"name": "dk_top (dk-seq l1b-x)",
                             "sha256": ident.get("xclbin_sha256", "")},
                     identity=ident, started=run.get("ts"), lock=ident.get("card_lock", "taken"),
                     prompt_source=rj.get("prompt_source", ""), workload=run.get("workload"))
    print(f"wrote {p} ({len(probes)} probes, {n} steps, executor card)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
