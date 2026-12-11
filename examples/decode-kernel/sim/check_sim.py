"""Compare a software-kernel run (the output directory of a TAPA host, sim/tapa/; first written for the study's threaded kernel kernel_sim.cpp, not in this snapshot) with the emulator's tokens and
probes (DATA_DIR/ref.json from sim/make_inputs.py): tokens, tokens fed, top-2 ids and values,
every block input (probe >= 1), every quantiser tap's codes and zero point (probe 2), the
K/V appends, and the call's stat words (status 0, steps done). Prints one line per probe
kind; exit 0 when everything is equal.

    python sim/check_sim.py DATA_DIR OUT_DIR
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def done_ok(path: Path, ref: dict) -> bool:
    """Every token `dk_seq` read from its done bus in a clean call (sim/tapa/host.cpp's
    trace): status 0; `lin4`'s tokens in command order, each RUN's ``value`` the matrix's
    real rows (contract 2.3: nothing in the kernel reads it), and its one END token's
    ``value`` the commands of the call."""
    import sys
    study = Path(__file__).resolve().parents[1]
    for p in (study / "model" / "seq", study / "model"):
        sys.path.insert(0, str(p))
    import dk_seq as S
    import seq_table as T
    dims = ref["scalars"]
    cfg = S.config(ref.get("config") or ref["manifest"].removeprefix("system_")
                   .removesuffix(".toml").removesuffix("_unit").replace("toy", "toy-"))
    rows = {0: cfg.QKV_ROWS, 1: cfg.D_MODEL, 2: 2 * cfg.D_FF, 3: cfg.D_MODEL, 4: cfg.VOCAB}
    calls, cur = [], None
    for ln in path.read_text().splitlines():
        f = ln.split()
        if f[0] == "call":
            cur = (int(f[1]), [])
            calls.append(cur)
        else:
            cur[1].append([int(x) for x in f])
    ok = bool(calls)
    for n, toks in calls:
        ok = ok and all(t[2] == 0 for t in toks)
        sc = S.Scalars(n, dims["POS0"], dims["TOK0"], mode=dims["MODE"], probe=dims["PROBE"])
        r = S.Responder(cfg)
        cmds = [S.cmd_fields(w) for w in S.RefSeq(cfg, sc, policy=1).run(r, r.end).cmds["lin4"]]
        want = [rows[c["a0"]] if c["op"] == T.OPC[("lin4", "RUN")] else None
                for c in cmds if c["op"] != T.OP_END]
        got = [t for t in toks if t[1] == 5]
        ok = ok and len(got) == len(want) + 1 and got[-1][3] == 15 and got[-1][6] == len(want)
        ok = ok and all(w is None or t[6] == w for t, w in zip(got, want))
    return ok


def main(argv=None) -> int:
    argv = argv or sys.argv[1:]
    data, out = Path(argv[0]), Path(argv[1])
    ref = json.loads((data / "ref.json").read_text())
    dims = ref["scalars"]
    got = {"token": {}, "tokin": {}, "top2": {}, "block_in": {}, "taps": {}}
    for line in (out / "probes.txt").read_text().splitlines():
        f = line.split()
        if f[0] == "tokin":
            got["tokin"][int(f[1])] = int(f[2])
        elif f[0] == "token":
            s = int(f[1])
            got["token"][s] = int(f[2])
            got["top2"][s] = [[int(f[4]), int(f[6])], [int(f[3], 16), int(f[5], 16)]]
        elif f[0] == "block_in":
            got["block_in"][f"{f[1]}_{f[2]}"] = [int(x, 16) for x in f[3:]][:dims["D"]]
        elif f[0] == "tap":
            s, ly, site, z = (int(x) for x in f[1:5])
            key = f"{site}_{s}_{'None' if site == 4 else ly}"
            got["taps"][key] = [[int(x) for x in f[5:]], z]
    n = dims["NSTEPS"]
    res = {}
    res["tokens"] = [got["token"].get(s) for s in range(n)] == ref["token"]
    res["tokens fed"] = [got["tokin"].get(s) for s in range(n)] == ref["token_fed"]
    res["top-2"] = [got["top2"].get(s) for s in range(n)] == ref["top2"]
    if dims["PROBE"] >= 1:
        res["block inputs"] = got["block_in"] == ref["block_in"]
    if dims["PROBE"] == 2:
        res["quantiser taps"] = got["taps"] == ref["taps"]
    kv = {}
    for line in (out / "kv.txt").read_text().splitlines():
        f = line.split()
        if int(f[3]) >= dims["N0"]:                  # the appends (the prompt: guards)
            kv.setdefault(f"{f[1]}_{f[2]}", []).append([int(x) for x in f[4:]])
    real_attn = "unit" in ref.get("manifest", "") or "sparse" in ref.get("manifest", "")
    replay = "" if real_attn else \
        " (replayed by the d_qkv stand-in: the emulator against itself)"
    res["K/V appends" + replay] = kv == ref["kv"]
    stat = dict(tuple(int(x) for x in ln.split()) for ln in (out / "stat.txt").read_text().splitlines())
    res["stat status 0, steps done"] = stat[1] == 0 and stat[2] == n
    na = []
    if (out / "done.txt").is_file():                 # the TAPA graph's done-bus trace
        traced = any(not ln.startswith("call") for ln in
                     (out / "done.txt").read_text().splitlines() if ln.strip())
        if traced:
            res["done tokens (status 0, lin4 RUN rows, lin4 END)"] = done_ok(out / "done.txt", ref)
        else:   # the tap is in the software simulation only (DK_SIM_TRACE): an RTL run has none
            na.append("done tokens (no trace: the done bus is tapped in the software "
                      "simulation only)")
    summ = dict(ln.split() for ln in (out / "summary.txt").read_text().splitlines())
    res["no deadlock"] = summ["deadlock"] == "0"
    if not real_attn:  # the stand-in d_qkv checks its inputs
        res["d_qkv inputs equal the trace"] = summ["qkv_mismatch"] == "0"  # (the real one: none)
    for k, v in res.items():
        print(f"{'EQUAL' if v else 'DIFFERS':8s} {k}")
    for k in na:
        print(f"{'N/A':8s} {k}")
    ok = all(res.values())
    print(f"SIM {'PASS' if ok else 'FAIL'}: {n} steps, tokens {[got['token'].get(s) for s in range(n)]}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
