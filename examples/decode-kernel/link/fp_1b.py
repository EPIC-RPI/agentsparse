#!/usr/bin/env python3
"""The 1B decode kernel's floorplan in link 4's shape, in one command: solve, then apply.

    fp_1b.py WORK AREAS --connectivity LINK.ini --out DIR [--cap 0.80] [--dry-run]
             [--floorplan FLOORPLAN.json]

--floorplan applies a solved floorplan instead of solving (copied to DIR/solve/floorplan.json;
added 2026-12-02): the solver's optimum is not unique (CBC returned a different equal-cost
split of the upper halves for the same inputs), so the exact floorplan of a link is
reproduced only from its own solution (link/link_1b_n2/floorplan.json for the bitstream on
the card).

The applied floorplan records the digest of the task graph it was solved with, and asp
floorplan apply refuses another graph. A regenerated TAPA work directory's graph.json differs
from the original only in the include paths of its cflags (the clone's and the work
directory's locations), so a floorplan given with a sidecar FLOORPLAN.graph-norm.sha256 is
checked against the work directory's graph with those path prefixes normalised (graph_norm):
equal, the copy's graph record is rebased on the work directory's graph.json (the original
record kept as "rebased_from"); different, fp_1b.py stops (a real graph difference). Without a
sidecar the floorplan is copied as it is and apply makes its own check.

Shape (2026-11-28, rows r1-r6 on the l1b-x graph):
  - SLR0, one slot (--whole-slr 0): the memory side. The tasks with a memory port go there
    by rule 2 (never pinned here), plus the memory-side glue and control named in MEM.
  - SLR1: the lane cluster (fork, lanes, collector, lin4_dec): 22 weight streams arrive
    from SLR0, and only xq (d_quant -> lin4_dec) and acc (collector -> d_rscale) cross 1|2.
  - SLR2: the element chain (every d_*), the small-buffer clients and their arbiters, the
    command fan-out and done fan-in (K_demux, K_merge) and the sequencer (K_seq).
  - SLR1|SLR2 free: the attention tasks (one attention task fills SLR1's
    room: the chain does not fit beside the lanes, 201k LUT against 193k at 85 %).
  - Each xa_* glue component (xa_ tasks joined by streams) is grouped with its widest
    non-glue neighbour (d_qkv for the K/V merge, ack split and fan; a request packer with
    its client) and takes that neighbour's pin, so it lands in the same half.
  - A rule that matches no task is skipped and said: the graph may lose or gain tasks
    (the small-buffer split removes xa_sbq_pack / xb_sbq_unpack, adds sb_arb_*).
  - K_stat_sb goes to SLR0 when it talks to a task with a memory port (the sb_rw server),
    else with the arbiters above.

Upper halves capped at each of --cap in turn (default 0.80, then 0.85); then asp floorplan
apply (--reset-tree task, --ctrl-hs for the five RTL task modules, CTRL_HS) into DIR/apply,
and DIR/summary.md: slots, crossings per half with the crossings arriving from SLR0,
bundles over 600, warnings.
"""
from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _asp_src() -> str:
    """The framework checkout: ASP_SRC, else the one this interpreter imports agentsparse from."""
    if os.environ.get("ASP_SRC"):
        return os.environ["ASP_SRC"]
    import agentsparse
    return str(Path(agentsparse.__file__).resolve().parent.parent)


ASP_SRC = _asp_src()
PY = os.environ.get("ASP_PYTHON", sys.executable)
# The occupancy calibration (dk-skel2's link 4, routed, met 300 MHz): asp fit link's
# phys_regions.tsv of that link and the floorplan it was built from, committed beside this
# script (link/link_1b_n2/cal/README.md); CAL_LINK / CAL_FP override.
CAL_LINK = os.environ.get("CAL_LINK", str(HERE / "link_1b_n2" / "cal"))
CAL_FP = os.environ.get("CAL_FP", str(HERE / "link_1b_n2" / "cal" / "floorplan.json"))
SHELL = "xilinx_u280_gen3x16_xdma_1_202211_1"
CORES = os.environ.get("ASP_FP_CORES")  # unset: the caller's own affinity (taskset) holds
# the RTL tasks of the 1B (asp export rtl --wrap tapa, mode call: ap_ready = ap_start in IDLE,
# ap_done one cycle, no ap_continue), the handshake asp_fp_ctrl_local assumes; named so that
# apply accepts them outside the control SLR when the work directory declares them custom RTL
CTRL_HS = ["attn_task", "lin4_dec", "lin4_fork", "lin4_lane", "lin4_coll"]

# (pin name, globs, slots); first match wins; tasks with a memory port are left to rule 2
MEM = ("mem", ["attn_rmux_*", "kv_app_*", "K_scan_*", "K_fan_*", "K_mrg_app_*", "xb_*"], "SLR0")
LANES = ("lanes", ["lin4_fork_*", "lin4_lane_*", "lin4_coll_*", "lin4_dec_*"], "SLR1")
# the command fan-out and done fan-in go with the units they command (r7: K_merge in SLR1
# took 1,943 wires of done streams across 1|2); the sequencer with them (its only partners)
CHAIN = ("chain", ["d_*", "p_wr_sb_*", "r_rd_sb_*", "e_rd_sb_*", "g_rd_sb_*", "t_rd_sb_*",
                   "sb_arb_*", "K_merge_*", "K_demux_*", "K_seq_*"], "SLR2")
UP = ("up", ["*"], "SLR1|SLR2")  # everything left (the attention tasks)
GLUE = "xa_*"


def glue_modules(work: Path) -> frozenset[str]:
    """The xa_/xb_ glue task modules: small HLS tasks whose HLS estimate is their own (no
    out-of-context run), accepted with --hls-area unless the areas file sizes them."""
    g = json.loads((work / "graph.json").read_text())
    return frozenset(m for m in g["tasks"][g["top"]]["tasks"] if m.startswith(("xa_", "xb_")))


def load(work: Path, areas: Path, conn_file: Path):
    sys.path.insert(0, ASP_SRC)
    from agentsparse.floorplan import graph as gm

    g = gm.from_tapa(work, json.loads(areas.read_text()), hls_ok=glue_modules(work))
    conn = gm.parse_connectivity(conn_file.read_text())
    return g, conn


def plan(g, conn):
    tasks = sorted(g["tasks"])
    ported = {t for t in tasks if any(p["name"] in conn for p in g["tasks"][t].get("ports") or [])}
    nbr: dict[str, dict[str, int]] = {t: {} for t in tasks}
    for f in g["fifos"].values():
        a, b, w = f["from"], f["to"], int(f["width"])
        nbr[a][b] = nbr[a].get(b, 0) + w
        nbr[b][a] = nbr[b].get(a, 0) + w
    notes = []
    where: dict[str, str] = {}

    def take(rule, t):
        if t not in where and t not in ported:
            where[t] = rule[0]

    # K_stat_sb: with the sb_rw server below when it talks to it, else above with the arbiter
    for t in tasks:
        if fnmatch.fnmatchcase(t, "K_stat_sb_*"):
            take(MEM if any(n in ported for n in nbr[t]) else CHAIN, t)
    # glue components, each with its widest non-glue (and not memory-side) neighbour
    glue = [t for t in tasks if fnmatch.fnmatchcase(t, GLUE)]
    seen: set[str] = set()
    groups = []
    for t in glue:
        if t in seen:
            continue
        comp, todo = set(), [t]
        while todo:
            x = todo.pop()
            if x in comp:
                continue
            comp.add(x)
            todo += [n for n in nbr[x] if fnmatch.fnmatchcase(n, GLUE)]
        seen |= comp
        out: dict[str, int] = {}
        for x in comp:
            for n, w in nbr[x].items():
                if n not in comp and not fnmatch.fnmatchcase(n, "xb_*") and n not in ported:
                    out[n] = out.get(n, 0) + w
        if not out:
            notes.append(f"glue {sorted(comp)}: no partner above, left free")
            continue
        partner = max(out, key=lambda n: out[n])
        groups.append(sorted(comp) + [partner])
    rules = [MEM, LANES, CHAIN, UP]
    for rule in rules:
        hit = 0
        for pat in rule[1]:
            m = [t for t in tasks if fnmatch.fnmatchcase(t, pat)]
            if not m:
                notes.append(f"rule {rule[0]}: {pat} matches no task (skipped)")
            for t in m:
                if t in seen:  # glue: its partner's pin, below
                    continue
                if t not in where and t not in ported:
                    where[t] = rule[0]
                    hit += 1
    for grp in groups:
        p = where.get(grp[-1])
        for x in grp[:-1]:
            where[x] = p or "up"
    slots = {r[0]: r[2] for r in rules}
    pins = []
    for name in [r[0] for r in rules]:
        ts = sorted(t for t, r in where.items() if r == name)
        if ts:
            pins.append(f"{name}:{','.join(ts)}={slots[name]}")
    return pins, [",".join(gp) for gp in groups], notes, ported


def graph_norm(graph_json: Path) -> str:
    """sha256 of a TAPA graph.json with the location prefixes of its -I cflags normalised
    (everything up to the study directory dk-seq/ and up to the unit exports units_np22/):
    equal for two compiles of the same sources in different directories."""
    g = json.loads(graph_json.read_text())
    flags = []
    for c in g.get("cflags", []):
        c = re.sub(r"^(-I).*?/units_np22/", r"\1<units>/", c)
        flags.append(re.sub(r"^(-I).*?/dk-seq/", r"\1<study>/", c))
    g["cflags"] = flags
    return hashlib.sha256(json.dumps(g, sort_keys=True, separators=(",", ":")).encode()
                          ).hexdigest()


def given_floorplan(src: Path, work: Path, dst: Path) -> None:
    """Copy a solved floorplan to dst; with a sidecar <src>.graph-norm.sha256, check the work
    directory's graph against it and rebase the copy's graph record (module docstring)."""
    side = src.with_name(src.name + ".graph-norm.sha256")
    if not side.is_file():
        shutil.copyfile(src, dst)
        print(f"solve: none, the floorplan given ({src}); no graph sidecar: apply checks it")
        return
    want = side.read_text().split()[0]
    gj = work / "graph.json"
    got = graph_norm(gj)
    if got != want:
        raise SystemExit(f"the task graph {gj} is not the one {src} was solved with "
                         f"(normalised digest {got}, expected {want}): a real graph "
                         "difference, solve again or find it")
    fp = json.loads(src.read_text())
    rec = fp.setdefault("inputs", {}).get("graph") or {}
    fp["inputs"]["graph"] = {"path": str(gj),
                             "sha256": hashlib.sha256(gj.read_bytes()).hexdigest(),
                             "rebased_from": rec, "graph_norm_sha256": got}
    dst.write_text(json.dumps(fp, indent=1) + "\n")
    print(f"solve: none, the floorplan given ({src}); task graph equal to the one it was "
          f"solved with but for cflags paths (normalised {got[:16]}): graph record rebased")


def run(cmd, log: Path) -> int:
    with open(log, "w") as fh:
        pre = ["nice", "-n", "19"] + (["taskset", "-c", CORES] if CORES else [])
        return subprocess.call([*pre, *cmd], stdout=fh,
                               stderr=subprocess.STDOUT,
                               env={**os.environ, "PYTHONPATH": ASP_SRC})


def summary(out: Path, g) -> str:
    sys.path.insert(0, ASP_SRC)
    from agentsparse.floorplan import solve

    fp = json.loads((out / "solve" / "floorplan.json").read_text())
    cap, hw = fp["half_boundary_capacity"], fp["half_boundary_wires"]
    arr = fp.get("whole_arrivals", {})
    lines = ["| slot | tasks | task LUT | non-task LUT | predicted occupancy |",
             "|---|---|---|---|---|"]
    for n, u in fp["slot_use"].items():
        lines.append(f"| {n} | {u['tasks']} | {u['area']['LUT']:,} | {u.get('nontask_lut', 0):,} | "
                     f"{100 * (u['occupancy'] or 0):.0f} % |")
    lines += ["",
              "| boundary | FIFO wires | share of usable | from whole SLR0 | widest at one task |",
              "|---|---|---|---|---|"]
    for b, n in hw.items():
        lines.append(f"| {b} | {n:,} | {100 * n / cap[b]:.0f} % | {arr.get(b, 0):,} | "
                     + ", ".join(f"{t} {x:,}" for t, x in fp["bundles"].get(b, [])[:3]) + " |")
    for s in range(fp["grid"]["slrs"] - 1):
        k = f"{s}-{s + 1}"
        t = sum(hw.get(k + h, 0) for h in ("", "L", "R"))
        lines.append(f"\nSLR{s}|{s + 1} total: {t:,} wires, {100 * t / cap[k]:.0f} % of the "
                     f"usable {cap[k]:,}"
                     + (" (link 4 met 300 MHz at 6,729, 52 %)" if s == 0 else ""))
    wide = [(b, t, n) for b, rows in fp["bundles"].items() for t, n in rows
            if n > solve.BUNDLE_WARN]
    lines += ["", "bundles over 600: "
              + (", ".join(f"{t} {n:,} ({b})" for b, t, n in wide) or "none"),
              "", "slots by task:", ""]
    by: dict[str, list[str]] = {}
    for i, s in sorted(fp["slot"].items()):
        by.setdefault(s, []).append(i)
    lines += [f"- {s}: {', '.join(v)}" for s, v in sorted(by.items())]
    lines += ["", "warnings:", ""] + [f"- {w}" for w in fp["warnings"]]
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("work", type=Path, help="TAPA work directory (read only)")
    ap.add_argument("areas", type=Path, help="task areas (tasks.json form)")
    ap.add_argument("--connectivity", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cap", default="0.80,0.85",
                    help="upper-half caps to try in order, first fit kept (default 0.80,0.85)")
    ap.add_argument("--dry-run", action="store_true", help="print the pins and commands only")
    ap.add_argument("--floorplan", type=Path,
                    help="a solved floorplan.json to apply as it is (no solve)")
    a = ap.parse_args()
    g, conn = load(a.work, a.areas, a.connectivity)
    pins, groups, notes, ported = plan(g, conn)
    a.out.mkdir(parents=True, exist_ok=True)
    plat = str(Path(ASP_SRC) / "agentsparse/flow/data/fit_u280_region.json")
    base = [PY, "-m", "agentsparse.cli", "floorplan", "solve", "--platform", plat, "--tapa",
            str(a.work), "--areas", str(a.areas), "--connectivity", str(a.connectivity),
            "--shell", SHELL, "--out", str(a.out / "solve"), "--slots", "half", "--whole-slr",
            "0", "--no-balance", "--occupancy-from", CAL_LINK, "--calibration-floorplan",
            CAL_FP, "--rw-ports", "kv_mem,sb_rw", "--search-s", "300"]
    base += [x for m in sorted(glue_modules(a.work)) for x in ("--hls-area", m)]
    base += [x for p in pins for x in ("--pin", p)] + [x for gp in groups for x in ("--group", gp)]
    plan_doc = {"pins": pins, "groups": groups, "notes": notes,
                "memory_port_tasks": sorted(ported)}
    (a.out / "plan.json").write_text(json.dumps(plan_doc, indent=1) + "\n")
    for n in notes:
        print(f"note: {n}")
    caps = [] if a.floorplan else [float(c) for c in a.cap.split(",")]
    if a.floorplan:
        (a.out / "solve").mkdir(parents=True, exist_ok=True)
        given_floorplan(a.floorplan, a.work, a.out / "solve" / "floorplan.json")
    for cap in caps:
        cmd = base + [x for h in ("SLR1L", "SLR1R", "SLR2L", "SLR2R")
                      for x in ("--max-occupancy", f"{h}={cap}")]
        (a.out / "solve.cmd").write_text(" ".join(map(repr, cmd)) + "\n")
        if a.dry_run:
            print(" ".join(cmd))
            return 0
        rc = run(cmd, a.out / f"solve.cap{cap}.log")
        print(f"solve at upper-half cap {cap}: rc {rc} ({a.out / f'solve.cap{cap}.log'})")
        if rc == 0:
            break
    else:
        if caps:
            return 2
    acmd = [PY, "-m", "agentsparse.cli", "floorplan", "apply", str(a.work), "--floorplan",
            str(a.out / "solve" / "floorplan.json"), "--out", str(a.out / "apply"), "--platform",
            plat, "--connectivity", str(a.connectivity), "--reset-tree", "task"]
    acmd += [x for m in CTRL_HS for x in ("--ctrl-hs", m)]
    subprocess.call(["rm", "-rf", str(a.out / "apply")])
    rc = run(acmd, a.out / "apply.log")
    print(f"apply: rc {rc} ({a.out / 'apply.log'})")
    if rc:
        return 2
    (a.out / "summary.md").write_text(summary(a.out, g))
    print(f"summary: {a.out / 'summary.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
