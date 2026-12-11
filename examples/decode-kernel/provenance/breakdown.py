#!/usr/bin/env python3
"""Provenance breakdown of a linked kernel: its resources (LUT, FF, BRAM tiles, DSP) and its
source lines by origin class (provenance/classes.toml), offline from a utilisation dump of the
link's checkpoint (provenance/dump_util.tcl, which opens it read-only).

    python provenance/breakdown.py DUMP_DIR --work WORK --xo KERNEL.xo --out OUT_PREFIX [--label L]

DUMP_DIR: dump_util.tcl's output (kernel_hier.rpt, design.rpt). WORK: the TAPA work directory
of the kernel (its graph.json names the HLS tasks). KERNEL.xo: the packed kernel the link took
(its Verilog is counted per class). Writes OUT_PREFIX.md (tables) and OUT_PREFIX.json.

Every cell of the kernel cell is counted once, at the deepest instance that holds it: the
instance's own resources are its total minus its children's totals. The instance's module is
put in the first class whose rule matches; no match is "unassigned", reported with its
modules. The platform (everything outside the kernel cell) is class G, apart from the pie.
A script run, not a record.
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import sys
import tomllib
import zipfile
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
RES = ("LUT", "FF", "BRAM", "DSP")


def norm(module: str) -> str:
    m = re.sub(r"^ulp_\w+?_\d+_\d+_", "", module.strip())   # the IP's prefix (ulp_dk_top_1_0_)
    m = re.sub(r"__parameterized\d+", "", m)
    m = re.sub(r"(__\d+|_HD\d+|__GU)+$", "", m)
    m = re.sub(r"_\d+$", "", m) if not re.search(r"_\d+ns_|_\d+s_", m) else m  # Vivado's uniquifier
    return m.strip()


def parse_hier(path: Path):
    """Rows of a hierarchical report_utilization: (depth, instance, module, resources)."""
    rows, cols = [], None
    for ln in path.read_text().splitlines():
        if not ln.startswith("|"):
            continue
        cells = [c for c in ln.split("|")[1:-1]]
        if len(cells) < 3:
            continue
        if cols is None:
            if "Instance" in cells[0]:
                cols = [c.strip() for c in cells]
            continue
        inst_raw = cells[0]
        depth = (len(inst_raw) - len(inst_raw.lstrip(" "))) // 2
        vals = {c: cells[i].strip() for i, c in enumerate(cols)}

        def num(name):
            v = vals.get(name, "0").split("(")[0].strip()
            try:
                return float(v)
            except ValueError:
                return 0.0
        r = {"LUT": num("Total LUTs"), "FF": num("FFs"),
             "BRAM": num("RAMB36") + num("RAMB18") / 2, "DSP": num("DSP Blocks")}
        rows.append((depth, inst_raw.strip(), vals.get("Module", "").strip(), r))
    if cols is None:
        raise SystemExit(f"{path}: no hierarchical table found")
    return rows


def own_resources(rows):
    """Each row's own resources (total minus its direct children's) with its path."""
    out, stack = [], []
    for i, (d, inst, mod, r) in enumerate(rows):
        while stack and stack[-1][0] >= d:
            stack.pop()
        path = "/".join([s[1] for s in stack] + [inst])
        out.append({"depth": d, "inst": inst, "path": path, "module": mod, "total": dict(r),
                    "own": dict(r), "parent": stack[-1][2] if stack else None})
        stack.append((d, inst, len(out) - 1))
    for e in out:
        if e["parent"] is not None:
            p = out[e["parent"]]
            for k in RES:
                p["own"][k] -= e["total"][k]
    return out


def design_totals(path: Path) -> dict:
    t = path.read_text()

    def num(label):
        m = re.search(r"^\|\s*" + re.escape(label) + r"\*?\s*\|\s*([\d.]+)", t, re.M)
        return float(m.group(1)) if m else 0.0
    return {"LUT": num("CLB LUTs"), "FF": num("CLB Registers"), "BRAM": num("Block RAM Tile"),
            "DSP": num("DSPs")}


class Rules:
    def __init__(self, cfg: dict, tasks: list[str]):
        self.cls = cfg["class"]
        self.tasks = sorted(tasks, key=len, reverse=True)
        self.task_study = {}
        for c in self.cls:
            if c["id"] == "A":
                for st, ts in c["study"].items():
                    for t in ts:
                        self.task_study[t] = st

    def task_of(self, m: str):
        for t in self.tasks:
            if m == t or m.startswith(t + "_"):
                return t
        return None

    def classify(self, module: str) -> tuple[str, str]:
        """(class id, sub-label: the study or the unit)."""
        m = norm(module)
        t = self.task_of(m)
        for c in self.cls:
            cid = c["id"]
            if cid == "F":
                if t and m != t and any(re.fullmatch(p, m[len(t) + 1:]) for p in c["task_suffix"]):
                    return "F", self.task_study.get(t, t)
                continue
            if cid == "A":
                if t:
                    return "A", self.task_study.get(t, f"? {t}")
                continue
            for p in c.get("modules", []):
                if re.fullmatch(p, m):
                    sub = ""
                    for st, ps in (c.get("study") or {}).items():
                        if any(re.fullmatch(q, m) for q in ps):
                            sub = st
                    return cid, sub
        return "unassigned", m


def count_lines(patterns, base: Path) -> int:
    n = 0
    for p in patterns:
        for f in glob.glob(str(base / p)):
            n += sum(1 for _ in open(f, errors="replace"))
    return n


def xo_lines(xo: Path, rules: Rules) -> dict:
    """Verilog / SystemVerilog lines in the packed .xo per class (each file by its first module)."""
    per = defaultdict(int)
    z = zipfile.ZipFile(xo)
    for n in z.namelist():
        if not n.endswith((".v", ".sv")):
            continue
        txt = z.read(n).decode(errors="replace")
        m = re.search(r"^\s*(?:\(\*.*?\*\)\s*)?module\s+(\w+)", txt, re.M)
        cid = rules.classify(m.group(1))[0] if m else "unassigned"
        per[cid] += txt.count("\n")
    return dict(per)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("dump", type=Path)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--xo", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--label", default="")
    ap.add_argument("--classes", type=Path, default=HERE / "classes.toml")
    a = ap.parse_args()
    cfg = tomllib.loads(a.classes.read_text())
    g = json.loads((a.work / "graph.json").read_text())
    tasks = list(g["tasks"][g["top"]]["tasks"])
    rules = Rules(cfg, tasks)
    rows = own_resources(parse_hier(a.dump / "kernel_hier.rpt"))
    kern = rows[0]["total"]
    by = defaultdict(lambda: dict.fromkeys(RES, 0.0))
    by_sub = defaultdict(lambda: dict.fromkeys(RES, 0.0))
    unassigned = defaultdict(lambda: dict.fromkeys(RES, 0.0))
    for e in rows:
        cid, sub = rules.classify(e["module"])
        for k in RES:
            by[cid][k] += e["own"][k]
            by_sub[(cid, sub)][k] += e["own"][k]
            if cid == "unassigned":
                unassigned[sub][k] += e["own"][k]
    # per task type: the kernel cell's direct children
    types = defaultdict(lambda: {"instances": 0, "LUT": 0.0, "FF": 0.0, "class": ""})
    top = next(e for e in rows if e["inst"] not in ("inst", "(inst)"))  # under the IP's two levels
    for e in rows:
        if e["depth"] == top["depth"] and not e["inst"].startswith("("):
            m = norm(e["module"])
            t = rules.task_of(m) or m
            ty = types[t]
            ty["instances"] += 1
            ty["LUT"] += e["total"]["LUT"]
            ty["FF"] += e["total"]["FF"]
            ty["class"] = rules.classify(t)[0]
    des = design_totals(a.dump / "design.rpt")
    plat = {k: des[k] - kern[k] for k in RES}
    names = {c["id"]: c["name"] for c in cfg["class"]}
    names["unassigned"] = "unassigned (no rule matched)"
    lines_w = {k: count_lines(v, STUDY) for k, v in cfg["lines"]["written"].items()}
    lines_x = xo_lines(a.xo, rules) if a.xo else {}
    order = ["A", "F", "B", "C1", "C2", "D", "E", "unassigned"]
    md = [f"# Provenance of the kernel cell {cfg['kernel_cell']}: {a.label}", "",
          f"Dump: {a.dump}; tasks from {a.work}/graph.json. Script run, not a record.", "",
          "| class | what | LUT | % | FF | % | BRAM tiles | DSP |", "|---|---|---|---|---|---|---|---|"]
    for cid in order:
        r = by.get(cid, dict.fromkeys(RES, 0.0))
        md.append(f"| {cid} | {names.get(cid, cid)} | {r['LUT']:,.0f} | {100 * r['LUT'] / kern['LUT']:.1f} | "
                  f"{r['FF']:,.0f} | {100 * r['FF'] / kern['FF']:.1f} | {r['BRAM']:,.1f} | {r['DSP']:,.0f} |")
    md.append(f"| | kernel total | {kern['LUT']:,.0f} | | {kern['FF']:,.0f} | | {kern['BRAM']:,.1f} | {kern['DSP']:,.0f} |")
    md.append(f"| G | platform (outside the kernel cell) | {plat['LUT']:,.0f} | | {plat['FF']:,.0f} | | {plat['BRAM']:,.1f} | {plat['DSP']:,.0f} |")
    md += ["", "By study / unit inside a class:", "", "| class | study or unit | LUT | FF | BRAM | DSP |", "|---|---|---|---|---|---|"]
    for (cid, sub), r in sorted(by_sub.items(), key=lambda x: (order.index(x[0][0]) if x[0][0] in order else 99, -x[1]["LUT"])):
        if cid == "unassigned":
            continue
        md.append(f"| {cid} | {sub or '-'} | {r['LUT']:,.0f} | {r['FF']:,.0f} | {r['BRAM']:,.1f} | {r['DSP']:,.0f} |")
    if unassigned:
        md += ["", "Unassigned modules:", ""] + [f"- {m}: {r['LUT']:,.0f} LUT, {r['FF']:,.0f} FF" for m, r in sorted(unassigned.items(), key=lambda x: -x[1]["LUT"])]
    md += ["", "Per task type (the kernel cell's direct children; a type's LUT is its whole subtree):", "",
           "| type | instances | LUT | FF | class of the type |", "|---|---|---|---|---|"]
    for t, ty in sorted(types.items(), key=lambda x: -x[1]["LUT"]):
        md.append(f"| {t} | {ty['instances']} | {ty['LUT']:,.0f} | {ty['FF']:,.0f} | {ty['class']} |")
    md += ["", "Source lines:", "", "| written source | lines |", "|---|---|"]
    md += [f"| {k} | {v:,} |" for k, v in lines_w.items()]
    if lines_x:
        md += ["", "| Verilog / SV in the packed .xo, by class | lines |", "|---|---|"]
        md += [f"| {k} | {v:,} |" for k, v in sorted(lines_x.items(), key=lambda x: order.index(x[0]) if x[0] in order else 99)]
    a.out.with_suffix(".md").write_text("\n".join(md) + "\n")
    a.out.with_suffix(".json").write_text(json.dumps({
        "label": a.label, "dump": str(a.dump), "kernel_total": kern, "platform": plat,
        "classes": {k: by[k] for k in by}, "by_study": {f"{c}:{s}": r for (c, s), r in by_sub.items()},
        "unassigned": unassigned, "task_types": types, "lines_written": lines_w,
        "lines_xo": lines_x}, indent=1, default=dict))
    print("\n".join(md[:16]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
