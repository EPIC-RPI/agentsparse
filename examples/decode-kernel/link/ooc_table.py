"""The out-of-context syntheses of a directory (ooc_tasks.tcl, ooc_rtl.tcl) as a table: per task
LUT, FF, BRAM18, DSP and the worst slack at 300 MHz with the ports untimed. Scratch output,
not records.
    python link/ooc_table.py OOC_DIR"""
import re, sys, pathlib
d = pathlib.Path(sys.argv[1])
order = [l.split()[0] for l in (d / 'done.txt').read_text().splitlines()]
print("| Task | LUT | FF | BRAM18 | DSP | WNS ns (ports untimed) |\n|---|---|---|---|---|---|")
for t in order:
    if (d / t / 'FAILED.txt').is_file():
        print(f"| `{t}` | FAILED: {(d / t / 'FAILED.txt').read_text().strip()[:90]} |"); continue
    u = (d / t / 'util.rpt').read_text()
    def num(label):
        m = re.search(r"^\|\s*" + re.escape(label) + r"\*?\s*\|\s*([\d.]+)", u, re.M)
        return float(m.group(1)) if m else 0.0
    tm = (d / t / 'timing.rpt').read_text()
    m = re.search(r"WNS\(ns\).*?\n\s*-+.*?\n\s*(-?[\d.]+)", tm, re.S)
    print(f"| `{t}` | {int(num('CLB LUTs'))} | {int(num('CLB Registers'))} | {int(2*num('Block RAM Tile'))} | {int(num('DSPs'))} | {m.group(1) if m else '?'} |")
