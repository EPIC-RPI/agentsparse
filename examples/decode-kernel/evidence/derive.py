#!/usr/bin/env python3
"""Every published number of the bitstream on the card, recomputed from the files in this
directory and from evidence/records.jsonl, written as numbers.csv (one row a number, with its
source). Nothing here runs a tool or the card.

    python evidence/derive.py            # writes evidence/numbers.csv, checks, prints a summary
    python evidence/derive.py --check    # the same, and exits 1 if a recomputed value differs
                                          # from the value published in the notes

Per-token figures are the steady state of the card runs with probes off:
(T(8 steps) - T(1 step)) / 7 for kernel time (the host's xrt start-to-done, `run.log`) and for
the kernel's free-running cycle counter (status word 111, `clk_cycles`, kernel contract 3.9;
words 112 to 117 the six phase kinds); dense 64k uses (T(7) - T(1)) / 6 (its 8th step is past
the dense tail limit). The kernel clock is cycles over time. See README.md.
"""
from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
N2 = "fe78d8d2b8863b8961b2bdd1796e4b29fb414d441d4066f70ca1d61c751e52ec"
CLK = "bf3a1d17095ecee063454a3dadc86211029ca86f67aa9052013f6c332d3e1cdd"
PHASES = ("EMBED", "ATTN", "OPROJ", "MLP", "DOWN", "HEAD")
W_STEPS, W_CLK, W_PH0 = 2, 111, 112
# the status block's K/V read counters (per port: beats and requests of each reader) and the
# two attn_rmux timing words, which are cycle counts, not reads
W_KV = range(33, 111)
W_RMUX_TIMING = (81, 82)

FIELDS = ["id", "group", "quantity", "condition", "value", "unit", "published", "status",
          "derivation", "source_files", "record_ids", "producer", "bitstream_sha256",
          "source_commit", "note"]


def kernel_s(d: Path) -> float:
    m = re.search(r"kernel ([0-9.e-]+) s", (d / "run.log").read_text())
    return float(m.group(1))


def words(d: Path) -> list[int]:
    return [int(ln.split()[1]) for ln in (d / "stat_words.txt").read_text().splitlines()]


def run_id(d: Path) -> str:
    f = d / "run_record.jsonl"
    return json.loads(f.read_text().splitlines()[0])["id"] if f.is_file() else ""


def steady(set_dir: Path, long: str, one: str) -> dict:
    a, b = set_dir / long, set_dir / one
    wa, wb = words(a), words(b)
    n = wa[W_STEPS] - wb[W_STEPS]
    dt = (kernel_s(a) - kernel_s(b)) / n
    dc = (wa[W_CLK] - wb[W_CLK]) / n
    ph = {p: (wa[W_PH0 + i] - wb[W_PH0 + i]) / n for i, p in enumerate(PHASES)}
    return {"ms": dt * 1e3, "tok_s": 1.0 / dt, "cyc": dc, "mhz": dc / dt / 1e6, "phases": ph,
            "files": [f"evidence/{set_dir.name}/{x}/{f}" for x in (long, one)
                      for f in ("run.log", "stat_words.txt")],
            "runs": [run_id(a), run_id(b)], "steps": n, "words": (wa, wb)}


def records() -> dict[str, dict]:
    out = {}
    for ln in (HERE / "records.jsonl").read_text().splitlines():
        r = json.loads(ln)
        if r.get("tools", {}).get("xclbin_sha256") == N2:
            out[r["workload"].split("/", 1)[1]] = r
    return out


def main() -> int:
    check = "--check" in sys.argv[1:]
    rows: list[dict] = []
    bad: list[str] = []

    def add(group, quantity, condition, value, unit, published, status, derivation, files,
            rec="", producer="", sha=N2, commit="", note="", tol=None):
        rid = f"{group}-{len([r for r in rows if r['group'] == group]) + 1:02d}"
        if (published not in ("", None) and tol is not None and value not in ("", None)
                and abs(float(value) - float(published)) > tol):
            bad.append(f"{rid} {quantity} {condition}: recomputed {value}, "
                       f"published {published}")
        rows.append({"id": rid, "group": group, "quantity": quantity, "condition": condition,
                     "value": value, "unit": unit, "published": published, "status": status,
                     "derivation": derivation, "source_files": "; ".join(files),
                     "record_ids": rec, "producer": producer, "bitstream_sha256": sha,
                     "source_commit": commit, "note": note})

    recs = records()
    n2 = HERE / "card_n2"
    clk = HERE / "card_clk"
    ff = HERE / "card_short"
    run_n2 = "evidence/scripts/n2_run.sh (asp xclbin run; card/l1b_read.py)"
    run_clk = "evidence/scripts/clk_run.sh (asp xclbin run)"
    commit_n2 = "7258d8c"
    ss = "steady state (T8 - T1)/7, probes off"

    # --- per-token cycles, time, clock, phases on N2 (the six calls of the main table) and the
    # previous (counter) bitstream beside them
    calls = [("dense16", "dense, context 16"), ("dense16k", "dense, context 16k"),
             ("sparse16k", "sparse budget 70, context 16k"),
             ("sparse16k_B140", "sparse budget 140, context 16k"),
             ("sparse64k", "sparse budget 70, context 64k"),
             ("sparse64k_B140", "sparse budget 140, context 64k")]
    pub_ms = {"dense16": (4.567, 5.274), "dense16k": (19.179, 20.916), "sparse16k": (6.565, 7.933),
              "sparse16k_B140": (7.679, 9.061), "sparse64k": (9.368, 14.192),
              "sparse64k_B140": (10.214, 14.728)}
    pub_cyc = {"dense16": (1347127, 1450414), "dense16k": (5656696, 5750573),
               "sparse16k": (1935782, 2181100), "sparse16k_B140": (2265232, 2492488),
               "sparse64k": (2762426, 3901452), "sparse64k_B140": (3012369, 4047869)}
    pub_attn = {"dense16": (179923, 283678), "dense16k": (4489425, 4583802),
                "sparse16k": (768519, 1014316), "sparse16k_B140": (1097976, 1325711),
                "sparse64k": (1595183, 2734642), "sparse64k_B140": (1845092, 2881089)}
    S: dict[str, dict] = {}
    P: dict[str, dict] = {}
    for c, cond in calls:
        s = S[c] = steady(n2, f"{c}_p0", f"{c}_n1")
        p = P[c] = steady(clk, f"{c}_p0", f"{c}_n1")
        der = f"{ss}; clk_cycles = status word 111"
        add("cycles", "cycles a token", cond, round(s["cyc"]), "cycles", pub_cyc[c][0], "derived",
            der, s["files"], "; ".join(s["runs"]), run_n2, commit=commit_n2, tol=1)
        add("cycles", "ms a token", cond, round(s["ms"], 3), "ms", pub_ms[c][0], "derived",
            f"{ss}; kernel time from run.log", s["files"], "; ".join(s["runs"]), run_n2,
            commit=commit_n2, tol=0.0006)
        add("cycles", "ATTN phase cycles a token", cond, round(s["phases"]["ATTN"]), "cycles",
            pub_attn[c][0], "derived", f"{ss}; clk_phase ATTN = status word 113", s["files"],
            "; ".join(s["runs"]), run_n2, commit=commit_n2, tol=1)
        add("previous", "cycles a token, previous (counter) bitstream", cond, round(p["cyc"]),
            "cycles", pub_cyc[c][1], "derived", der, p["files"], "; ".join(p["runs"]), run_clk,
            sha=CLK, commit="deedc5f (records; source l1b-clk)", tol=1)
        add("previous", "ms a token, previous (counter) bitstream", cond, round(p["ms"], 3), "ms",
            pub_ms[c][1], "derived", f"{ss}; kernel time from run.log", p["files"],
            "; ".join(p["runs"]), run_clk, sha=CLK, commit="deedc5f (records; source l1b-clk)",
            tol=0.0006)
        add("previous", "ATTN phase cycles a token, previous (counter) bitstream", cond,
            round(p["phases"]["ATTN"]), "cycles", pub_attn[c][1], "derived",
            f"{ss}; status word 113", p["files"], "; ".join(p["runs"]), run_clk, sha=CLK,
            commit="deedc5f (records; source l1b-clk)", tol=1)

    # --- rates by context (N2), every probe-off pair of the evidence set
    rate_calls = [("dense16", "dense, context 16", 219), ("dense2k", "dense, context 2k", 157),
                  ("dense4k", "dense, context 4k", 122), ("dense16k", "dense, context 16k", 52),
                  ("dense64k", "dense, context 64k (7-step prefix)", 16),
                  ("sparse2k", "sparse budget 70, context 2k", 171),
                  ("sparse4k", "sparse budget 70, context 4k", 168),
                  ("sparse16k", "sparse budget 70, context 16k", 152),
                  ("sparse64k", "sparse budget 70, context 64k", 107),
                  ("sparse4k_B140", "sparse budget 140, context 4k", ""),
                  ("sparse16k_B140", "sparse budget 140, context 16k", 130),
                  ("sparse64k_B140", "sparse budget 140, context 64k", 98)]
    mhz = []
    for c, cond, pub in rate_calls:
        long = "dense64k_s7p0" if c == "dense64k" else f"{c}_p0"
        s = S.get(c) or steady(n2, long, f"{c}_n1")
        S[c] = s
        mhz.append(s["mhz"])
        d = "(T7 - T1)/6" if c == "dense64k" else "(T8 - T1)/7"
        add("rate", "tokens a second", cond, round(s["tok_s"], 1), "tokens/s", pub, "derived",
            f"1 / ms a token; {d}, probes off", s["files"], "; ".join(s["runs"]), run_n2,
            commit=commit_n2, tol=0.6)
        if c not in pub_ms:
            add("rate", "ms a token", cond, round(s["ms"], 3), "ms", "", "derived",
                f"{d}, probes off", s["files"], "; ".join(s["runs"]), run_n2, commit=commit_n2)
    # our short-context runs (steady state at a prompt length) and the 1,024-step generations
    run_ff = "evidence/scripts/short_run.sh (asp xclbin run; card/l1b_read.py)"
    for c, cond, pub_ms_, pub_t in [("dense200", "dense, context 200", 4.708, 212.4),
                                    ("dense512", "dense, context 512", 4.991, 200.4),
                                    ("dense1024", "dense, context 1,024", 5.452, 183.4),
                                    ("sparse200", "sparse budget 70, context 200", 4.811, 207.8),
                                    ("sparse512", "sparse budget 70, context 512", 5.183, 192.9),
                                    ("sparse1024", "sparse budget 70, context 1,024", 5.645, 177.1)]:
        s = steady(ff, f"{c}_p0", f"{c}_n1")
        add("rate", "ms a token", cond, round(s["ms"], 3), "ms", pub_ms_, "derived",
            f"{ss}", s["files"], "; ".join(s["runs"]), run_ff, commit="a9ba1aa", tol=0.0006)
        add("rate", "tokens a second", cond, round(s["tok_s"], 1), "tokens/s", pub_t, "derived",
            f"1 / ms a token; {ss}", s["files"], "; ".join(s["runs"]), run_ff,
            commit="a9ba1aa", tol=0.06)
        mhz.append(s["mhz"])
    for c, cond, pub in [("dense164_1024", "dense, 1,024 steps from a 164-token prompt", 194.8),
                         ("dense615_1024", "dense, 1,024 steps from a 615-token prompt", 180.6)]:
        r = recs[c]
        t = r["metrics"]["kernel_us"]["value"] / 1e6
        add("rate", "tokens a second over the whole call", cond, round(1024 / t, 1), "tokens/s",
            pub, "sourced", "1,024 / kernel time of the one call (record metric kernel_us)",
            [f"evidence/card_short/{c}/run.log", "evidence/records.jsonl"], r["id"], run_ff,
            commit=r["source"]["commit"], tol=0.06)

    # --- ratios the notes state
    def ratio(a, b):
        return round(S[a]["ms"] / S[b]["ms"], 2)
    add("ratio", "sparse budget 70 over dense, rate", "context 16k",
        ratio("dense16k", "sparse16k"), "x", 2.92, "derived", "ms dense16k / ms sparse16k",
        ["(rows above)"], tol=0.006)
    add("ratio", "sparse budget 70 over dense, rate", "context 64k",
        round(S["dense64k"]["ms"] / S["sparse64k"]["ms"], 1), "x", 6.7, "derived",
        "ms dense64k (7-step prefix) / ms sparse64k", ["(rows above)"], tol=0.06)
    for c, cond, pub in [("sparse64k", "context 64k, sparse budget 70", 1.51),
                         ("sparse16k", "context 16k, sparse budget 70", 1.21),
                         ("dense16", "context 16, dense", 1.15)]:
        add("ratio", "previous bitstream over this one, ms a token", cond,
            round(P[c]["ms"] / S[c]["ms"], 2), "x", pub, "derived",
            "ms previous / ms this", ["(rows above)"], sha=f"{N2}; {CLK}", tol=0.006)
    add("ratio", "clock share of the speed-up", "this clock over the previous",
        round(S["dense16"]["mhz"] / P["dense16"]["mhz"], 3), "x", "", "derived",
        "MHz this / MHz previous (dense16); the notes say 'about 7 %' (275.0 to 294.9)",
        ["(rows above)"], sha=f"{N2}; {CLK}")
    add("ratio", "ATTN cycles saved at context 16 (dense16)", "measured against the prediction",
        round(P["dense16"]["phases"]["ATTN"] - S["dense16"]["phases"]["ATTN"]), "cycles",
        103755, "derived", "ATTN previous - ATTN this; the prediction (about 101k) is in the "
        "notes only", ["(rows above)"], sha=f"{N2}; {CLK}", tol=1,
        note="the notes write 'measured at 103.8k'; the predicted 101k has no committed source")

    # --- clock
    lo, hi = min(mhz[:12]), max(mhz[:12])
    add("clock", "kernel clock, measured", "mean over the 12 probe-off pairs of the main set",
        round(sum(mhz[:12]) / 12, 2), "MHz", 294.9, "derived",
        f"clk_cycles / kernel time per token, per call; range {lo:.2f} to {hi:.2f}",
        ["evidence/card_n2/*_p0, *_n1 (run.log, stat_words.txt)"], "", run_n2,
        commit=commit_n2, tol=0.1, note="the notes' 294.9 truncates the mean (294.96); "
        "'about 295 MHz' is the fair wording")
    add("clock", "kernel clock chosen by v++", "after timing failed by 0.002 ns at 300 MHz", 299.8,
        "MHz", 299.8, "sourced", "v++ AUTO-FREQ-SCALING-04 message",
        ["evidence/link/clock_from_link_log.txt"], "", "link/link_1b.sh (v++ --link)")
    add("clock", "DATA_CLK written in the xclbin and reported by xbutil", "", 299, "MHz", 299,
        "sourced", "integer MHz in the xclbin's clock table",
        ["evidence/link/clock_from_link_log.txt", "evidence/card_n2/xbutil_platform.txt"], "",
        "xbutil examine -r platform (read only)",
        note="a project note writes '.info says 299.8 MHz': the 299.8 is v++'s log; the "
        "xclbin's own clock table says 299")
    add("clock", "worst negative slack after route", "300 MHz target", -0.093, "ns", -0.093,
        "sourced", "Design Timing Summary", ["evidence/link/timing_summary.txt"], "",
        "Vivado report_timing_summary (v++ run)")
    add("clock", "worst negative slack of the netlist written to the bitstream",
        "after post-route phys_opt AggressiveExplore", -0.002, "ns", "", "sourced",
        "Design Timing Summary", ["evidence/link/timing_summary.txt"], "",
        "Vivado report_timing_summary (v++ run)",
        note="the earlier wording 'routed WNS -0.093 ns, v++ scaled to 299.8' is the pre-phys_opt figure")
    add("clock", "link wall time from placement", "v++ --from_step vpl.impl.place_design",
        "6:09:03", "h:m:s", "6 h 09", "sourced", "00:58:47 to 07:07:50 in stages.log",
        ["evidence/link/stages.log"], "", "link/link_1b.sh")

    # --- bit-exact calls on this bitstream
    compared = [r for k, r in recs.items() if r["ok"] and "refused" not in k]
    refused = [r for k, r in recs.items() if "refused" in k]
    add("exact", "card records on this bitstream", "evidence/records.jsonl", len(recs), "records",
        22, "sourced", "records whose tools.xclbin_sha256 is this bitstream's",
        ["evidence/records.jsonl"], "; ".join(r["id"] for r in recs.values()),
        "card/l1b_import.py", tol=0)
    add("exact", "calls equal to their reference, bit for bit", "every field l1b_read.py compares",
        len(compared), "calls", "", "sourced",
        "records with ok true and a reference comparison (all but the refused call)",
        ["evidence/records.jsonl", "evidence/card_n2/*/read.log", "evidence/card_short/*/read.log"],
        "; ".join(r["id"] for r in compared), "card/l1b_read.py", note="reference: the GPU "
        "mirror of the NumPy emulator (dk-export); the mirror was tied to the emulator on "
        "two calls, on earlier bitstreams")
    add("exact", "refused calls returning the expected status", "kv_cap 16 < pos0 + 1",
        len(refused), "calls", "", "sourced", "status word 1 after 72 sequencer trips",
        ["evidence/records.jsonl", "evidence/card_n2/refused/run.log"],
        "; ".join(r["id"] for r in refused), "card/l1b_import.py --expect-status 1")
    steps = sum(int(r["metrics"]["steps_checked"]["value"]) for r in compared)
    add("exact", "decode steps compared, all equal", "sum over the compared calls", steps, "steps",
        "", "sourced", "sum of metrics.steps_checked", ["evidence/records.jsonl"], "",
        "card/l1b_read.py")
    for k, cond, pub in [("dense164_1024", "1,024 steps from a 164-token prompt", 1024),
                         ("dense615_1024", "1,024 steps from a 615-token prompt", 1024),
                         ("sparse16k_256", "sparse 16k, 256 steps, probe 2", 256),
                         ("dense64k_s7", "dense 64k, first 7 steps (to position 65,534)", 7)]:
        r = recs[k]
        add("exact", "steps equal in one call", cond, int(r["metrics"]["steps_checked"]["value"]),
            "steps", pub, "sourced", "metrics.steps_checked of the record",
            ["evidence/records.jsonl"], r["id"], "card/l1b_read.py", commit=r["source"]["commit"],
            tol=0)
    same = 0
    for c, _ in calls:
        wa, wb = S[c]["words"][0], P[c]["words"][0]
        if all(wa[i] == wb[i] for i in W_KV if i not in W_RMUX_TIMING):
            same += 1
    add("exact", "calls whose K/V read counters equal the previous bitstream's",
        "probe-off 8-step runs of the six main calls", same, "calls", "", "derived",
        "status words 33 to 110 except the two attn_rmux timing words 81, 82",
        ["evidence/card_n2/*_p0/stat_words.txt", "evidence/card_clk/*_p0/stat_words.txt"],
        sha=f"{N2}; {CLK}", note="the notes state the same for the 7 compared probe-2 calls; "
        "their read-backs are not committed (the probe-off runs are)")

    # --- utilisation by group (routed): provenance classes and the device
    pj = json.loads((STUDY / "provenance" / "link_1b_n2" / "routed_breakdown.json").read_text())
    cls = dict(pj.get("classes") or {})
    cls["G"] = pj.get("platform") or {}
    tot = pj.get("kernel_total") or {}
    what = {"A": "HLS logic from agent-written C++", "F": "HLS operator and control templates",
            "B": "agent-written RTL units", "C1": "floorplan-inserted control",
            "C2": "framework cell library in the RTL units", "D": "TAPA templates",
            "E": "adopted open cells (pulp common_cells)", "G": "platform, outside the kernel"}
    for k in ("A", "F", "B", "C1", "C2", "D", "E", "G"):
        v = cls.get(k) or {}
        if not v:
            continue
        add("util", f"LUT of class {k}", what[k], int(v["LUT"]), "LUT", "", "sourced",
            "provenance/breakdown.py on the routed checkpoint",
            ["provenance/link_1b_n2/routed_breakdown.json"], "", "provenance/dump_util.tcl + "
            "breakdown.py")
    if tot:
        agent = sum((cls.get(k) or {}).get("LUT", 0) for k in ("A", "B", "C1", "C2"))
        add("util", "LUT of the kernel cell", "routed", int(tot["LUT"]), "LUT", "", "sourced",
            "provenance/breakdown.py", ["provenance/link_1b_n2/routed_breakdown.json"], "",
            "provenance/dump_util.tcl + breakdown.py")
        add("util", "agent-written share of the kernel's LUT", "classes A + B + C1 + C2",
            round(100 * agent / tot["LUT"], 1), "%", 78.7, "derived",
            "LUT(A+B+C1+C2) / kernel LUT", ["provenance/link_1b_n2/routed_breakdown.json"],
            note="78.7 % was measured on the first 1B bitstream (2f111f50); this is fe78d8d2's",
            tol=0.2)
        agent_f = agent + (cls.get("F") or {}).get("LUT", 0)
        add("util", "agent-written share with HLS templates counted with their C++",
            "classes A + F + B + C1 + C2", round(100 * agent_f / tot["LUT"], 1), "%", 85.1,
            "derived", "LUT(A+F+B+C1+C2) / kernel LUT",
            ["provenance/link_1b_n2/routed_breakdown.json"],
            note="85.1 % was the first bitstream's", tol=0.5)
    util = (HERE / "link" / "util_routed.txt").read_text().splitlines()
    for lab in ("CLB LUTs", "CLB Registers", "Block RAM Tile", "DSPs"):
        ln = next(x for x in util if x.startswith(f"| {lab}"))
        c = [x.strip() for x in ln.split("|")[1:-1]]
        add("util", f"device {lab}, used", "routed, whole device (platform and kernel)", c[1],
            "count", "", "sourced", f"report_utilization; {c[5]} % of {c[4]}",
            ["evidence/link/util_routed.txt"], "", "Vivado report_utilization (v++ run)")
    info = (HERE / "card_n2" / "xclbin_info.txt").read_text()
    m = re.search(r"resources \(routed, dynamic region\): LUT ([\d,]+), REG ([\d,]+), "
                  r"BRAM ([\d,]+), DSP ([\d,]+)", info)
    if m:
        add("util", "dynamic region LUT / REG / BRAM / DSP", "routed, as asp xclbin info reads it",
            "/".join(x.replace(",", "") for x in m.groups()), "count", "", "sourced",
            "asp xclbin info", ["evidence/card_n2/xclbin_info.txt"], "", "asp xclbin info")

    # --- numbers in the notes with no committed source (kept as rows, not carried)
    for q, cond, pub, note in [
        ("approximate floor, ms a token", "dense 16 / 16k B70 / 64k B70 / dense 16k",
         "4.0 / 4.29 / 4.62 / 7.60", "derived in the notes (every weight and K/V byte read once, "
         "one beat a cycle a port); no committed script computes it"),
        ("K/V ports busy share of the attention phase", "previous bitstream, 64k", "7 %",
         "from per-unit busy words and a K/V beat count in the notes; the computation is not "
         "committed"),
        ("attention cycles a token by cause", "64k B70: centroid read / selection / page reads / "
         "held responses / frame supply / unexplained", "524k / 273k / 219k / 133k / 124k / 239k",
         "engine rows simulated on the card's own frames (a scratch run kept outside the "
         "repository); not committed"),
        ("candidate pages a ranked frame", "16k / 64k", "1,019 / 4,091",
         "stated in the notes from simulation; not committed"),
        ("predicted ATTN saving at context 16", "first revision round", "about 101k cycles",
         "a builder's derived estimate quoted in the notes; no committed derivation"),
        ("predicted ms a token at 64k", "selection rewrite", "9.9 to 10.3 ms",
         "an estimate quoted in the notes; no committed derivation"),
        ("top-K list design, cycles a token at 64k", "scratch run on the card's frames",
         "about 192k", "designed, not built; scratch evidence only"),
    ]:
        add("unsourced", q, cond, "", "", pub, "unsourced", "", [], note=note)

    out = HERE / "numbers.csv"
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    by = {}
    for r in rows:
        by[r["status"]] = by.get(r["status"], 0) + 1
    summary = ", ".join(f"{k} {v}" for k, v in sorted(by.items()))
    print(f"{len(rows)} rows -> {out.relative_to(STUDY)}: {summary}")
    # the as-run derivations (computed by hand on the day) must agree with this script
    asrun = json.loads((n2 / "clock_split.as_run.json").read_text())
    for c, v in asrun.items():
        if c in S and abs(S[c]["cyc"] - v["cyc_tok"]) > 1e-6:
            bad.append(f"as-run clock_split {c}: {v['cyc_tok']} against {S[c]['cyc']}")
    for b in bad:
        print("DIFFERS:", b)
    return 1 if (check and bad) else 0


if __name__ == "__main__":
    sys.exit(main())
