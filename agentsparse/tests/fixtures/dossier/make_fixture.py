"""Regenerate the dossier fixture's records: ``python tests/fixtures/dossier/make_fixture.py``
(``--asic``: only the ASIC fixture's extra records, ``asic_records.jsonl``).

Every number here is synthetic (made up to exercise every link and tier); each record's
note says so. Measured-looking records are written directly; the projection records are
produced by the real ``agentsparse.project`` code path and then given fixed ids and
timestamps so the golden dossier stays stable. Then regenerate the golden file with
``ASP_UPDATE_GOLDEN=1 python -m pytest tests/test_dossier.py``.
"""

from __future__ import annotations

import json
from pathlib import Path

from agentsparse import project, results
from agentsparse.results import conventions

HERE = Path(__file__).parent
STUDY = HERE / "study"
NOTE = "synthetic fixture record"
SOURCE = {"commit": "f1x7ure", "dirty": False, "package": "0.2.0.dev0"}

_n = 0


def rec(link: str, tier: str, metrics: dict, *, role: str = "candidate",
        params: dict | None = None, unit: str | None = None, estimated: bool = False,
        ok: bool = True, tools: dict | None = None, workload: str | None = None,
        note: str = NOTE) -> dict:
    global _n
    _n += 1
    r = results.record(
        STUDY, link=link, tier=tier, metrics=metrics, role=role, params=params or {},
        unit=unit or ("passthrough" if role == "baseline" else "gather_unit"),
        estimated=estimated, ok=ok, tools=tools or {}, workload=workload, note=note)
    return fix(r)


def fix(r: dict) -> dict:
    global _n
    _n += 1
    r["id"] = f"20261101T10{_n // 60:02d}{_n % 60:02d}-{(_n * 2654435761) % 16**6:06x}"
    r["ts"] = f"2026-11-01T10:{_n // 60:02d}:{_n % 60:02d}-0500"
    r["source"] = dict(SOURCE)
    out = results.validate(r)
    bad = conventions.problems(out)
    assert not bad, (out["id"], bad)
    return out


def main() -> None:
    sim = {"verilator": "5.050", "cocotb": "2.1.0"}
    viv = {"vivado": "2023.2.2"}
    asic = {"yosys": "0.68", "openroad": "26Q3"}
    rows: list[dict] = []
    pts = [{"BLOCK": 1, "N": 4096}, {"BLOCK": 4, "N": 4096}]
    # function
    rows.append(rec("function", "sim_rtl", {"bit_exact": False, "vectors": 64}, params=pts[1],
                    tools=sim, ok=False, note="synthetic fixture record: a failed run"))
    for p in pts:
        rows.append(rec("function", "model", {"tests": (6, "count"), "passed": (6, "count")},
                        params=p, estimated=True, tools={"python": "3.12"}))
        cpe = 1.0 if p["BLOCK"] == 1 else 1.25
        rows.append(rec("function", "sim_rtl", {"bit_exact": True, "vectors": 64,
                                                "cycles_per_elem": cpe}, params=p, tools=sim))
    rows.append(rec("function", "sim_rtl", {"bit_exact": True, "vectors": 64,
                                            "cycles_per_elem": 1.25}, params=pts[1], tools=sim))
    rows.append(rec("function", "sim_gate", {"bit_exact": True, "vectors": 16}, params=pts[1],
                    tools=sim))
    # accuracy
    wl = "tinyllama-wikitext-8"
    rows.append(rec("accuracy", "eval", {"ppl": 7.91}, params=pts[1], workload=wl,
                    tools={"tmi": "0.2"}))
    rows.append(rec("accuracy", "eval", {"ppl": 7.72}, params=pts[1], workload=wl,
                    role="baseline", unit="dense", tools={"tmi": "0.2"}))
    # cost
    for p, lut in zip(pts, (410, 520), strict=True):
        fpga_p = {**p, "clk_mhz": 300.0}
        asic_p = {**p, "corner": "tt", "clk_mhz": 1000.0}
        rows.append(rec("cost", "est_fpga", {"lut": lut // 2, "ff": 300}, params=fpga_p,
                        estimated=True, tools={"yosys": "0.68"}))
        rows.append(rec("cost", "synth_fpga", {"lut": lut, "ff": 305, "wns_ns": 1.2},
                        params=fpga_p, tools=viv))
        rows.append(rec("cost", "route_fpga", {"lut": lut + 20, "ff": 305, "wns_ns": 0.8},
                        params=fpga_p, tools=viv))
        rows.append(rec("cost", "route_fpga", {"power_dyn_w": 0.031}, params=fpga_p,
                        workload="default-activity", tools=viv))
        rows.append(rec("cost", "synth_asic", {"area_um2": 1500.0 + lut, "wns_ps": 40.0},
                        params=asic_p, estimated=True, tools=asic))
        rows.append(rec("cost", "route_asic", {"area_um2": 1800.0 + lut, "wns_ps": 12.0,
                                               "fmax_mhz": 1100.0}, params=asic_p, tools=asic))
        rows.append(rec("cost", "route_asic", {"area_um2": 900.0, "wns_ps": 30.0,
                                               "fmax_mhz": 1250.0}, params=asic_p,
                        role="baseline", tools=asic))
    # behaviour: model, sim_rtl and card, each with the baseline at the same params
    beh = {
        1: ({"port_efficiency": 0.19, "requests": 4096, "beats_per_request": 1.0,
             "cycles": 21135, "bytes_read": 131072},
            {"port_efficiency": 0.98, "requests": 256, "beats_per_request": 16.0,
             "cycles": 4178, "bytes_read": 131072}),
        4: ({"port_efficiency": 0.71, "requests": 4096, "beats_per_request": 4.0,
             "cycles": 23139, "bytes_read": 524288},
            {"port_efficiency": 0.99, "requests": 1024, "beats_per_request": 16.0,
             "cycles": 16481, "bytes_read": 524288}),
    }
    for p in pts:
        cand, base = beh[p["BLOCK"]]
        for tier, scale in (("model", 1.0), ("sim_rtl", 1.04), ("fpga", 1.10)):
            est = tier == "model"
            tools = {"estimator": "hbm_pricing:axi3_hbm_pc_256"} if est else (
                sim if tier == "sim_rtl" else {"xrt": "2.16"})
            bparams = p if tier == "fpga" else {**p, "memory": "hbm_u280_banks2"}
            for role, m in (("candidate", cand), ("baseline", base)):
                cyc = round(m["cycles"] * scale)
                metrics = {"port_efficiency": round(m["port_efficiency"] / scale, 4),
                           "requests": m["requests"],
                           "beats_per_request": m["beats_per_request"], "cycles": cyc,
                           "bytes_read": m["bytes_read"]}
                if tier == "fpga":
                    metrics["time_us"] = round(cyc / 300.0, 3)
                    metrics["bit_exact"] = True
                rows.append(rec("behaviour", tier, metrics, params=bparams, role=role,
                                estimated=est, tools=tools))
    # projections, through the real code path
    for name, settings in (
        ("memory_bound_stream", {"channel_gbps": 19.2, "channels": 8}),
        ("request_pricing", {}),
        ("area_overhead", {"ref_area": 250000.0, "ref_name": "SRAM bank (synthetic)"}),
    ):
        projs, skipped = project.run(name, rows, settings=settings, dest=STUDY, record=False)
        assert projs and not skipped, (name, skipped)
        rows += [fix(r) for p in projs for r in p.records]
    projs, skipped = project.run("end_to_end_share", rows, settings={"share": 0.2},
                                 dest=STUDY, record=False)
    assert projs and not skipped, skipped
    rows += [fix(r) for p in projs for r in p.records]
    out = STUDY / "results" / "records.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r, separators=(",", ":")) + "\n" for r in rows))
    print(f"wrote {len(rows)} records to {out}")


ASIC_RECORDS = HERE / "asic_records.jsonl"


def asic() -> None:
    """The ASIC fixture's extra records (``asic_records.jsonl``): ASAP7 routed area and
    gate-level power at the study's 300 MHz target, the baseline beside each point, so the
    trade-off table has ASIC columns (the main fixture's ASIC records are at 1000 MHz and
    stay off the table). One area ratio sits inside the flow's stated spread. Appended to
    a copy of the main fixture by ``tests/test_dossier.py``; the main records are not
    touched, so their ids do not move."""
    global _n
    _n = 900  # ids apart from the main fixture's
    tools = {"yosys": "0.68", "openroad": "26Q3"}
    rows: list[dict] = []
    for block, area, power in ((1, 905.0, 0.0021), (4, 2350.0, 0.0034)):
        p = {"BLOCK": block, "N": 4096, "corner": "tt", "clk_mhz": 300.0}
        rows.append(rec("cost", "route_asic", {"area_um2": area, "wns_ps": (150.0, "ps"),
                                               "whs_ps": (5.0, "ps")}, params=p,
                        tools=tools))
        rows.append(rec("cost", "route_asic", {"area_um2": 900.0, "wns_ps": (160.0, "ps"),
                                               "whs_ps": (5.0, "ps")}, params=p,
                        role="baseline", tools=tools))
        rows.append(rec("cost", "route_asic", {"power_dyn_w": power}, params=p, tools=tools,
                        workload="default-activity"))
        rows.append(rec("cost", "route_asic", {"power_dyn_w": 0.0015}, params=p, tools=tools,
                        role="baseline", workload="default-activity"))
    ASIC_RECORDS.write_text("".join(json.dumps(r, separators=(",", ":")) + "\n"
                                    for r in rows))
    print(f"wrote {len(rows)} records to {ASIC_RECORDS}")


if __name__ == "__main__":
    import sys

    asic() if sys.argv[1:] == ["--asic"] else main()
