"""The ``stall`` step of ``asp regress`` (hls flavor, ``study.toml [stall]``): the stall
check (run.py) on the RTL Vitis HLS generated for the point, once a vector case, its
inputs and expected outputs the words the study's C testbench wrote under
``build/<point>/vectors/stall/<case>/`` (``hls_tb::stall_stream``, ``stall_scalar``);
one result for the point, which the step records (link ``function``, tier ``sim_rtl``,
harness ``stall``).

Why a step: a deadlock that needs two dataflow processes running at once against a
bounded FIFO passes C simulation and every other record of an hls study; the check finds
it in seconds, and a check that is not a step leaves the study reading green (2026-11-29,
a fresh user's two-task design).

``[stall]`` keys (all optional; :data:`DEFAULTS`): ``stall``, ``seeds``, ``calls``,
``watchdog``, ``max_cycles``, ``gates``, ``frames`` as ``asp harness stall`` takes them;
``producers`` (lists of input streams one writer feeds, round robin, or tables
``{streams = [...], order = "FILE"}``, FILE a stream name a word, looked for in each
case's directory first, then in the study); ``scalars`` (values of scalars the testbench
wrote no file for); ``streams`` (stream name -> the file stem the testbench used, where
they differ); ``spec`` (an interface description, where the port names are not
recognised); ``cases`` (the vector cases to run; default every one).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from . import report, run
from .ports import StallError

HARNESS = "stall"  # the records' harness field: a check of the design, no landing spot
DEFAULTS: dict[str, Any] = {"stall": 0.3, "seeds": [1], "calls": 1, "watchdog": 2000,
                            "max_cycles": 1_000_000, "gates": [], "frames": {},
                            "producers": [], "scalars": {}, "streams": {}, "spec": None,
                            "cases": None}
NO_VECTORS = ("the C testbench wrote no stall vectors (build/<point>/vectors/stall/<case>/): "
              "call hls_tb::stall_stream(dir, \"<stream>\", words, width) for every stream "
              "of the top, and hls_tb::stall_scalar(dir, \"<scalar>\", value) for every "
              "scalar, in its run_case (#include \"hls_tb_stall.h\", the package's)")


def _ints(v: Any, what: str) -> list[int]:
    if not isinstance(v, list) or not v or not all(isinstance(x, int) for x in v):
        raise StallError(f"[stall] {what} must be a list of integers")
    return list(v)


def config(raw: dict[str, Any]) -> dict[str, Any]:
    """``[stall]`` of study.toml with the defaults filled in; StallError on a key it does
    not know or a value of the wrong kind."""
    if not isinstance(raw, dict):
        raise StallError("[stall] must be a table")
    unknown = sorted(set(raw) - set(DEFAULTS))
    if unknown:
        raise StallError(f"[stall] does not know {', '.join(unknown)} (keys: "
                         f"{', '.join(DEFAULTS)})")
    cfg = {**DEFAULTS, **raw}
    if not isinstance(cfg["stall"], int | float) or isinstance(cfg["stall"], bool):
        raise StallError("[stall] stall must be a probability (0 to 0.95)")
    cfg["stall"] = float(cfg["stall"])
    cfg["seeds"] = _ints(cfg["seeds"], "seeds")
    for k in ("calls", "watchdog", "max_cycles"):
        if not isinstance(cfg[k], int) or isinstance(cfg[k], bool) or cfg[k] < 1:
            raise StallError(f"[stall] {k} must be a positive integer")
    if not isinstance(cfg["gates"], list) or not all(isinstance(g, str) for g in cfg["gates"]):
        raise StallError('[stall] gates must be a list like ["auto", "cmd:done:1"]')
    for k in ("frames", "scalars", "streams"):
        if not isinstance(cfg[k], dict):
            raise StallError(f"[stall] {k} must be a table")
    if not all(isinstance(v, int) for v in [*cfg["frames"].values(), *cfg["scalars"].values()]):
        raise StallError("[stall] frames and scalars take integers")
    if not all(isinstance(v, str) for v in cfg["streams"].values()):
        raise StallError("[stall] streams maps a stream to a file stem (a string)")
    prods = []
    for p in cfg["producers"] if isinstance(cfg["producers"], list) else [None]:
        if isinstance(p, list):
            p = {"streams": p}
        depth = p.get("depth", run.PRODUCER_DEPTH) if isinstance(p, dict) else None
        if (not isinstance(p, dict) or set(p) - {"streams", "order", "depth"}
                or not isinstance(p.get("streams"), list) or len(p["streams"]) < 2
                or not all(isinstance(x, str) for x in p["streams"])
                or not isinstance(p.get("order", ""), str)
                or not isinstance(depth, int) or isinstance(depth, bool) or depth < 0):
            raise StallError('[stall] producers: a list of producers, each a list of two or '
                             'more input streams (round robin, channels '
                             f'{run.PRODUCER_DEPTH} words deep) or {{ streams = [...], order '
                             '= "FILE", depth = N }')
        prods.append({"streams": list(p["streams"]), "order": p.get("order"),
                      "depth": depth})
    cfg["producers"] = prods
    if cfg["spec"] is not None and not isinstance(cfg["spec"], str):
        raise StallError("[stall] spec is a path (an interface description, JSON)")
    if cfg["cases"] is not None and (not isinstance(cfg["cases"], list) or not all(
            isinstance(c, str) for c in cfg["cases"])):
        raise StallError("[stall] cases is a list of vector case names")
    return cfg


def cases(vec: Path, only: list[str] | None) -> list[Path]:
    """The case directories under ``vec/stall`` (in cases.txt's order where it lists
    them), or those named in ``only``. Without ``only`` every case cases.txt lists must
    have written its words once any did: a case the testbench skipped would pass the step
    unchecked (since 2026-11-29)."""
    root = vec / "stall"
    found = {d.name: d for d in sorted(root.iterdir()) if d.is_dir()} if root.is_dir() else {}
    listed, every = [], []
    if (vec / "cases.txt").is_file():
        every = (vec / "cases.txt").read_text().split()
        listed = [c for c in every if c in found]
    order = listed + [c for c in found if c not in listed]
    skipped = [c for c in every if c not in found]
    if only is None and found and skipped:
        raise StallError(f"the C testbench wrote no stall vectors for case(s) "
                         f"{', '.join(skipped)} (it wrote them for {', '.join(order)}): "
                         "every case's run_case calls hls_tb::stall_stream, or [stall] "
                         "cases names the cases to run")
    if only is not None:
        missing = [c for c in only if c not in found]
        if missing:
            raise StallError(f"[stall] cases: no stall vectors for {', '.join(missing)} "
                             f"(written: {', '.join(order) or 'none'})")
        order = [c for c in order if c in only]
    return [found[c] for c in order]


def case_inputs(case: Path, cfg: dict[str, Any]
                ) -> tuple[dict[str, Path], dict[str, int]]:
    """The stream files (by stream name) and scalar values of one case: the testbench's
    files, ``[stall] streams`` renaming, ``[stall] scalars`` for scalars it wrote no
    file for."""
    files = {p.stem: p for p in sorted(case.glob("*.hex"))}
    renamed = {f for f in cfg["streams"].values()}
    streams = {n: p for n, p in files.items() if n not in renamed}
    for name, stem in cfg["streams"].items():
        if stem not in files:
            raise StallError(f"[stall] streams {name} = {stem!r}: no {stem}.hex in {case}")
        streams[name] = files[stem]
    scalars = dict(cfg["scalars"])
    for p in sorted(case.glob("*.scalar")):
        try:
            scalars[p.stem] = int(p.read_text().split()[0], 0)
        except (IndexError, ValueError):
            raise StallError(f"{p}: not an integer") from None
    return streams, scalars


def _order(case: Path, root: Path, order: str | None) -> Path | None:
    if order is None:
        return None
    for p in (case / order, root / order):
        if p.is_file():
            return p
    raise StallError(f"[stall] producers order {order!r}: not in {case} nor in the study")


def check_point(root: Path, rtl: Path, top: str, vec: Path, out: Path,
                cfg: dict[str, Any]) -> dict[str, Any]:
    """Run the check on every case; one result for the point: ``ok`` (every run of every
    case passed), the metrics of its record, the note (the first failing case's
    headline: verdict, what waits, the producer it blocked, the full FIFOs), the tools
    and each case's record files. FileNotFoundError when Verilator is absent."""
    found = cases(vec, cfg["cases"])
    if not found:
        raise StallError(NO_VECTORS)
    per_case = []
    spec_path = (root / cfg["spec"]) if cfg["spec"] else None
    for case in found:
        streams, scalars = case_inputs(case, cfg)
        prods = [(p["streams"], _order(case, root, p["order"]), p["depth"])
                 for p in cfg["producers"]]
        rec = run.check([rtl], top, stream_files=streams, scalar_values=scalars,
                        out=out / case.name, spec_path=spec_path, stall=cfg["stall"],
                        seeds=cfg["seeds"], watchdog=cfg["watchdog"],
                        max_cycles=cfg["max_cycles"], calls=cfg["calls"],
                        gates=cfg["gates"], frames=cfg["frames"], producers=prods)
        words = {s["name"]: s["words"] for s in rec["streams"]}
        per_case.append({"case": case.name, "ok": rec["ok"], "record": rec,
                         "headline": report.headline(rec), "words": words})
    runs = [r for c in per_case for r in c["record"]["runs"]]
    hang = [r for r in runs if r["verdict"] in ("deadlock", "timeout")]
    cycles = [r["cycles"] for r in runs if r.get("cycles") is not None]
    metrics: dict[str, Any] = {"deadlock_free": (not hang, "bool"),
                               "runs": (len(runs), "count"),
                               "stall_p": (cfg["stall"], "fraction"),
                               "vectors": (len(per_case), "count")}
    if cycles:
        metrics["max_cycles_seen"] = (max(cycles), "cycles")
    ok = all(c["ok"] for c in per_case)
    bad = [c for c in per_case if not c["ok"]]
    longest = max(per_case, key=lambda c: sum(c["words"].values()))
    note = (f"{len(bad)} of {len(per_case)} case(s) failed. "
            + ". ".join(f"Case {c['case']}: {c['headline']}" for c in bad[:2])
            + (f". And {len(bad) - 2} more" if len(bad) > 2 else "")) if bad else (
        f"stall check of the generated RTL, {len(per_case)} case(s), {len(runs)} runs at "
        f"stall 0 and {cfg['stall']} (seeds {', '.join(map(str, cfg['seeds']))}); longest "
        f"case {longest['case']} ("
        + ", ".join(f"{n} {w}" for n, w in longest["words"].items()) + " words)")
    prods = per_case[0]["record"].get("producers") or []
    if prods:
        note += "; producers: " + "; ".join(
            f"{', '.join(p['streams'])} "
            f"({run.ROUND_ROBIN if p['order'] == run.ROUND_ROBIN else 'order file'}, "
            f"{report.channel_text(int(p.get('depth', 0)))})"
            for p in prods)
    if any(r["verdict"] == "deadlock" for r in runs):  # no handshake for watchdog cycles
        note += (f"; a deadlock is {cfg['watchdog']} cycles without a handshake: a task that "
                 "computes longer between transfers reads the same (raise [stall] watchdog, "
                 "or max_cycles for a long call)")
    # task outputs the bench does not compare (a pointer result, ...), named; ap_idle and
    # TAPA's peek reads carry no data
    unchecked = [o for o in (per_case[0]["record"].get("spec") or {}).get("unused_outputs")
                 or [] if o != "ap_idle" and not o.endswith("_peek_read")]
    if unchecked:
        note += f"; outputs not checked: {', '.join(unchecked)}"
    first = per_case[0]["record"]
    tools = {"stall_bench": str(first["tools"]["bench"]),
             "verilator": str(first["tools"].get("verilator") or "verilator")}
    arts = [out / c["case"] / name for c in per_case for name in ("stall.json", "stall.txt")]
    return {"ok": ok, "metrics": metrics, "note": note, "tools": tools, "artifacts": arts,
            "cases": [{k: c[k] for k in ("case", "ok", "headline")} for c in per_case]}
