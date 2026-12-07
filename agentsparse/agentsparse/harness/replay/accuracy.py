"""The accuracy link of a cell: the injector's fixed-point path with the cell's twin.

The injector (torch-model-injector) evaluates a model with integer operands and, where a
shared specification names one, the arithmetic cell's twin for every product
(docs/contracts/bridge.md). This module writes that specification for a cell, runs the
injector (:func:`evaluate`, ``asp replay eval``) and turns its result document into an
``accuracy`` / ``eval`` record.

Twin import, the one convention (harness.md): the specification names the twin as
``module:function`` (:func:`agentsparse.harness.cells.twin_import`) and the cell's
parameters at the run's point as ``arithmetic.params`` (the twin is called
``function(a, b, **params)``); the injector runs with the twin's search directories (the
study's ``model/``, the sidecar's directory) and this package on ``PYTHONPATH``, which
:func:`evaluate` sets, so nobody sets it by hand.

``asp replay eval --cell hw/rtl/my_cell.toml --set K=4 --layers 10 -m <model>`` is::

    PYTHONPATH=<study>/model:<sidecar dir>:<agentsparse> tmi eval -m <model> -t wikitext \\
        --limit 8 --max-length 2048 --batch-size 1 \\
        --spec '{"policy": "identity", "include": ["*mlp.down_proj"]}' \\
        --spec build/eval/specs/spec_my_cell_K4.json --cell-target '*layers.10.*' \\
        --label my_cell_K4-L10-<key> --output-dir build/eval

with ``spec_my_cell_K4.json`` = ``{"format": 1, "quant": {...int8 per row...},
"arithmetic": {"cell": "my_cell:numerical", "params": {"K": 4}}}``; the exact baseline runs
once on every included target (``arithmetic.cell = "exact"``) as ``mul_exact-exact-<key>``.

Documents never collide (harness.md, "replay"): ``<key>`` is :func:`run_key`, eight hex
digits of the run's configuration (model, task, limit, context, targets, layers, extra
injector arguments and the specification's content), so two invocations into one ``--out``
with different settings write different documents; a document of the same name that already
exists (an earlier run with the same configuration, which records may cite) is never
overwritten: the run writes ``<label>-2.json`` and says so. ``dry_run`` writes nothing
(specification files included) and prints the specifications it would write.

**Injector options** (``asp replay eval --cell-mode M --check-rows N --stream-stats``) are
forwarded as given and are part of ``<key>``. With ``--stream-stats`` the injector writes
``<label>.stream.json`` beside the result; it is cited in the record's ``artifacts`` and its
sizing figures become metrics (:func:`sizing_metrics`: ``acc_bits``, ``acc_abs_sum_bits``,
``saturated``, ``acc_hwm_bits``, ``acc_bound_bits``; results.md, "Conventions").

**A unit in the loop** (:func:`evaluate_unit`, ``asp replay eval --unit module:function``):
the injector's ``unit_model`` policy runs a golden model of the whole unit on every vector
the included targets see (bridge.md, "Unit golden model"), with the shared
specification's operands and the exact cell (the unit owns its products). The function's
keyword parameters are filled from the run's point (the replay core's ``LANES`` and
``ACC_W`` from ``--set``/``--grid``, the cell as ``CELL`` with its parameters when the
function takes ``CELL``). The exact integer design (the injector's exact path) is the
baseline, recorded once per unit point with the same ``params``.

**A cell from its netlist** (``agentsparse.harness.cells.emu``): when the operands are
wider than the injector's table path takes (more than 8 bits), or ``--cell-mode`` names a
netlist mode (``correction``, ``bitslice``), each candidate cell is first synthesized to
gates and its generated evaluation checked against the twin and the RTL (one ``function``
/ ``sim_gate`` record; :func:`agentsparse.harness.cells.emu.prepare`, reused while sources
and netlist are unchanged). A failed check stops that cell's run; a passing one is given to
the injector as ``--cell-netlist <manifest>``, and the accuracy record carries the mode
(``tools.cell_mode``), the netlist digest (``tools.cell_netlist``) and the check
(``record:<id>`` in ``artifacts``).

The scoring precision travels with every record, as in the injector's own record block:
the workload ends ``:logprob=<dtype>`` when the document's ``_run_meta.softmax_dtype``
names one (not ``model``), and ``tools`` carries the injector's versions plus
``logprob``.
"""

from __future__ import annotations

import hashlib
import json
import os
import shlex
from pathlib import Path
from typing import Any

from agentsparse.bridge.spec import quant_operands
from agentsparse.harness import cells
from agentsparse.hwtools import launch
from agentsparse.hwtools.site import load_site

PER_ROW_INT8 = {"dtype": "int8", "scheme": "symmetric", "scale": "per_row_absmax"}


def law_of(doc: dict[str, Any]) -> str:
    """The injector's linear law a result document ran (``injector.shared_spec.law``; a
    document written before 2026-11-24 has none and ran ``div``)."""
    shared = (doc.get("injector") or {}).get("shared_spec") or {}
    return str(shared.get("law") or "div")


def law_suffix(doc: dict[str, Any]) -> str:
    """``.vllm`` for any law but ``div``, as the injector's own record variants: the
    ``div`` variants are those written before laws were named."""
    law = law_of(doc)
    return "" if law == "div" else f".{law}"


def is_exact(cell: str | Path | cells.Cell) -> bool:
    """Whether the injector's own exact path may stand for ``cell``: an exact multiplier,
    labelled ``class = "exact"`` AND proven exact (:func:`cells.proven_exact`: its twin
    equals the exact product on every input pair at 8x8, on the stated sampled check
    above). The label alone never takes the shortcut."""
    c = cells.load(cell)
    return c.op == "mul" and cells.proven_exact(c)


def products_path(cell: str | Path | cells.Cell, netlist: bool = False) -> str:
    """Which arithmetic produced a run's numbers, as its record states it
    (``tools.products``): ``twin <module:function>``, ``netlist`` or ``injector exact
    path`` (with how the cell was proven exact)."""
    c = cells.load(cell)
    if netlist:
        return "netlist"
    if is_exact(c):
        ex = cells.exactness(c)
        return f"injector exact path (cell proven exact on {ex['method']})"
    if c.cls == "exact":  # labelled exact, too wide to prove on every pair
        return (f"twin {twin_path(c)} (labelled exact but {c.w_a}x{c.w_b} bits is too wide "
                "to prove on every pair, so evaluated on its own twin)")
    return f"twin {twin_path(c)}"


def recorder_rows(recorder: Any) -> list[dict[str, Any]]:
    """Every record the recorder can see: its study's or records file's, then its own."""
    from agentsparse import results

    target = recorder.study_dir if recorder.in_study else recorder.records_file
    rows = list(results.load(target)) if target is not None else []
    seen = {r.get("id") for r in rows}
    return rows + [r for r in recorder.rows if r.get("id") not in seen]


def find_twin_check(c: cells.Cell, rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The newest twin-against-RTL record of ``c`` (``function`` / ``sim_rtl``, scope
    cell) made on exactly the sources and point ``c`` has now (``tools.cell_digest``,
    :func:`cells.rtlcheck.check_digest`), passing or not; ``None`` when there is none. A
    retracted or superseded check does not count (``results.select``)."""
    from agentsparse import results
    from agentsparse.harness.cells import rtlcheck

    key = rtlcheck.check_digest(c)
    live = {id(r) for r in results.select(rows, link="function", tier="sim_rtl",
                                          unit=c.name, variant=c.name, SCOPE="cell")}
    found = [(r["ts"], k, r) for k, r in enumerate(rows)
             if id(r) in live and (r.get("tools") or {}).get("cell_digest") == key]
    return max(found, key=lambda x: x[:2])[2] if found else None  # same second: file order


def record_twin_check(recorder: Any, c: cells.Cell, rc: dict[str, Any], *,
                      role: str = "candidate") -> dict[str, Any]:
    """Record a twin-against-RTL verdict of ``c`` exactly as ``asp replay run`` does."""
    from .run import recorded_point, twin_check_fields

    return recorder.add(unit=c.name, link="function", tier="sim_rtl", variant=c.name,
                        role=role, params={"SCOPE": "cell", "OP": c.op, "W": c.w_a,
                                           **recorded_point(c)}, **twin_check_fields(rc))


def library_baseline(c: cells.Cell) -> bool:
    """Whether ``c`` is the library's own exact cell of its operation (``mul_exact``,
    ``add_exact`` in the package): the reference itself, the one cell whose numbers do
    not rest on a twin-against-RTL check. A study's cell of the same name, or a study's
    ``baseline`` cell, is not."""
    return (c.meta_path.resolve().parent == cells.RTL_DIR.resolve()
            and c.name == cells.EXACT_BASELINE.get(c.op))


def twin_check(c: cells.Cell, recorder: Any, build_dir: Path, *, dry_run: bool = False,
               echo: Any = print) -> dict[str, Any]:
    """The twin-against-RTL check a candidate's accuracy numbers rest on: the newest
    record of it on the cell's current sources and point (:func:`find_twin_check`), else
    the check run now (:func:`cells.rtl_check`, recorded). ``{"ok": True, "record"}`` lets
    the run go on; ``ok`` false (a failing check, or no simulator to check with) stops the
    cell; a dry run reports what it would do (``ok`` None, ``state``)."""
    from agentsparse.results.query import passed

    rec = find_twin_check(c, recorder_rows(recorder))
    if rec is not None:
        if passed(rec) and (rec.get("metrics") or {}).get("bit_exact", {}).get("value"):
            return {"ok": True, "record": rec, "state": f"record {rec['id']}"}
        return {"ok": False, "record": rec, "state": f"record {rec['id']} failed",
                "error": f"the twin against its RTL failed (record {rec['id']}) on these "
                         "sources: its twin is not the hardware; no model-scale run"}
    if dry_run:
        return {"ok": None, "record": None, "state": "no record on these sources: the "
                "check would run first (cells.rtl_check)"}
    rc = cells.rtl_check(c, build_dir)
    if rc.get("ok") is None:
        return {"ok": False, "record": None, "state": "not checked",
                "error": f"cannot check the twin against its RTL here ({rc.get('skipped')})"
                         "; an accuracy record must rest on that check"}
    rec = record_twin_check(recorder, c, rc)
    if echo:
        echo(f"   {rec['id']} {c.label}: twin against RTL "
             f"{'bit-exact' if rc['ok'] else 'FAILED'}")
    if not rc["ok"]:
        return {"ok": False, "record": rec, "state": f"record {rec['id']} failed",
                "error": f"the twin against its RTL failed (record {rec['id']}); no "
                         "model-scale run"}
    return {"ok": True, "record": rec, "state": f"record {rec['id']} (checked now)"}


def twin_path(cell: str | Path | cells.Cell) -> str:
    """The ``module:function`` the injector imports for ``arithmetic.cell``; ``exact`` for
    the exact baseline (the injector's own exact path, no twin call). A ``file.py`` twin is
    named by its module; :func:`search_path` gives the directories that make it import."""
    if is_exact(cell):
        return "exact"
    return cells.twin_import(cell)[0]


def search_path(cell: str | Path | cells.Cell) -> list[Path]:
    """Directories the injector needs on its import path for ``cell``'s twin, then the
    directory holding this package (library twins and the twins' own imports)."""
    from agentsparse.flow.params import package_root

    dirs = [] if is_exact(cell) else cells.twin_import(cell)[1]
    return [*dirs, package_root()]


def spec_for(cell: str | Path | cells.Cell, *, quant: dict[str, Any] | None = None,
             params: dict[str, Any] | None = None) -> dict[str, Any]:
    """The shared specification selecting ``cell`` at its parameter point (default
    operands: int8, per row). ``params`` are the specification's policy parameters (not
    the cell's)."""
    c = cells.load(cell)
    arith: dict[str, Any] = {"cell": twin_path(c)}
    if c.point and arith["cell"] != "exact":
        arith["params"] = c.point
    spec = {"format": 1, "quant": quant or {"input": PER_ROW_INT8, "weight": PER_ROW_INT8},
            "arithmetic": arith}
    if params:
        spec["params"] = params
    return spec


def write_spec(path: str | Path, cell: str | Path | cells.Cell, *,
               quant: dict[str, Any] | None = None, params: dict[str, Any] | None = None
               ) -> Path:
    """Write :func:`spec_for` to ``path``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(spec_for(cell, quant=quant, params=params), indent=1) + "\n")
    return path


def run_key(spec: dict[str, Any], **config: Any) -> str:
    """Eight hex digits naming one injector run: the specification's content and the run's
    configuration (``model``, ``task``, ``limit``, ``max_length``, ``include``, ``layers``,
    ``layer_glob``, ``extra``)."""
    blob = json.dumps({"spec": spec, **config}, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:8]


def free_label(out_dir: Path, label: str) -> str:
    """``label``, or ``label-2``, ``label-3``... when a document of that name exists in
    ``out_dir`` (an earlier run that records may cite is never overwritten)."""
    n, cand = 1, label
    while (out_dir / f"{cand}.json").exists():
        n += 1
        cand = f"{label}-{n}"
    return cand


def tmi_command() -> list[str]:
    """The injector's CLI, first found of: ``ASP_TMI`` (a command line); the site config
    key ``tmi``; ``tmi`` beside the injector's interpreter (``ASP_INJECTOR_PYTHON``, else
    the site's ``injector_python``: :func:`agentsparse.flow.regress.injector_python`);
    ``tmi`` on ``PATH``; the ``tmi`` of a conda environment named ``tmi`` beside the
    running one; else plain ``tmi`` (which then fails, naming it)."""
    import shutil
    import sys

    from agentsparse.flow.regress import injector_python

    site = load_site()
    raw = os.environ.get("ASP_TMI") or site.get("tmi")
    if raw:
        return shlex.split(str(raw))
    py = injector_python()
    found = [Path(py).parent / "tmi"] if py else []
    on_path = shutil.which("tmi")
    found += [Path(on_path)] if on_path else []
    found.append(Path(sys.prefix).parent / "tmi" / "bin" / "tmi")
    return [str(next((f for f in found if f.is_file()), "tmi"))]


def layer_label(layers: list[str] | None) -> str:
    return "all" if not layers else ",".join(layers)


def eval_command(cell: cells.Cell, spec_path: Path, *, model: str, task: str, limit: int,
                 max_length: int, include: list[str], layers: list[str] | None,
                 layer_glob: str, label: str, out_dir: Path,
                 extra: list[str] | None = None) -> list[str]:
    """The ``tmi eval`` command line of one run (identity policy on ``include``, the cell on
    the targets of ``layers``, or on every included target)."""
    cmd = [*tmi_command(), "eval", "-m", model, "-t", task, "--limit", str(limit),
           "--max-length", str(max_length), "--batch-size", "1",
           "--spec", json.dumps({"policy": "identity", "include": include}),
           "--spec", str(spec_path), "--label", label, "--output-dir", str(out_dir)]
    for layer in layers or []:
        cmd += ["--cell-target", layer_glob.format(L=layer)]
    return cmd + list(extra or [])


def evaluate(recorder: Any, cand: list[str | Path | cells.Cell], points: list[dict[str, Any]],
             *, model: str, task: str = "wikitext", limit: int = 8, max_length: int = 2048,
             include: list[str], layers: list[str] | None = None,
             layer_glob: str = "*layers.{L}.*", out_dir: str | Path,
             quant: dict[str, Any] | None = None, baseline: bool = True,
             baseline_cell: str | Path | None = None, dry_run: bool = False,
             echo: Any = print, extra: list[str] | None = None) -> dict[str, Any]:
    """Run the injector's fixed-point evaluation for every cell at every point (and the
    exact baseline once), and record each result as ``accuracy`` / ``eval``.

    The baseline (the exact cell: the exact integer design whatever ``layers`` says) runs
    once and is recorded once per candidate point it stands for, with the same ``LAYERS``
    and cell parameters, so ``vs_baseline`` pairs every candidate. ``dry_run`` prints the
    commands and records nothing. Returns ``{"runs": [...], "records": [...], "ok"}``.
    """
    from agentsparse.harness.cells import emu

    from .run import instances, recorded_point

    out = Path(out_dir).resolve()
    todo, stands = instances(cand, points, baseline, baseline_cell)
    where = layer_label(layers)
    mode = extra[extra.index("--cell-mode") + 1] if extra and "--cell-mode" in extra else None
    qbits = max((int(str(q.get("dtype", "int8"))[3:])
                 for q in quant_operands(quant).values()), default=8)
    workload = f"{model}:{task}:limit{limit}:max_length{max_length}"
    runs: list[dict[str, Any]] = []
    recs: list[dict[str, Any]] = []
    for c in todo:
        is_base = c.name in stands or (c.name == c.baseline and not c.point)
        problems = cells.check(c)  # names, widths and an "exact" label that is not exact
        if problems:
            runs.append({"cell": c.label, "baseline": is_base,
                         "error": "drift check failed: " + "; ".join(problems)})
            if echo:
                echo(f"   {c.label}: {runs[-1]['error']}")
            continue
        content = spec_for(c, quant=quant)
        run_extra = list(extra or [])
        equiv = None
        check = None
        netlist = not is_base and not is_exact(c) and emu.needs_netlist(mode, qbits)
        if not netlist and not library_baseline(c):
            # the numbers come from the cell's twin (or the exact path it is proven to
            # equal): the twin must be the RTL, by a check on these very sources; a
            # study's baseline cell too (the netlist path checks the netlist against twin
            # and RTL itself, emu.prepare; the library's exact cell is the reference)
            check = twin_check(c, recorder, out / "cells", dry_run=dry_run, echo=echo)
            if check["ok"] is False:
                runs.append({"cell": c.label, "baseline": is_base, "error": check["error"],
                             "twin_check": check["state"]})
                if echo:
                    echo(f"   {c.label}: {check['error']}")
                continue
        if netlist:
            if dry_run:
                run_extra += ["--cell-netlist", str(emu.manifest_path(c, out / "emu"))]
            else:
                try:
                    equiv = emu.prepare(c, out / "emu", recorder, echo=echo)
                except emu.EmuError as exc:
                    equiv = {"ok": False, "error": str(exc)}
                if not equiv.get("ok"):
                    runs.append({"cell": c.label, "error": "netlist emulation: " + (
                        equiv.get("error") or f"equivalence check failed (record "
                        f"{(equiv.get('record') or {}).get('id')}); no model-scale run"),
                        "baseline": False})
                    if echo:
                        echo(f"   {c.label}: {runs[-1]['error']}")
                    continue
                run_extra += ["--cell-netlist", equiv["manifest"]]
        key = run_key(content, model=model, task=task, limit=limit, max_length=max_length,
                      include=include, layers=None if is_base else layers,
                      layer_glob=layer_glob, extra=run_extra or None)
        label = (f"{c.slug}-exact" if is_base
                 else f"{c.slug}-{'all' if not layers else 'L' + '_'.join(layers)}")
        label = f"{label}-{key}"
        taken = label
        label = free_label(out, label)
        if label != taken and echo:
            echo(f"   {out / (taken + '.json')} exists (an earlier run with this "
                 f"configuration); writing {label}.json so records citing it keep it")
        spec = out / "specs" / f"spec_{c.slug}-{key}.json"
        if not dry_run:
            write_spec(spec, c, quant=quant)
        cmd = eval_command(c, spec, model=model, task=task, limit=limit,
                           max_length=max_length, include=include,
                           layers=None if is_base else layers, layer_glob=layer_glob,
                           label=label, out_dir=out, extra=run_extra)
        env = dict(os.environ)
        parts = [*(str(d) for d in search_path(c)),
                 *(env.get("PYTHONPATH") or "").split(os.pathsep)]
        env["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(x for x in parts if x))
        run = {"cell": c.label, "label": label, "cmd": cmd, "spec": str(spec),
               "spec_content": content, "key": key,
               "pythonpath": env["PYTHONPATH"], "baseline": is_base,
               "products": products_path(c, netlist=netlist)}
        if check is not None:
            run["twin_check"] = check["state"]
        runs.append(run)
        if echo:
            echo(("$ " if dry_run else "") + f"PYTHONPATH={env['PYTHONPATH']} "
                 + " ".join(shlex.quote(x) for x in cmd))
        if dry_run:
            if echo:
                echo(f"   (dry run: not written) {spec}: {json.dumps(content)}; products: "
                     f"{run['products']}"
                     + (f"; twin against RTL: {check['state']}" if check else ""))
            continue
        doc = out / f"{label}.json"
        proc = launch.run("tmi", cmd[1:], exe=cmd[0], env=env, timeout=launch.LONG_TIMEOUT_S)
        run["returncode"] = proc.returncode
        if proc.returncode != 0 or not doc.is_file():
            run["error"] = (proc.output or proc.why())[-3000:]
            if echo:
                echo(f"   {c.label}: FAILED (exit {proc.returncode})\n{run['error'][-800:]}")
            continue
        pts = (stands.get(c.name) or [{}]) if is_base else [recorded_point(c)]
        for pt in pts:
            r = record_eval(recorder, doc, c, spec_path=spec, layers=where, workload=workload,
                            role="baseline" if is_base else "candidate", point=pt,
                            extra=run_extra, twin_check=(check or {}).get("record"))
            recs.append(r)
            if echo:
                ppl = (r["metrics"].get("ppl") or {}).get("value")
                echo(f"   {r['id']} {c.label:24s} LAYERS={where} {r['role']:9s} "
                     f"{'' if not pt or not is_base else 'for ' + json.dumps(pt) + ' '}"
                     f"ppl={ppl}")
    ok = all(r.get("returncode", 0) == 0 and "error" not in r for r in runs)
    return {"runs": runs, "records": recs, "ok": ok}


def eval_metrics(doc: dict[str, Any]) -> dict[str, Any]:
    """Perplexities from an injector result document (lm-eval ``results`` section)."""
    out: dict[str, Any] = {}
    for task, res in doc.get("results", {}).items():
        for key, name in (("word_perplexity,none", "ppl"), ("acc,none", "accuracy")):
            if isinstance(res.get(key), int | float):
                out[name if len(doc["results"]) == 1 else f"{name}_{task}"] = (
                    res[key], "1" if name == "ppl" else "fraction")
    return out


def stream_stats_path(doc: dict[str, Any], result_json: Path) -> Path | None:
    """The ``<label>.stream.json`` the injector wrote beside ``result_json`` (named by the
    document's ``injector.shared_spec.stream_stats``: relative to the document since
    2026-12-02, absolute before; else found by name), or ``None``."""
    from agentsparse.bridge.docpaths import named_path

    named = ((doc.get("injector") or {}).get("shared_spec") or {}).get("stream_stats")
    given = named_path(result_json, named) if isinstance(named, str) else None
    for cand in ([Path(given)] if given else []) + [
            result_json.with_name(result_json.stem + ".stream.json")]:
        if cand.is_file():
            return cand.resolve()
    return None


def sizing_metrics(stream: dict[str, Any] | None,
                   doc: dict[str, Any] | None = None) -> dict[str, Any]:
    """The sizing statistics of a run (results.md, "Conventions") over every target of a
    ``stream-stats`` document: ``acc_bits`` (signed bits holding the largest integer result,
    a lower bound on the accumulator), ``acc_abs_sum_bits`` (bits of the largest
    ``sum |x w|``, an accumulator that never overflows in any order; exact products only),
    and with a unit in the loop ``saturated`` (overflow events, summed), ``acc_hwm_bits``
    and ``acc_bound_bits``. Without stream statistics, ``saturated`` comes from the
    document's unit summary when it has one."""
    out: dict[str, Any] = {}
    targets = list(((stream or {}).get("targets") or {}).values())

    def most(path: tuple[str, str]) -> int | None:
        vals = [t.get(path[0], {}).get(path[1]) for t in targets]
        vals = [int(v) for v in vals if isinstance(v, int | float)]
        return max(vals) if vals else None

    for name, path in (("acc_bits", ("acc", "bits")),
                       ("acc_abs_sum_bits", ("acc", "abs_sum_bits")),
                       ("acc_hwm_bits", ("unit", "acc_hwm_bits")),
                       ("acc_bound_bits", ("unit", "acc_bound_bits"))):
        v = most(path)
        if v is not None:
            out[name] = (v, "bits")
    sat = [t.get("unit", {}).get("saturated") for t in targets]
    sat = [int(v) for v in sat if isinstance(v, int | float)]
    if sat:
        out["saturated"] = (sum(sat), "count")
    elif doc is not None:
        total = ((doc.get("injector") or {}).get("summary") or {}).get("total_saturated")
        if isinstance(total, int | float):
            out["saturated"] = (int(total), "count")
    return out


def _result_extras(doc: dict[str, Any], result_json: Path) -> tuple[dict[str, Any],
                                                                     list[str]]:
    """Sizing metrics and the stream-statistics artifact of one result document."""
    sp = stream_stats_path(doc, result_json)
    stream = json.loads(sp.read_text()) if sp is not None else None
    return sizing_metrics(stream, doc), ([str(sp)] if sp is not None else [])


def options_note(extra: list[str] | None) -> str:
    """The injector options of a run, as the record's note states them."""
    return f"; injector options {' '.join(extra)}" if extra else ""


def record_eval(recorder: Any, result_json: str | Path, cell: str | Path | cells.Cell, *,
                spec_path: str | Path, layers: str, workload: str, role: str | None = None,
                point: dict[str, Any] | None = None,
                extra: list[str] | None = None,
                twin_check: dict[str, Any] | None = None) -> dict[str, Any]:
    """Append the ``accuracy`` / ``eval`` record of one injector run through a
    :class:`agentsparse.harness.replay.run.Recorder`. ``params`` carry the cell's
    parameters (``point``, default the cell's own with its fixed constants,
    :func:`run.recorded_point`: a baseline passes the candidate point it stands for);
    ``role`` defaults to baseline exactly for the exact cell. ``unit`` is the cell's module
    name (results.md). ``tools.products`` says which arithmetic produced the numbers (the
    cell's twin, its netlist, or the injector's exact path for a cell proven exact);
    ``twin_check`` is the twin-against-RTL record the numbers rest on, cited as
    ``record:<id>`` and named in the note."""
    from .run import recorded_point

    c = cells.load(cell)
    doc = json.loads(Path(result_json).read_text())
    sizing, stream_art = _result_extras(doc, Path(result_json))
    meta = doc.get("_run_meta", {})
    dtype = scoring_dtype(meta)
    tools = {k: str(meta[k]) for k in INJECTOR_TOOLS if meta.get(k)}
    if dtype:
        tools["logprob"] = dtype
        if ":logprob=" not in workload:
            workload = f"{workload}:logprob={dtype}"
    emu_art, emu_note = netlist_fields(doc, tools)
    tools["products"] = products_path(c, netlist=bool(emu_art))
    check_art, check_note = [], ""
    if twin_check is not None:
        check_art = [f"record:{twin_check['id']}"]
        check_note = f"; twin checked against the RTL by record {twin_check['id']}"
    scored = f"log-likelihoods in {dtype}" if dtype else (
        "log-likelihoods in the model's dtype (older injector: not comparable with float32 "
        "scoring)" if meta.get("softmax_dtype") == "model" else "scoring dtype not stated "
        "by the injector")
    return recorder.add(
        unit=c.name, link="accuracy", tier="eval", variant=c.name + law_suffix(doc),
        role=role or ("baseline" if c.name == c.baseline else "candidate"),
        params={"SCOPE": "model", "OP": c.op, "W": c.w_a, "LAYERS": layers,
                **(recorded_point(c) if point is None else point)},
        workload=workload, metrics={**eval_metrics(doc), **sizing}, tools=tools,
        artifacts=[str(spec_path), str(result_json), *stream_art, *emu_art, *check_art],
        note=f"fixed-point path (linear law {law_of(doc)}), products by the "
             f"{tools['products']} on {layers}; model "
             f"{meta.get('model')}, limit {meta.get('limit')}, max_length "
             f"{meta.get('max_length')}; {scored}"
             + emu_note + check_note + options_note(extra))


def netlist_fields(doc: dict[str, Any], tools: dict[str, str]) -> tuple[list[str], str]:
    """For a run that evaluated the cell from its netlist: set ``tools.cell_mode`` and
    ``tools.cell_netlist`` (the netlist's sha256) from the injector's document, and return
    the artifacts (the manifest, ``record:<id>`` of the equivalence check) and a note."""
    shared = (doc.get("injector") or {}).get("shared_spec") or {}
    emu = shared.get("cell_netlist")
    if not emu:
        return [], ""
    modes = sorted({str(t.get("mode")) for t in (shared.get("per_target") or {}).values()
                    if "netlist" in t})
    tools["cell_mode"] = ",".join(modes)
    tools["cell_netlist"] = str(emu.get("netlist_sha256"))
    art = [str(emu.get("manifest"))]
    if emu.get("equivalence_record"):
        art.append(f"record:{emu['equivalence_record']}")
    return art, (f"; cell evaluated from its {emu.get('gates')}-gate netlist (mode "
                 f"{tools['cell_mode']}, checked by record {emu.get('equivalence_record')})")


# The injector's own record block names these (torch_model_injector record()).
INJECTOR_TOOLS = ("torch_model_injector", "torch", "transformers", "lm_eval")


def scoring_dtype(meta: dict[str, Any]) -> str | None:
    """The log-likelihood precision of an injector run (``_run_meta.softmax_dtype``), or
    ``None`` when it is not stated or is the model's own dtype (the injector's rule for
    its ``:logprob=`` workload suffix)."""
    d = meta.get("softmax_dtype")
    return None if d in (None, "", "model") else str(d)


# ── a unit in the loop (injector policy unit_model) ───────────────────────────────────────

REPLAY_UNIT = "agentsparse.harness.replay.model.replay:matvec"


def unit_dirs(study_root: Path | None) -> list[Path]:
    """Directories a study's golden model imports from: ``model/`` then the study root."""
    if study_root is None:
        return []
    return [d for d in (Path(study_root) / "model", Path(study_root)) if d.is_dir()]


def unit_signature(unit: str, dirs: list[Path]) -> tuple[list[str], bool]:
    """The keyword parameters a golden model ``module:function`` names (after ``x, w``),
    and whether it also takes ``**kwargs``. Imported here with ``dirs`` first on the path,
    as the injector will import it."""
    import importlib
    import inspect
    import sys

    mod, sep, fn = unit.partition(":")
    if not sep or not mod or not fn:
        raise ValueError(f"--unit {unit!r}: expected 'module:function'")
    saved = list(sys.path)
    sys.path[:0] = [str(d) for d in dirs]
    try:
        func = getattr(importlib.import_module(mod), fn)
    except (ImportError, AttributeError) as exc:
        raise ValueError(f"--unit {unit!r}: cannot import it (searched "
                         f"{[str(d) for d in dirs]} first): {exc}") from exc
    finally:
        sys.path[:] = saved
    params = list(inspect.signature(func).parameters.values())[2:]
    named = [p.name for p in params if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)]
    return named, any(p.kind is p.VAR_KEYWORD for p in params)


def unit_jobs(unit: str, points: list[dict[str, Any]], cand: list[str | Path | cells.Cell],
              named: list[str], var_kw: bool) -> list[dict[str, Any]]:
    """One injector run per distinct (point, cell): the golden model's parameters
    (``policy``: its named keywords taken from the point, the replay core's at their
    effective values; ``CELL`` and the cell's parameters when it takes ``CELL``) and the
    record's ``params`` (the same, with the cell named by ``variant`` instead)."""
    from .model import config as core_config

    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    hosts_cell = "CELL" in named and cand
    for pt in points:
        core = core_config.params({k: v for k, v in pt.items()
                                   if k in core_config.CORE_SETTABLE})
        base = {}
        for k in named:
            if k == "CELL":
                continue
            if k in pt:
                base[k] = pt[k]
            elif k in core_config.CORE_SETTABLE and unit == REPLAY_UNIT:
                base[k] = core[k]
        for ref in (cand if hosts_cell else [None]):
            c = cells.load(ref, pt) if ref is not None else None
            policy = dict(base)
            if c is not None:
                policy["CELL"] = c.name if c.meta_path.parent == cells.RTL_DIR else str(
                    c.meta_path)
                if var_kw:
                    policy.update(c.point)
            rec_params = {k: v for k, v in policy.items() if k != "CELL"}
            key = json.dumps([policy, c.name if c else None], sort_keys=True, default=str)
            if key in seen:
                continue
            seen.add(key)
            out.append({"policy": policy, "params": rec_params, "cell": c})
    return out


def unit_label(unit: str, job: dict[str, Any]) -> str:
    fn = unit.rpartition(":")[2]
    mod = unit.partition(":")[0].rpartition(".")[2]
    cell = f"-{job['cell'].slug}" if job["cell"] is not None else ""
    pts = "".join(f"-{k}{v}" for k, v in sorted(job["params"].items())
                  if job["cell"] is None or k not in job["cell"].point)
    return f"unit-{mod}.{fn}{cell}{pts}"


def evaluate_unit(recorder: Any, unit: str, points: list[dict[str, Any]], *, model: str,
                  include: list[str], out_dir: str | Path,
                  cells_: list[str | Path | cells.Cell] | None = None,
                  task: str = "wikitext", limit: int = 8, max_length: int = 2048,
                  quant: dict[str, Any] | None = None, study_root: Path | None = None,
                  baseline: bool = True, baseline_cell: str | Path | None = None,
                  check_rows: int | None = None, dry_run: bool = False, echo: Any = print,
                  extra: list[str] | None = None) -> dict[str, Any]:
    """Run a golden model of the whole unit (``unit``, ``module:function``) in the model's
    forward pass at every point (and, when it takes ``CELL``, with every cell of ``cells_``),
    plus the exact integer design once as the baseline; record each as ``accuracy`` /
    ``eval``. Records: ``unit`` is ``replay_core`` for the replay core's golden model, else
    the study's top (outside a study: the function's module); ``variant`` the cell (or the
    function); ``params`` ``SCOPE=unit``, ``LAYERS=all`` and the golden model's parameters,
    the same on the baseline records (one per unit run it stands for)."""
    del baseline_cell  # the reference of a unit run is the injector's exact integer path
    out = Path(out_dir).resolve()
    dirs = unit_dirs(study_root)
    from agentsparse.flow.params import package_root

    named, var_kw = unit_signature(unit, [*dirs, package_root()])
    jobs = unit_jobs(unit, points, list(cells_ or []), named, var_kw)
    workload = f"{model}:{task}:limit{limit}:max_length{max_length}"
    shared = {"format": 1, "quant": quant or {"input": PER_ROW_INT8, "weight": PER_ROW_INT8},
              "arithmetic": {"cell": "exact"}}
    runs: list[dict[str, Any]] = []
    recs: list[dict[str, Any]] = []
    todo: list[tuple[str, dict[str, Any] | None]] = [("unit", j) for j in jobs]
    if baseline and jobs:
        todo.append(("baseline", None))
    exact = cells.load("mul_exact")
    for kind, job in todo:
        config: dict[str, Any] = {"model": unit}
        check = None
        if kind == "unit" and job["cell"] is not None:  # the unit's products by the cell
            c = job["cell"]
            problems = cells.check(c)
            check = ({"ok": False, "state": "drift check failed",
                      "error": "drift check failed: " + "; ".join(problems)} if problems
                     else twin_check(c, recorder, out / "cells", dry_run=dry_run, echo=echo))
            if check["ok"] is False:
                runs.append({"kind": kind, "cell": c.label, "baseline": False,
                             "error": check["error"], "twin_check": check["state"]})
                if echo:
                    echo(f"   {c.label}: {check['error']}")
                continue
        if kind == "unit":
            config["params"] = job["policy"]
            if study_root is not None:
                config["path"] = str(study_root)
            if check_rows is not None:
                config["check_rows"] = int(check_rows)
            policy = {"policy": "unit_model", "include": include, "config": config}
        else:
            policy = {"policy": "identity", "include": include}
        key = run_key(shared, model=model, task=task, limit=limit, max_length=max_length,
                      include=include, policy=policy, extra=extra)
        label = (unit_label(unit, job) if kind == "unit" else "mul_exact-exact") + f"-{key}"
        taken, label = label, free_label(out, label)
        if label != taken and echo:
            echo(f"   {out / (taken + '.json')} exists (an earlier run with this "
                 f"configuration); writing {label}.json so records citing it keep it")
        spec = out / "specs" / f"spec_unit_exact-{run_key(shared)}.json"
        if not dry_run:
            spec.parent.mkdir(parents=True, exist_ok=True)
            spec.write_text(json.dumps(shared, indent=1) + "\n")
        cmd = [*tmi_command(), "eval", "-m", model, "-t", task, "--limit", str(limit),
               "--max-length", str(max_length), "--batch-size", "1",
               "--spec", json.dumps(policy), "--spec", str(spec), "--label", label,
               "--output-dir", str(out), *(extra or [])]
        env = dict(os.environ)
        twin_dirs = search_path(job["cell"]) if kind == "unit" and job["cell"] else []
        parts = [*(str(d) for d in (*dirs, *twin_dirs, package_root())),
                 *(env.get("PYTHONPATH") or "").split(os.pathsep)]
        env["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(x for x in parts if x))
        run = {"kind": kind, "label": label, "cmd": cmd, "spec": str(spec), "policy": policy,
               "key": key, "pythonpath": env["PYTHONPATH"], "baseline": kind == "baseline"}
        if check is not None:
            run["twin_check"] = check["state"]
        runs.append(run)
        if echo:
            echo(("$ " if dry_run else "") + f"PYTHONPATH={env['PYTHONPATH']} "
                 + " ".join(shlex.quote(x) for x in cmd))
        if dry_run:
            continue
        doc_path = out / f"{label}.json"
        proc = launch.run("tmi", cmd[1:], exe=cmd[0], env=env, timeout=launch.LONG_TIMEOUT_S)
        run["returncode"] = proc.returncode
        if proc.returncode != 0 or not doc_path.is_file():
            run["error"] = (proc.output or proc.why())[-3000:]
            if echo:
                echo(f"   {label}: FAILED (exit {proc.returncode})\n{run['error'][-800:]}")
            continue
        for j in (jobs if kind == "baseline" else [job]):
            r = record_unit(recorder, doc_path, unit, j, spec_path=spec, workload=workload,
                            role="baseline" if kind == "baseline" else "candidate",
                            cell=exact if kind == "baseline" else j["cell"], extra=extra,
                            study=recorder.in_study,
                            twin_check=(check or {}).get("record") if kind == "unit" else None)
            recs.append(r)
            if echo:
                ppl = (r["metrics"].get("ppl") or {}).get("value")
                sat = (r["metrics"].get("saturated") or {}).get("value")
                echo(f"   {r['id']} {r['unit']} {r.get('variant', ''):24s} {r['role']:9s} "
                     f"{json.dumps(r['params'])} ppl={ppl}"
                     + (f" saturated={sat}" if sat is not None else ""))
    ok = all(r.get("returncode", 0) == 0 and "error" not in r for r in runs)
    return {"runs": runs, "records": recs, "ok": ok}


def record_unit(recorder: Any, result_json: Path, unit: str, job: dict[str, Any], *,
                spec_path: Path, workload: str, role: str, cell: cells.Cell | None,
                extra: list[str] | None, study: bool,
                twin_check: dict[str, Any] | None = None) -> dict[str, Any]:
    """The ``accuracy`` / ``eval`` record of one unit-in-the-loop run (or of the exact
    baseline standing for one). ``twin_check``: the twin-against-RTL record of the cell
    the unit's products ran on, cited as ``record:<id>``."""
    doc = json.loads(Path(result_json).read_text())
    sizing, stream_art = _result_extras(doc, Path(result_json))
    meta = doc.get("_run_meta", {})
    dtype = scoring_dtype(meta)
    tools = {k: str(meta[k]) for k in INJECTOR_TOOLS if meta.get(k)}
    if dtype:
        tools["logprob"] = dtype
        workload = f"{workload}:logprob={dtype}"
    name = ("replay_core" if unit == REPLAY_UNIT else
            None if study else unit.partition(":")[0].rpartition(".")[2])
    variant = (cell.name if cell is not None else (
        "mul_exact" if role == "baseline" else unit.rpartition(":")[2])) + law_suffix(doc)
    how = (f"unit golden model {unit} in the forward pass (injector unit_model)"
           if role == "candidate" else
           "the exact integer design (injector exact path), the baseline of the unit run "
           f"of {unit} at these params")
    injected = (doc.get("record") or {}).get("note", "")
    if cell is not None and role == "candidate":
        tools["products"] = products_path(cell)
    check_art = [f"record:{twin_check['id']}"] if twin_check is not None else []
    check_note = (f"; cell twin checked against the RTL by record {twin_check['id']}"
                  if twin_check is not None else "")
    return recorder.add(
        unit=name, link="accuracy", tier="eval", variant=variant, role=role,
        params={"SCOPE": "unit", "LAYERS": "all", **job["params"]},
        workload=workload, metrics={**eval_metrics(doc), **sizing}, tools=tools,
        artifacts=[str(spec_path), str(result_json), *stream_art, *check_art],
        note=f"{how}; model {meta.get('model')}, limit {meta.get('limit')}, max_length "
             f"{meta.get('max_length')}" + (f"; injector: {injected}" if injected else "")
             + check_note + options_note(extra))
