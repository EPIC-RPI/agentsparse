"""``asp floorplan apply``: rewrite a TAPA top level for an SLR floorplan and write the
pre-place Tcl that pins its cells. TAPA designs only: the rewrite reads TAPA's generated
top (its ``fifo`` instances, ``<task>__ap_start`` wires, ``<task>___<arg>__q0`` scalars,
``control_s_axi_U`` and ``__tapa_fsm_unit``); a design without TAPA does these steps by
hand (docs/floorplan.md, "Without TAPA").

What the rewrite does, by the recipe's rules (docs/floorplan.md):

- rule 3: ``keep_hierarchy`` on ``control_s_axi_U``, ``__tapa_fsm_unit``, every task, every
  relay station and async_mmap adapter (synthesis otherwise merges logic of a task in one
  SLR into the control block in another); the control block, the kernel FSM and the AXI
  crossbars pinned into the control SLR; every task in another SLR started and finished
  through ``asp_fp_ctrl_local`` beside it, its start, done and scalar inputs carried one
  ``asp_fp_reg_stage`` per SLR crossed, each stage pinned in the SLR it sits in;
- rule 4: one ``asp_fp_rst_stage`` per SLR, and every FIFO and relay station reset from
  its SLR's stage; every task reset from a stage of its own fed from its SLR's (pinned with
  the task), and an async_mmap adapter from its task's; intra-SLR FIFOs pinned in their SLR; an
  instance left on the raw ``ap_rst_n`` or ``ap_rst_n_inv`` (other than the control block,
  the kernel FSM, the AXI crossbars beside them and the reset stages) is an error unless
  named in ``allow_raw_reset``;
- rule 5: every FIFO between SLRs becomes a ``relay_station`` of ``1 + 2 * distance``
  levels, its first stage pinned in the producer's SLR, its last (the
  one with the combinational handshake to the consumer) in the consumer's, and at every
  SLR in between the stage there.

All of it is plain text work on the files (:func:`rewrite_top`, :func:`preplace_tcl`), so
the tests run it on a generated TAPA-shaped top.
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Any

from . import SOURCES, FloorplanError
from .graph import custom_rtl, sanitize

FORMAT = "agentsparse-floorplan-apply/1"
KEEP = '(* keep_hierarchy = "yes" *)'
KEEP_STAGE = '(* keep_hierarchy = "yes", dont_touch = "true" *)'
CONTROL_CELLS = ("control_s_axi_U", "__tapa_fsm_unit")
# instances that may keep the raw kernel reset (rule 4): the control block and the FSM sit
# in the control SLR beside the platform's reset; the reset stages are fed from it
RAW_RESET_OK = ("control_s_axi_U",)
RESET_TREES = ("slr", "task")
MARK = "asp_fp_"
CROSSBAR = re.compile(r"^axi_crossbar_2x1__\w+$")
FORMAT_FP = "agentsparse-floorplan/1"


def level(dist: int) -> int:
    """Relay-station levels for a FIFO crossing ``dist`` SLRs: ``1 + 2 * dist``, the
    measured recipe's (other level counts were never linked)."""
    return 1 + 2 * dist


def hops(slr: int, control: int) -> list[int]:
    """The SLRs a wire from the control SLR to ``slr`` enters, in order."""
    step = 1 if slr > control else -1
    return [control + step * k for k in range(1, abs(slr - control) + 1)]


def relay_reset_slr(a: int, b: int, control: int) -> int:
    """The SLR whose reset stage resets a relay station between ``a`` and ``b``: the SLR
    next to the control SLR on the crossing's side, held inside the crossing (on three
    SLRs with the control SLR at 0: SLR1 for every crossing, as the measured recipe)."""
    lo, hi = min(a, b), max(a, b)
    side = 1 if hi > control else -1
    return min(hi, max(lo, control + side))


def slot_relay_pins(src: str, dst: str, lvl: int, whole: Any = ()) -> list[tuple[int, str]]:
    """:func:`relay_pins` over half-SLR slots: stage 0 in the producer's slot, the last in
    the consumer's, stage ``2k`` in the k-th slot of :func:`platform.slot_path` between; a
    slot of an SLR in ``whole`` (``--whole-slr``) is that SLR's (2026-11-28, a review: a
    relay through a whole SLR1 had its middle stage held to one half of it, made for that
    stage, although solve treats the SLR as one slot)."""
    from . import platform as pm

    path = [pm.slot_name(pm.parse_slot(x)[0]) if pm.parse_slot(x)[0] in whole else x
            for x in pm.slot_path(src, dst)]
    pins = [(0, src), (lvl - 1, dst)] + [(2 * k, sl) for k, sl in enumerate(path[:-1], 1)]
    return sorted(set(pins))


def relay_pins(src: int, dst: int, lvl: int) -> list[tuple[int, int]]:
    """(stage index, SLR) pins of a relay station (rule 5): stage 0 in the producer's
    SLR, the last in the consumer's, and stage ``2k`` in the k-th SLR crossed in between
    (the odd stages stay free at the boundaries)."""
    pins = [(0, src), (lvl - 1, dst)]
    dist = abs(dst - src)
    if dist > 1:
        step = 1 if dst > src else -1
        pins += [(2 * k, src + step * k) for k in range(1, dist)]
    return sorted(set(pins))


# ── the top ──────────────────────────────────────────────────────────────────────────────


def _ports(src: str, inst: str) -> re.Match[str]:
    """The port list of instance ``inst`` in TAPA's layout (``\\n<inst>\\n(\\n  .p(x),...);``)."""
    m = re.search(r"(\n" + re.escape(inst) + r"\n\(\n)((?:  \.[^\n]+\n)+)(\);)", src)
    if not m:
        raise FloorplanError(f"no instance {inst} in the top (TAPA's layout expected)")
    return m


def _replace_body(src: str, m: re.Match[str], body: str) -> str:
    return src[:m.start()] + m.group(1) + body + m.group(3) + src[m.end():]


def add_keep(src: str, inst: str, attr: str = KEEP) -> str:
    """``attr`` before the instantiation of ``inst`` (TAPA's ``Mod\\n#(...)\\ninst\\n(`` and
    HLS's ``Mod #(\\n...)\\ninst(`` both). The parameter block is lines of ``.NAME(...)``
    only, so the match cannot start at an earlier instantiation and run over other
    instances to this one (a pattern taking any lines there matched an async_mmap adapter
    from the control block on: the attribute went to the wrong cell)."""
    pat = re.compile(r"(\n)([A-Za-z_]\w*(?:[ \t]*\n|[ \t]+)(?:#\(\n(?:[ \t]+\.[^\n]*\n)+"
                     r"(?:\)\n)?)?)" + re.escape(inst) + r"([ \t]*\n?\()")
    m = pat.search(src)
    if not m:
        raise FloorplanError(f"no instantiation of {inst} to keep")
    if "keep_hierarchy" in src[max(0, m.start() - 60):m.start()]:
        return src
    return src[:m.start()] + f"\n{attr}\n" + m.group(2) + inst + m.group(3) + src[m.end():]


def has_keep(src: str, inst: str) -> bool:
    """Whether the instantiation of ``inst`` is preceded by its keep_hierarchy line."""
    return re.search(r'\(\* keep_hierarchy = "yes" \*\)\n[A-Za-z_]\w*(?:[ \t]*\n|[ \t]+)'
                     r"(?:#\(\n(?:[ \t]+\.[^\n]*\n)+(?:\)\n)?)?" + re.escape(inst)
                     + r"[ \t]*\n?\(", src) is not None


def raw_reset_instances(src: str) -> list[str]:
    """Instances whose port list takes ``ap_rst_n``, ``~ap_rst_n`` or TAPA's
    ``ap_rst_n_inv`` itself."""
    out = []
    for m in re.finditer(r"\n([A-Za-z_]\w*)[ \t]*\n?\(\n?((?:[ \t]*\.[^\n]+\n)+)[ \t]*\);",
                         src):
        if re.search(r"\(~?ap_rst_n(?:_inv)?\)", m.group(2)):
            out.append(m.group(1))
    return out


def is_detached(src: str, inst: str) -> bool:
    """Task instance ``inst`` is in TAPA's detached form: ap_done, ap_ready and ap_idle
    left unconnected, ap_start a level from the FSM."""
    try:
        body = _ports(src, inst).group(2)
    except FloorplanError:
        return False
    return all(f".ap_{k}()" in body for k in ("done", "ready", "idle")) and \
        f".ap_start({inst}__ap_start)" in body


def _stage_scalars(body: str, inst: str, path: list[int], widths: dict[str, int],
                   decls: list[str], stage) -> tuple[str, list[str]]:
    """Each scalar of task ``inst`` through one stage chain per wire, whatever number of
    ports it feeds (an async_mmap argument's offset reaches both <arg>_read_addr_offset and
    <arg>_write_addr_offset: 2026-11-27, two chains of one name). Returns the new port
    list and the scalar ports."""
    scalars = []
    staged: dict[str, str] = {}  # scalar wire -> its last stage's output
    for sm in re.finditer(r"\.(\w+)\((" + re.escape(inst) + r"___\w+__q0)\)", body):
        port, wire = sm.group(1), sm.group(2)
        if wire not in staged:
            w = widths.get(wire, 32)
            prev = wire
            for k, where in enumerate(path, 1):
                q = f"{MARK}{wire}_s{k}"
                decls.append(f"wire [{w - 1}:0] {q};")
                stage(f"{MARK}sc{k}_{wire}", w, prev, q, where)
                prev = q
            staged[wire] = prev
        body = body.replace(f".{port}({wire})", f".{port}({staged[wire]})")
        scalars.append(port)
    return body, scalars


def rewrite_top(src: str, graph: dict[str, Any], slr: dict[str, int], *, n_slrs: int,
                control: int = 0,
                allow_raw_reset: tuple[str, ...] = (), custom: frozenset[str] = frozenset(),
                ctrl_hs: tuple[str, ...] = (), reset_tree: str = "slr",
                slot: dict[str, str] | None = None,
                whole: frozenset[int] = frozenset()) -> tuple[str, dict[str, Any]]:
    """The rewritten top and what was done (the plan :func:`preplace_tcl` pins). ``graph``
    is TAPA's ``graph.json``; ``slr`` the floorplan (task instance -> SLR). ``custom``:
    the custom-RTL task modules; one outside the control SLR is refused unless named in
    ``ctrl_hs`` (its author's word that it speaks the handshake ``asp_fp_ctrl_local``
    drives: ap_ready with or after the accepted start, ap_done one cycle per job, no
    ap_continue; HLS's own tasks do). ``slot`` (task instance -> half-SLR slot, a floorplan
    of halves): a FIFO between slots becomes a relay station of ``1 + 2 * slots crossed``
    levels (a left-right crossing counts as one, as AutoBridge pipelines it; no link has
    measured it), and tasks, FIFOs, adapters and relay stages are pinned to their slot;
    the reset tree, control and helpers stay per SLR."""
    from . import platform as pm

    top = graph["top"]
    t = graph["tasks"][top]
    insts = [f"{n}_{i}" for n, objs in t["tasks"].items() for i in range(len(objs))]
    missing, unknown = sorted(set(insts) - set(slr)), sorted(set(slr) - set(insts))
    if missing or unknown:
        raise FloorplanError(f"the floorplan does not match the design: tasks without an "
                             f"SLR {missing}, unknown names {unknown}")
    if not 0 <= control < n_slrs or any(not 0 <= s < n_slrs for s in slr.values()):
        raise FloorplanError(f"an SLR outside 0..{n_slrs - 1} (control SLR {control})")
    detached = {i for i in insts if is_detached(src, i)}
    unsure = sorted({i.rsplit("_", 1)[0] for i in insts if slr[i] != control and i not in detached
                     and i.rsplit("_", 1)[0] in custom and i.rsplit("_", 1)[0] not in ctrl_hs})
    if unsure:
        raise FloorplanError(
            f"custom-RTL task module(s) {', '.join(unsure)} outside the control SLR: their "
            "start/done would go through asp_fp_ctrl_local, which assumes ap_ctrl_hs (ap_ready "
            "with or after the accepted start, ap_done one cycle per job, no ap_continue, not "
            "detached). Read the module's handshake; if it is so, say it with --ctrl-hs "
            f"{unsure[0]}; else keep the task in the control SLR")
    if "relay_station\n#(" in src or MARK in src:
        raise FloorplanError("the top is already rewritten: apply works on a fresh copy of "
                             "TAPA's work directory")
    if reset_tree not in RESET_TREES:
        raise FloorplanError(f"reset tree {reset_tree!r}: one of {', '.join(RESET_TREES)}")
    per_task = reset_tree == "task"
    rst = {s: f"{MARK}rst_n_slr{s}" for s in range(n_slrs)}
    # "slr" (default, the recipe linked and run on the card): every task reset from its
    # SLR's stage, the kernel FSM on the raw reset. "task": each task's own reset register,
    # beside it in its SLR, fed from its SLR's stage (the one flop per SLR fed every task's
    # reset flops: fan-out up to 39,905 in a link, most of its failing endpoints on reset
    # pins), and the FSM reset through as many registers as a control-SLR task
    task_rst = {i: f"{MARK}rst_n_{i}" if per_task else rst[slr[i]] for i in insts}
    pins: dict[int, list[str]] = {s: [] for s in range(n_slrs)}  # helper cells by SLR
    plan: dict[str, Any] = {"tasks": {i: slr[i] for i in insts}, "relays": [],
                            "intra_fifos": {s: [] for s in range(n_slrs)},
                            "async_mmap": {s: [] for s in range(n_slrs)},
                            "kept": [], "reset_rewired": {"tasks": [], "fifos": [],
                                                          "relays": [], "async_mmap": []},
                            "ctrl_pipelined": [], "detached_pipelined": [], "scalars": {},
                            "control_slr": control,
                            "n_slrs": n_slrs, "helper_pins": pins, "crossbars": []}
    if slot is not None:
        bad = sorted(i for i in insts if i not in slot or pm.parse_slot(slot[i])[0] != slr[i])
        if bad:
            raise FloorplanError(f"the floorplan's slots and SLRs disagree for {', '.join(bad)}")
        plan["task_slot"] = {i: slot[i] for i in insts}
        plan["fifo_slot"], plan["async_slot"] = {}, {}

    # rule 5 and 4: FIFOs between SLRs become relay stations, every FIFO's reset its SLR's
    for fname, f in t.get("fifos", {}).items():
        if "depth" not in f:
            continue
        p = f"{f['produced_by'][0]}_{f['produced_by'][1]}"
        c = f"{f['consumed_by'][0]}_{f['consumed_by'][1]}"
        inst = sanitize(fname)
        dist = abs(slr[p] - slr[c]) if slot is None else pm.slot_distance(slot[p], slot[c])
        if dist:
            lvl = level(dist)
            r = relay_reset_slr(slr[p], slr[c], control)
            m = re.search(r"\nfifo\n#\(\n((?:  \.[A-Z_]+\([^\n]*\),?\n)+)\)\n" + re.escape(inst)
                          + r"\n\(\n((?:  \.[^\n]+\n)+)\);", src)
            if not m:
                raise FloorplanError(f"no `fifo` instance {inst} in the top")
            if ".reset(~ap_rst_n)" not in m.group(2):
                raise FloorplanError(f"FIFO {inst}: no .reset(~ap_rst_n) to rewire")
            body = m.group(2).replace(".reset(~ap_rst_n)", f".reset(~{rst[r]})")
            new = (f"\n{KEEP}\nrelay_station\n#(\n{m.group(1).rstrip()},\n  .LEVEL({lvl})\n)\n"
                   f"{inst}\n(\n{body});")
            src = src[:m.start()] + new + src[m.end():]
            plan["relays"].append({"fifo": inst, "from": p, "to": c, "slr": [slr[p], slr[c]],
                                   "dist": dist, "level": lvl, "reset_slr": r,
                                   "pins": relay_pins(slr[p], slr[c], lvl) if slot is None
                                   else slot_relay_pins(slot[p], slot[c], lvl, whole)})
            plan["reset_rewired"]["relays"].append(inst)
            plan["kept"].append(inst)
        else:
            m = _ports(src, inst)
            if ".reset(~ap_rst_n)" not in m.group(2):
                raise FloorplanError(f"FIFO {inst}: no .reset(~ap_rst_n) to rewire")
            src = _replace_body(src, m, m.group(2).replace(".reset(~ap_rst_n)",
                                                           f".reset(~{rst[slr[p]]})"))
            plan["intra_fifos"][slr[p]].append(inst)
            plan["reset_rewired"]["fifos"].append(inst)
            if slot is not None:
                plan["fifo_slot"][inst] = slot[p]

    # rule 3 and 4: TAPA's async_mmap adapters (<arg>__m_axi) beside their task
    owner = {}
    for name, objs in t["tasks"].items():
        for i, o in enumerate(objs):
            for a in o.get("args", {}).values():
                if a.get("cat") == "async_mmap":
                    owner[sanitize(a["arg"]) + "__m_axi"] = f"{name}_{i}"
    for m in list(re.finditer(r"\nasync_mmap\n#\(\n(?:[^\n]*\n)*?\)\n(\w+)\n\(", src)):
        ai = m.group(1)
        if ai not in owner:
            raise FloorplanError(f"async_mmap instance {ai}: no task in graph.json owns it")
        s = slr[owner[ai]]
        mm = _ports(src, ai)
        if ".rst(~ap_rst_n)" not in mm.group(2):
            raise FloorplanError(f"async_mmap instance {ai}: no .rst(~ap_rst_n) to rewire")
        src = _replace_body(src, mm, mm.group(2).replace(
            ".rst(~ap_rst_n)", f".rst(~{task_rst[owner[ai]] if per_task else rst[s]})"))
        src = add_keep(src, ai)
        plan["async_mmap"][s].append(ai)
        plan["reset_rewired"]["async_mmap"].append(ai)
        if slot is not None:
            plan["async_slot"][ai] = slot[owner[ai]]
        plan["kept"].append(ai)

    # rule 3: kept hierarchy
    for cell in (*CONTROL_CELLS, *insts):
        src = add_keep(src, cell)
        plan["kept"].append(cell)

    widths = {}
    for m in re.finditer(r"^\s*wire\s+(?:\[(\d+):0\]\s+)?(\w+)\s*;", src, re.M):
        widths[m.group(2)] = int(m.group(1)) + 1 if m.group(1) else 1

    # rule 4: the reset tree; rule 3: control and scalars of tasks outside the control SLR
    decls = ["", "// --- asp floorplan apply: per-SLR reset stages, control and scalar "
             "pipeline (docs/floorplan.md) ---"]
    for s in range(n_slrs):
        d = abs(s - control)
        feed = "ap_rst_n" if d <= 1 else rst[s - (1 if s > control else -1)]
        decls += [f"wire {rst[s]};",
                  f"{KEEP_STAGE} asp_fp_rst_stage {MARK}rst_stage_slr{s} (.clk(ap_clk), "
                  f".rst_n({feed}), .stage_rst_n({rst[s]}));"]
        pins[s].append(f"{MARK}rst_stage_slr{s}")
    if per_task:
        # the kernel FSM leaves reset with the control SLR's tasks (two registers, as
        # theirs): a start must not reach a task still in reset, which shows ap_ready (idle
        # and start) without taking the job; found by the functional check's second reset
        fsm = _ports(src, "__tapa_fsm_unit")
        if ".ap_rst_n(ap_rst_n)" not in fsm.group(2):
            raise FloorplanError("__tapa_fsm_unit: no .ap_rst_n(ap_rst_n) to rewire")
        src = _replace_body(src, fsm, fsm.group(2).replace(".ap_rst_n(ap_rst_n)",
                                                           f".ap_rst_n({MARK}rst_n_fsm)"))
        decls += [f"wire {MARK}rst_n_fsm;",
                  f"{KEEP_STAGE} asp_fp_rst_stage {MARK}rst_fsm (.clk(ap_clk), "
                  f".rst_n({rst[control]}), .stage_rst_n({MARK}rst_n_fsm));"]
        pins[control].append(f"{MARK}rst_fsm")

    def stage(name: str, width: int, d: str, q: str, where: int) -> None:
        decls.append(f"{KEEP_STAGE} asp_fp_reg_stage #(.WIDTH({width})) {name} (.clk(ap_clk),"
                     f" .d({d}), .q({q}));")
        pins[where].append(name)

    for inst in sorted(insts):
        s = slr[inst]
        m = _ports(src, inst)
        body = m.group(2)
        if per_task:
            # keep_hierarchy (a cell of its own the Tcl pins) but no dont_touch: phys_opt
            # may replicate the flop for a large task's reset fan-out
            decls += [f"wire {task_rst[inst]};",
                      f"{KEEP} asp_fp_rst_stage {MARK}rst_{inst} (.clk(ap_clk), "
                      f".rst_n({rst[s]}), .stage_rst_n({task_rst[inst]}));"]
            pins[s].append(f"{MARK}rst_{inst}")
        if ".ap_rst_n(ap_rst_n)" in body:
            body = body.replace(".ap_rst_n(ap_rst_n)", f".ap_rst_n({task_rst[inst]})")
            plan["reset_rewired"]["tasks"].append(inst)
        if s == control:
            src = _replace_body(src, m, body)
            continue
        path = hops(s, control)
        if inst in detached:
            # TAPA's detached task: ap_start a level the FSM sets at the first start and
            # holds until reset, ap_done/ap_ready/ap_idle unconnected. The level goes through
            # the stages like any control signal; nothing comes back (2026-11-27: refused
            # before, a missing feature rather than a constraint of the form). The stages
            # have no reset: a reset longer than the path (it is) flushes the held start.
            prev = f"{inst}__ap_start"
            for k, where in enumerate(path, 1):
                q = f"{MARK}{inst}__s{k}"
                decls.append(f"wire {q};")
                stage(f"{MARK}s{k}_{inst}", 1, prev, q, where)
                prev = q
            body = body.replace(f".ap_start({inst}__ap_start)", f".ap_start({prev})")
            body, scalars = _stage_scalars(body, inst, path, widths, decls, stage)
            src = _replace_body(src, m, body)
            plan["detached_pipelined"].append(inst)
            plan["scalars"][inst] = scalars
            continue
        sig = {k: f"{inst}__ap_{k}" for k in ("start", "ready", "done", "idle")}
        loc = {k: f"{MARK}{inst}__loc_{k}" for k in sig}
        for k in sig:
            port = f".ap_{k}({sig[k]})"
            if port not in body:
                raise FloorplanError(
                    f"task {inst}: no {port} in its port list, and not TAPA's detached form "
                    "either (ap_done, ap_ready and ap_idle left unconnected): a handshake "
                    "apply does not know; keep it in the control SLR")
            body = body.replace(port, f".ap_{k}({loc[k]})")
        decls.append(f"wire {', '.join(loc.values())};")
        prev = sig["start"]
        for k, where in enumerate(path, 1):
            q = f"{MARK}{inst}__s{k}"
            decls.append(f"wire {q};")
            stage(f"{MARK}s{k}_{inst}", 1, prev, q, where)
            prev = q
        pulse = f"{MARK}{inst}__done_pulse"
        decls += [f"wire {pulse};",
                  f"{KEEP} asp_fp_ctrl_local {MARK}ctl_{inst} (.clk(ap_clk), .rst_n({rst[s]}), "
                  f".fsm_start({prev}), .task_start({loc['start']}), "
                  f".task_accept({loc['ready']}), .task_done({loc['done']}), "
                  f".done_pulse({pulse}));"]
        pins[s].append(f"{MARK}ctl_{inst}")
        prev = pulse
        for k in range(len(path), 0, -1):
            q = f"{MARK}{inst}__d{k}"
            decls.append(f"wire {q};")
            stage(f"{MARK}d{k}_{inst}", 1, prev, q, path[k - 1])
            prev = q
        decls += [f"assign {sig['ready']} = {prev};", f"assign {sig['done']} = {prev};",
                  f"assign {sig['idle']} = ~{prev};"]
        body, scalars = _stage_scalars(body, inst, path, widths, decls, stage)
        src = _replace_body(src, m, body)
        plan["ctrl_pipelined"].append(inst)
        plan["scalars"][inst] = scalars

    plan["crossbars"] = sorted(m.group(1) for m in re.finditer(r"\n(axi_crossbar_2x1__\w+)\n\(",
                                                                src))
    ok = (*RAW_RESET_OK, *(() if per_task else ("__tapa_fsm_unit",)))
    plan["reset_tree"] = reset_tree
    raw = [i for i in raw_reset_instances(src)
           if i not in ok and not CROSSBAR.match(i) and i not in allow_raw_reset]
    if raw:
        raise FloorplanError("rule 4: still on the raw ap_rst_n after the rewrite: "
                             f"{', '.join(raw)} (a kind of instance apply does not know; "
                             "--allow-raw-reset NAME keeps one on purpose)")
    plan["raw_reset_kept"] = [i for i in raw_reset_instances(src)]
    lost = [i for i in plan["kept"] if not has_keep(src, i)]
    if lost:
        raise FloorplanError(f"keep_hierarchy did not land before {', '.join(lost)} (the top's "
                             "layout is not TAPA's as apply reads it)")
    end = src.rfind("endmodule")
    if end < 0:
        raise FloorplanError("no endmodule in the top")
    src = src[:end] + "\n".join(decls) + "\n\n" + src[end:]
    return src, plan


# The shortest reset after which a detached task outside the control SLR sees no start that
# nobody gave: its held start goes through stage registers without a reset, and the FSM's
# start register and the task leave reset at different times (simulated,
# tests/test_floorplan_reset.py: under the SLR tree a 1-cycle reset leaves the old start in
# the stages, 2 flush it; under the task tree, where the FSM sits behind two registers, 1 and
# 2 leave it, 3 flush it). XRT's and TAPA's own resets are far longer; a design that pulses
# ap_rst_n itself must hold it this long.
DETACHED_MIN_RESET = {"slr": 2, "task": 3}

# A per-SLR reset register driving more instances than this is worth a per-task tree: the
# skeleton of 2026-11-27 (72 tasks and their FIFOs in SLR0 on one register) had its kernel
# clock's worst paths from the SLR registers; on two links of an adapted copy of the FlexLLM
# decode kernel (a published TAPA design) the task tree took the failing reset endpoints
# from 294 to 60 but packed slices more
# loosely (CLB use 7 to 13 points higher in SLR0 and SLR1), which is rule 1's measure next to
# a DDR controller. So it is offered, not the default.
RESET_FANOUT_WARN = 64


def reset_loads(plan: dict[str, Any]) -> dict[int, int]:
    """Per SLR, the instances its reset register drives under the SLR tree: its tasks,
    the local control blocks of those outside the control SLR, its intra-SLR FIFOs, its
    async_mmap adapters and the relay stations reset from it. Instances, not flops: a
    task's reset reaches many flops, which the netlist alone counts."""
    out: dict[int, int] = {int(s): 0 for s in range(int(plan.get("n_slrs") or 0))}
    for s in (plan.get("tasks") or {}).values():
        out[int(s)] = out.get(int(s), 0) + 1
    for key in ("intra_fifos", "async_mmap"):
        for s, items in (plan.get(key) or {}).items():
            out[int(s)] = out.get(int(s), 0) + len(items)
    for r in plan.get("relays") or []:
        out[int(r["reset_slr"])] = out.get(int(r["reset_slr"]), 0) + 1
    for inst in plan.get("ctrl_pipelined") or []:  # asp_fp_ctrl_local, reset from its SLR
        s = int((plan.get("tasks") or {}).get(inst, 0))
        out[s] = out.get(s, 0) + 1
    return out


def reset_warnings(plan: dict[str, Any], limit: int = RESET_FANOUT_WARN) -> list[str]:
    """Under the SLR tree, each SLR whose one reset register drives more than ``limit``
    instances (:data:`RESET_FANOUT_WARN`)."""
    if plan.get("reset_tree") != "slr":
        return []
    return [f"SLR{s}'s one reset register drives {n} instances (tasks, local control "
            f"blocks, FIFOs, relay stations, adapters; instances, not flops; over {limit}): "
            "a wide reset net was the kernel clock's "
            "worst path in a routed link; --reset-tree task gives each task its own register "
            "(linked and run on the card, on an adapted FlexLLM decode kernel: failing reset "
            "endpoints 294 to 60, but "
            "CLB use 7 to 13 points higher, which counts against rule 1 next to a DDR "
            "controller)" for s, n in sorted(reset_loads(plan).items()) if n > limit]


# ── the pre-place Tcl ────────────────────────────────────────────────────────────────────

PIN_PROC = r"""proc asp_fp_pin {pb pat {fallback ""}} {
  global k n_cells n_pins
  set c [get_cells -quiet $k/$pat]
  if {[llength $c] == 0 && $fallback ne ""} {
    set c [get_cells -quiet -hierarchical -filter "IS_PRIMITIVE && NAME =~ $k/$fallback"]
  }
  if {[llength $c] == 0} { error "asp floorplan: $k/$pat matched no cell" }
  if {$fallback eq "" && [llength $c] != 1} {
    error "asp floorplan: $k/$pat matched [llength $c] cells, not 1"
  }
  add_cells_to_pblock $pb $c
  incr n_cells [llength $c]
  incr n_pins
}"""


def pin_list(plan: dict[str, Any], pblocks: dict[Any, str]) -> dict[Any, list[tuple[str, str]]]:
    """Per pin target, the (pattern, fallback) pairs the Tcl pins: every task, async_mmap
    adapter, intra-SLR FIFO, helper cell and relay-station stage, and in the control SLR
    the control block, the kernel FSM and each AXI crossbar. A target is an SLR number, or
    with a floorplan of halves a slot name (tasks, FIFOs, adapters and relay stages; the
    helpers and control stay with their SLR). A relay stage is the cell ``inst[i].unit``
    (``?i?`` avoids Tcl and glob brackets), else its primitives."""
    from . import platform as pm

    control = plan["control_slr"]

    def target(x: Any) -> Any:  # a whole-SLR slot pins to its SLR's own pblock
        return pm.parse_slot(x)[0] if isinstance(x, str) and pm.parse_slot(x)[1] is None else x

    ts = {i: target(x) for i, x in plan["task_slot"].items()} \
        if plan.get("task_slot") is not None else None
    fs = {i: target(x) for i, x in (plan.get("fifo_slot") or {}).items()}
    as_ = {i: target(x) for i, x in (plan.get("async_slot") or {}).items()}
    relays = [{**r, "pins": [(i, target(x)) for i, x in r["pins"]]} for r in plan["relays"]]
    tasks = ts if ts is not None else plan["tasks"]
    used = set(tasks.values()) | {control} | {
        s for r in relays for _i, s in r["pins"]} | {
        int(s) for s, v in plan["helper_pins"].items() if v} | set(fs.values()) | set(
        as_.values())
    if ts is not None:
        used |= set(ts.values())
    missing = sorted((s for s in used if s not in pblocks), key=str)
    if missing:
        raise FloorplanError("no pblock for " + ", ".join(
            f"SLR {s}" if isinstance(s, int) else s for s in missing) + " (the platform "
                             f"model names {sorted(pblocks, key=str)}): the floorplan uses it")
    out: dict[Any, list[tuple[str, str]]] = {s: [] for s in pblocks}
    for i, s in sorted(tasks.items()):
        out[s].append((i, ""))
    # with halves, a task's own local control and reset register go with it (its handshake
    # to the local control is combinational); the SLR's stages stay with the SLR
    own = {f"{MARK}{kind}_{i}": sl for i, sl in (ts or {}).items() for kind in ("ctl", "rst")
           if isinstance(sl, str)}
    for s in [k for k in pblocks if isinstance(k, int)]:
        out[s] += [(a, "") for a in sorted(plan["async_mmap"].get(s, [])) if a not in as_]
        out[s] += [(f, "") for f in sorted(plan["intra_fifos"].get(s, [])) if f not in fs]
        for h in sorted(plan["helper_pins"].get(s, [])):
            out[own.get(h, s)].append((h, ""))
    for a, sl in sorted(as_.items()):
        out[sl].append((a, ""))
    for f, sl in sorted(fs.items()):
        out[sl].append((f, ""))
    out[control] += [(c, "") for c in (*CONTROL_CELLS, *plan.get("crossbars", []))]
    for r in relays:
        for idx, s in r["pins"]:
            out[s].append((f"{r['fifo']}/inst?{idx}?.unit", f"{r['fifo']}/inst?{idx}?.unit/*"))
    return {k: v for k, v in out.items() if v or isinstance(k, int)}


# A half-SLR slot's pblock, made at the placer from its SLR's dynamic-region pblock: a child
# of it holding exactly the parent's own sites (get_sites -of_objects, and its LAGUNA ranges,
# which that does not return) in the slot's clock regions, one range per site type, column
# and run of rows, so a subset by construction.
# 2026-11-28, in Vivado on a routed U280 checkpoint: a clock-region range clipped by number
# took every site of those regions, 420 to 960 slices a half that the parent (the dynamic
# region) does not hold.
SLOT_PROC = r"""proc asp_fp_slot {name parent x0 x1 y0 y1} {
  set par [get_pblocks -quiet $parent]
  if {[llength $par] != 1} { error "asp floorplan: pblock $parent not found" }
  set crs {}
  for {set x $x0} {$x <= $x1} {incr x} {
    for {set y $y0} {$y <= $y1} {incr y} { lappend crs "CLOCK_REGION == X${x}Y${y}" }
  }
  set filt [join $crs " || "]
  set sites [get_sites -quiet -of_objects $par -filter $filt]
  if {[llength $sites] == 0} { error "asp floorplan: slot $name holds none of $parent's sites" }
  # get_sites -of_objects a pblock returns no LAGUNA site, though its ranges hold Laguna
  # columns: without them a cell pinned in the half (a relay stage) cannot use the SLR
  # crossing's Laguna registers. The parent holds Laguna through its CLOCKREGION ranges
  # (every site of the region) and, in partly static regions, explicit LAGUNA ranges:
  # both, clipped to the half
  array unset cov
  foreach r [get_property GRID_RANGES $par] {
    if {[regexp {^CLOCKREGION_X(\d+)Y(\d+):CLOCKREGION_X(\d+)Y(\d+)$} $r -> a b c d]} {
      for {set x $a} {$x <= $c} {incr x} {
        for {set y $b} {$y <= $d} {incr y} { set cov($x,$y) 1 }
      }
    } elseif {[string match LAGUNA_* $r]} {
      set sites [concat $sites [get_sites -quiet -range $r -filter $filt]]
    }
  }
  for {set x $x0} {$x <= $x1} {incr x} {
    for {set y $y0} {$y <= $y1} {incr y} {
      if {[info exists cov($x,$y)]} {
        set sites [concat $sites [get_sites -quiet \
          -filter "SITE_TYPE == LAGUNA && CLOCK_REGION == X${x}Y${y}"]]
      }
    }
  }
  set sites [lsort -unique $sites]
  set pb [create_pblock $name]
  set_property PARENT $par $pb
  array unset col
  foreach st $sites {
    if {[regexp {^(.+)_X(\d+)Y(\d+)$} $st -> t sx sy]} { lappend col($t,$sx) $sy }
  }
  set n 0
  foreach key [lsort [array names col]] {
    lassign [split $key ,] t sx
    set ys [lsort -integer -unique $col($key)]
    set a [lindex $ys 0]; set prev $a
    foreach sy [concat [lrange $ys 1 end] -1] {
      if {$sy == $prev + 1} { set prev $sy; continue }
      set rng "${t}_X${sx}Y${a}:${t}_X${sx}Y${prev}"
      if {[catch {resize_pblock $pb -add $rng} e]} {
        puts "ASP_FLOORPLAN_SLOT $name: range $rng of $parent left out: $e"
      } else { incr n }
      set a $sy; set prev $sy
    }
  }
  puts "ASP_FLOORPLAN_SLOT $name: $n ranges, [llength $sites] sites of $parent"
  return $pb
}"""


def slot_pblock(slot: str) -> str:
    return f"asp_fp_{slot}"


def preplace_tcl(plan: dict[str, Any], cell: str, pblocks: dict[Any, str],
                 grid: dict[str, int] | None = None) -> str:
    """The Tcl v++ runs before placement (``run.impl_1.STEPS.PLACE_DESIGN.TCL.PRE``). It
    pins every cell of :func:`pin_list` into its SLR's pblock and stops with an error when
    a pblock is missing, a pattern matches no cell (or, for a named cell, more than one),
    or fewer patterns were pinned than it states: a partial floorplan never reaches the
    placer. Its last line is ``ASP_FLOORPLAN_DONE <pins> of <want> patterns, <n> cells``."""
    from . import platform as pm

    pins = pin_list(plan, pblocks)
    want = sum(len(v) for v in pins.values())
    lines = ["# asp floorplan apply: SLR floorplan, per-SLR reset tree, intra-SLR FIFOs and "
             "relay-station stages in their SLR's pblock (docs/floorplan.md)",
             PIN_PROC, f"set k {cell}", "set n_cells 0", "set n_pins 0", f"set want {want}"]
    slots = sorted(k for k in pins if isinstance(k, str))
    if slots:
        if grid is None:
            raise FloorplanError("a floorplan of half-SLR slots without its grid (solve again)")
        lines.append(SLOT_PROC)
        for sl in slots:
            slr, half = pm.parse_slot(sl)
            x0, x1 = (0, grid["cols"] // 2 - 1) if half == 0 else (grid["cols"] // 2,
                                                                   grid["cols"] - 1)
            y0 = slr * grid["rows_per_slr"]
            lines.append(f"asp_fp_slot {pblocks[sl]} {pblocks[slr]} {x0} {x1} {y0} "
                         f"{y0 + grid['rows_per_slr'] - 1}")
    for s in sorted(pins, key=str):
        pb = pblocks[s]
        lines += [f"set pb [get_pblocks -quiet {pb}]",
                  f'if {{[llength $pb] != 1}} {{ error "asp floorplan: pblock {pb} not found" }}']
        for pat, fb in pins[s]:
            lines.append(f"asp_fp_pin $pb {pat}" + (f" {fb}" if fb else ""))
        lines.append(f'puts "ASP_FLOORPLAN: {len(pins[s])} patterns to {pb}"')
    lines += ['if {$n_pins != $want} { error "asp floorplan: $n_pins of $want patterns pinned" }',
              'puts "ASP_FLOORPLAN_DONE $n_pins of $want patterns, $n_cells cells"']
    return "\n".join(lines) + "\n"


# ── files ────────────────────────────────────────────────────────────────────────────────


def sha256(path: str | Path) -> str:
    import hashlib

    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def capacity_sha256(path: str | Path) -> str:
    """sha256 of the parts of a platform model that solve and apply read: part, shell,
    clock-region capacities, memory map, each region's SLR and pblock."""
    import hashlib

    from . import platform as pm

    m = pm.load(path)
    part = {"part": m.get("part"), "shell": m.get("shell"),
            "clock_regions": m.get("clock_regions"), "memory": m.get("memory"),
            "regions": {n: [r.get("slr"), r.get("pblock")]
                        for n, r in (m.get("regions") or {}).items()}}
    return hashlib.sha256(json.dumps(part, sort_keys=True).encode()).hexdigest()


def check_floorplan(fp: dict[str, Any], work: Path, top: str, *,
                    platform: Path | None, connectivity: Path | None) -> list[str]:
    """The floorplan is ``solve``'s for this design: its ``top`` is the work directory's,
    its recorded ``graph.json`` digest is this one's, and the platform model and
    connectivity given now are the ones it was solved with. A floorplan written by hand
    (``"hand_written": true``, for a small design's functional check) carries no digests:
    only its ``top`` is checked. Returns notes of what was checked."""
    if fp.get("format") != FORMAT_FP:
        raise FloorplanError(f"not a floorplan of asp floorplan solve (format "
                             f"{fp.get('format')!r}, want {FORMAT_FP!r})")
    if fp.get("top") != top:
        raise FloorplanError(f"the floorplan is of kernel {fp.get('top')!r}, the work "
                             f"directory's top is {top!r}")
    if fp.get("hand_written"):
        return ["WARNING: a hand-written floorplan (for a small design's functional check): "
                "no input digests checked"]
    inputs = fp.get("inputs") or {}
    notes = []
    want = {"graph": work / "graph.json", "platform": platform, "connectivity": connectivity}
    for key, path in want.items():
        rec = inputs.get(key)
        if path is None:
            if key != "graph" and rec:
                notes.append(f"{key}: solved with {rec.get('path')} (not given: not checked)")
            continue
        if not rec:
            raise FloorplanError(f"the floorplan records no {key}: solve it again")
        if key == "platform" and rec.get("capacity_sha256"):
            # what solve and apply use of the model (part, shell, capacities, memory map,
            # region pblocks): a fit link merging prohibited sites into the file is no change
            if rec["capacity_sha256"] != capacity_sha256(path):
                raise FloorplanError(f"the platform model {path} has other capacities, memory "
                                     f"map or regions than the one solved with "
                                     f"({rec.get('path')}): solve again")
        elif rec.get("sha256") != sha256(path):
            raise FloorplanError(f"the floorplan was solved with another {key} "
                                 f"({rec.get('path')}) than {path}: solve again")
        notes.append(f"{key}: the one it was solved with")
    return notes


def cu_cell(connectivity: Path, top: str) -> str:
    """The kernel's cell in the link from the ``nk=`` line of the connectivity file:
    ``level0_i/ulp/<instance>/inst``; with no instance named, v++'s ``<kernel>_1``."""
    insts: list[str] = []
    n = None
    for line in connectivity.read_text().splitlines():
        m = re.match(r"\s*nk\s*=\s*(\w+):(\d+)(?::([\w.]+))?", line)
        if m and m.group(1) == top:
            n = int(m.group(2))
            insts = m.group(3).split(".") if m.group(3) else []
    if n is not None and n != 1:
        raise FloorplanError(f"{connectivity}: {n} compute units of {top}: --cell names the "
                             "one floorplanned")
    inst = insts[0] if insts else f"{top}_1"
    return f"level0_i/ulp/{inst}/inst"


def check_xo(work: str | Path, xo: str | Path) -> list[str]:
    """What is wrong with a packed ``.xo`` of the rewritten work directory ``work`` (empty
    when nothing): it must hold the rewritten top (by sha256; the original top means it was
    packed from the source directory, another one that a later ``tapa synth`` regenerated
    it) and the three helper modules as apply wrote them. The ``.xo`` is a zip archive;
    files are found by their name in it."""
    import zipfile

    work = Path(work)
    rep_file = work / "asp_floorplan" / "report.json"
    if not rep_file.is_file():
        raise FloorplanError(f"{work}: no asp_floorplan/report.json (not a directory asp "
                             "floorplan apply wrote)")
    top = json.loads(rep_file.read_text())["top"]
    want = {f"{top}.v": work / "hdl" / f"{top}.v",
            **{f"{n}.sv": work / "hdl" / f"{n}.sv" for n in SOURCES}}
    orig = work / "asp_floorplan" / f"{top}.orig.v"
    try:
        zf = zipfile.ZipFile(xo)
    except (OSError, zipfile.BadZipFile) as exc:
        raise FloorplanError(f"{xo}: not a zip archive (.xo): {exc}") from exc
    import hashlib

    problems = []
    with zf:
        members = [m for m in zf.namelist() if not m.endswith("/")]
        for name, path in want.items():
            found = [m for m in members if m.rsplit("/", 1)[-1] == name]
            if not found:
                problems.append(f"{name}: not in the .xo")
                continue
            good = sha256(path)
            for m in found:
                got = hashlib.sha256(zf.read(m)).hexdigest()
                if got == good:
                    continue
                if name == f"{top}.v" and orig.is_file() and got == sha256(orig):
                    problems.append(f"{m}: the original top, not the rewritten one (packed "
                                    "from the source work directory?)")
                else:
                    problems.append(f"{m}: not the file apply wrote (a tapa synth after "
                                    "apply regenerates the top)")
    return problems


CHECKLIST = """Before the link (docs/floorplan.md, "Before a floorplanned link"):
  1. Functional check: the same rewrite on a small TAPA design of your units, simulated
     before and after apply with identical outputs (tests/test_floorplan_function.py shows
     the form); and a Verilator elaboration of this rewritten top.
  2. After tapa pack: asp floorplan check {out} <the .xo> (the .xo holds the rewritten
     top and asp_fp_reg_stage.sv, asp_fp_rst_stage.sv, asp_fp_ctrl_local.sv; exit 2 if not).
  3. In the link's Vivado log, at the placer: ASP_FLOORPLAN_DONE <want> of <want> patterns;
     the Tcl stops the link with an error otherwise.
  4. floorplan.json came from a solve that exited 0 on these inputs (apply checked the
     digests it was given); the platform model was written from one checkpoint of this
     shell.
  5. The cell path {cell} is the compute unit's (from {cell_from}).
  6. Only the measured defaults: control SLR 0, relay levels 1 + 2 * distance, SLR-level
     floorplan.{slots}{detached}{relay_reset}"""


def apply(work: str | Path, floorplan: dict[str, Any], out: str | Path, *,
          cell: str | None = None, connectivity: str | Path | None = None,
          platform: str | Path | None = None, n_slrs: int | None = None,
          pblocks: dict[int, str] | None = None,
          allow_raw_reset: tuple[str, ...] = (), ctrl_hs: tuple[str, ...] = (),
          reset_tree: str = "slr") -> dict[str, Any]:
    """Copy the TAPA work directory ``work`` to ``out`` with its top rewritten, the helper
    modules in its ``hdl/``, and ``asp_floorplan/preplace.tcl``, ``report.json`` and the
    original top beside. Everything is built and checked first and written into a
    temporary sibling, which is moved to ``out`` only when complete. ``cell``: the kernel's
    cell in the link, else from the ``nk=`` line of ``connectivity`` (or of the
    connectivity the floorplan was solved with)."""
    import tempfile

    work, out = Path(work).resolve(), Path(out).resolve()
    if not (work / "graph.json").is_file():
        raise FloorplanError(f"{work}: no graph.json. apply rewrites TAPA work directories "
                             "only; a design without TAPA does its rewrite by hand "
                             "(docs/floorplan.md, 'Without TAPA')")
    if out.exists():
        raise FloorplanError(f"{out} exists: apply writes a fresh copy of the work directory")
    if out == work or work in out.parents:
        raise FloorplanError(f"{out} is inside the work directory {work}: write the copy "
                             "beside it")
    graph = json.loads((work / "graph.json").read_text())
    top = graph["top"]
    conn = Path(connectivity) if connectivity else None
    plat = Path(platform) if platform else None
    notes = check_floorplan(floorplan, work, top, platform=plat, connectivity=conn)
    if conn is not None and conn.is_file():
        from . import graph as gm

        text = conn.read_text()
        over = gm.port_budget(gm.parse_connectivity(text), gm.connectivity_platform(text)
                              or floorplan.get("shell"))
        if over:
            raise FloorplanError("; ".join(over))
    raw_slr = floorplan.get("slr") or {}
    if not raw_slr or not all(isinstance(v, int) and not isinstance(v, bool)
                              for v in raw_slr.values()):
        raise FloorplanError("the floorplan's slr is not a map of task to SLR number")
    slr = dict(raw_slr)
    slot = None
    whole: frozenset[int] = frozenset()
    if floorplan.get("slots") == "half":
        slot = dict(floorplan.get("slot") or {})
        from . import platform as pm

        # a whole-SLR slot: recorded by solve, and any task's slot without a half
        whole = frozenset(int(s) for s in floorplan.get("whole_slrs") or []) | frozenset(
            pm.parse_slot(x)[0] for x in slot.values() if pm.parse_slot(x)[1] is None)
        if not floorplan.get("grid"):
            raise FloorplanError("a floorplan of half-SLR slots without its grid: solve again")
    if cell:
        cell_from = "--cell"
    else:
        recorded = ((floorplan.get("inputs") or {}).get("connectivity") or {}).get("path")
        src_conn = conn or (Path(recorded) if recorded else None)
        if src_conn is None or not src_conn.is_file():
            raise FloorplanError("no kernel cell: give --connectivity (its nk= line names "
                                 "the compute unit) or --cell level0_i/ulp/<instance>/inst")
        if conn is None and ((floorplan.get("inputs") or {}).get("connectivity") or {}).get(
                "sha256") != sha256(src_conn):
            raise FloorplanError(f"{src_conn} changed since the solve: give --connectivity")
        cell, cell_from = cu_cell(src_conn, top), f"the nk= line of {src_conn}"
    n = n_slrs or (max([*slr.values(), 0]) + 1)
    src = (work / "hdl" / f"{top}.v").read_text()
    custom = frozenset(custom_rtl(work))
    new, plan = rewrite_top(src, graph, slr, n_slrs=n, allow_raw_reset=allow_raw_reset,
                            custom=custom, ctrl_hs=ctrl_hs, reset_tree=reset_tree, slot=slot,
                            whole=whole)
    pbs: dict[Any, str] = dict(pblocks or {s: f"pblock_dynamic_SLR{s}" for s in range(n)})
    if slot is not None:
        from . import platform as pm

        pbs.update({sl: slot_pblock(sl) for s in range(n) for sl in
                    (pm.slot_name(s, 0), pm.slot_name(s, 1))})
    tcl_text = preplace_tcl(plan, cell, pbs, floorplan.get("grid"))
    report = {"format": FORMAT, "top": top, "work": str(work), "cell": cell,
              "cell_from": cell_from, "checked": notes,
              "hand_written": bool(floorplan.get("hand_written")), "custom_rtl": sorted(custom),
              "ctrl_hs": sorted(ctrl_hs), "slots": floorplan.get("slots") or "slr",
              "pins_wanted": sum(len(v) for v in pin_list(plan, pbs).values()), **plan,
              "helper_pins": {str(s): v for s, v in plan["helper_pins"].items()},
              "intra_fifos": {str(s): v for s, v in plan["intra_fifos"].items()},
              "async_mmap": {str(s): v for s, v in plan["async_mmap"].items()}}
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f".{out.name}.", dir=out.parent))
    try:
        stage = tmp / "work"
        shutil.copytree(work, stage, symlinks=True)
        (stage / "hdl" / f"{top}.v").write_text(new)
        for name, path in SOURCES.items():
            shutil.copyfile(path, stage / "hdl" / f"{name}.sv")
        # what apply wrote into hdl/, by digest: asp export pack accepts these files in a
        # work directory (and only as written), the rest must be the compile's
        report["written"] = {f"hdl/{top}.v": sha256(stage / "hdl" / f"{top}.v"),
                             **{f"hdl/{n}.sv": sha256(stage / "hdl" / f"{n}.sv")
                                for n in SOURCES}}
        meta = stage / "asp_floorplan"
        meta.mkdir()
        (meta / f"{top}.orig.v").write_text(src)  # what was rewritten, to diff against
        report["tcl"] = str(out / "asp_floorplan" / "preplace.tcl")
        (meta / "preplace.tcl").write_text(tcl_text)
        (meta / "report.json").write_text(json.dumps(report, indent=1) + "\n")
        stage.rename(out)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    det = report.get("detached_pipelined") or []
    deepest = max((r["level"] for r in report["relays"]), default=0)
    item = 8 if report.get("detached_pipelined") else 7
    report["checklist"] = CHECKLIST.format(cell=cell, cell_from=cell_from, out=out, relay_reset=(
        f"\n  {item}. Relay stations up to LEVEL {deepest}: TAPA's fifo_reg stages have no "
        f"reset, so a reset flushes them only when ap_rst_n is held low for at least {deepest - 1} "
        f"cycles plus the reset tree's latency ({DETACHED_MIN_RESET[reset_tree]}); XRT's and "
        "TAPA's own resets are far longer." if deepest else ""), slots=(
        " NOT MEASURED HERE: half-SLR slots (child pblocks of the SLR's dynamic region, "
        "made by the Tcl at the placer: its log shows ASP_FLOORPLAN_SLOT per slot; a "
        "left-right crossing pipelined as one SLR crossing). No link has used them yet."
        if slot is not None else ""), detached=(
        f"\n  7. Detached task(s) outside the control SLR ({', '.join(det)}): ap_rst_n held "
        f"low for at least {DETACHED_MIN_RESET[reset_tree]} cycles (their held start goes "
        "through stage registers without a reset; a shorter reset leaves it in them: "
        "tests/test_floorplan_reset.py). XRT's and TAPA's own resets are far longer."
        if det else ""))
    return report
