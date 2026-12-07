"""``asp export rtl UNIT --wrap tapa``: the unit as the custom RTL of a TAPA task.

A TAPA task written in RTL replaces the stub TAPA generates for a C++ task signature;
its ports must be the stub's: ``ap_clk``, ``ap_rst_n``, ``ap_ctrl_hs`` (``ap_start``,
``ap_done``, ``ap_idle``, ``ap_ready``), per ``tapa::istream<T>& x`` the FIFO read side
``x_s_dout`` / ``x_s_empty_n`` / ``x_s_read`` and the peek side ``x_peek_dout`` /
``x_peek_empty_n`` / ``x_peek_read``, per ``tapa::ostream<T>& x`` the write side
``x_s_din`` / ``x_s_full_n`` / ``x_s_write`` and ``x_peek``, and one input per scalar.
A FIFO word is the type's bits plus TAPA's end-of-transfer (EoT) bit on top: driven 0 on
every word the wrapper writes (it never closes an ostream); on an istream a word with the
bit set (the token a producer's ``close()`` writes) is read and dropped while a call runs,
never handed to the unit, and never read between calls (it waits for the next call). A
producer may therefore close its stream after each call's data or never. The builders
of 2026-11-24 wrote this wrapper by hand twice (X2, X4); this module writes it from the
unit's ports (``ports.json``), as the design note ``docs/design/foreign-memory-adapter.md``
(section 3.1) lays out:

- every valid/ready stream of the unit becomes a FIFO: an input stream an istream
  (``valid = empty_n`` while the call runs, ``read = valid & ready``), an output stream an
  ostream (``write = valid & full_n``, ``ready = full_n``); the word is the stream's
  payload ports packed little-end first, ``*_data`` first, then the others in port order
  (``in``: data | last; ``rsp``: data | tag | last);
- the memory-path read port (``req_*`` out, ``rsp_*`` in) is two such FIFOs to a memory
  task the TAPA design provides, plus one **end-of-call word** on ``req`` after the unit's
  ``done`` (the request word with its top bit set and the rest 0), so a memory task that
  loops on words can stop: request word ``addr | beats | tag | eoc``;
- the ``cfg_*`` inputs become scalars, registered when the call is accepted; the operand
  table (``cfg_opnd_base``, ``cfg_opnd_bytes``) one scalar per operand
  (``cfg_opnd_base_<k>``, ``cfg_opnd_bytes_<k>``);
- ``ap_ctrl_hs`` around one call: ``ap_ready`` with the accepted ``ap_start``, the unit's
  ``start`` one cycle later (it sees its configuration registered), ``ap_done`` for one
  cycle with the end-of-call word (without a memory port: the cycle after ``done``),
  ``ap_idle`` between calls.

The wrapper is wiring and one three-state control (one job: the FIFO face of a unit); a
FIFO handshake is not valid/ready (a write that follows ``full_n`` is that protocol's
rule), and the unit's own valid/ready contract is kept on its side. Not in it: a
register stage on the FIFO side (the design note's ``spill_register``s; the wrapped
unit's paths reach the FIFO ports combinationally, as the hand-written ones did), bursts
(the memory task decides how it reads), the write port, several engines, a clock
crossing. ``<task>_words.h`` (C++) gives the memory task the same word layout.
"""

from __future__ import annotations

import re
from typing import Any

from .rtl import ExportUsage

CLOCKS = ("clk", "ap_clk", "clock", "aclk")
RESETS = {"rst_n": 0, "ap_rst_n": 0}
EOT = 1  # TAPA's end-of-transfer bit above every FIFO word


def _streams(ports: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The valid/ready streams of ``ports`` by name (``<p>_valid`` / ``<p>_ready``) with
    their payload ports (``<p>_*``, ``*_data`` first)."""
    by = {p["name"]: p for p in ports}
    out = []
    for p in ports:
        n = p["name"]
        if not n.endswith("_valid"):
            continue
        label = n[: -len("_valid")]
        ready = f"{label}_ready"
        if ready not in by:
            continue
        direction = "in" if p["direction"] == "input" else "out"
        want = "input" if direction == "in" else "output"
        payload = [q for q in ports if q["name"].startswith(label + "_")
                   and q["name"] not in (n, ready) and q["direction"] == want]
        payload.sort(key=lambda q: (not q["name"].endswith("_data"),
                                    ports.index(q)))
        fields, lo = [], 0
        for q in payload:
            fields.append({"port": q["name"], "field": q["name"][len(label) + 1:],
                           "lo": lo, "width": int(q["width"])})
            lo += int(q["width"])
        out.append({"label": label, "direction": direction, "valid": n, "ready": ready,
                    "fields": fields, "width": lo})
    return out


def _split(streams: list[dict[str, Any]], ports: list[dict[str, Any]],
           bundles: dict[str, Any]) -> tuple[list[dict[str, Any]], list[str]]:
    """Each stream whose valid is a bundle's (``bundles``: valid port -> its count as the
    header writes it, ``[stream x N]``) as its N element streams ``<label>_<k>``: bit k
    of the valid and the ready, slice k of every payload port (a width of N slices, else a
    problem). N is the valid's width at the export's point. An element's fields name the
    wires of its slice (``<port>_<k>``) and the unit port (``unit_port``)."""
    width = {q["name"]: int(q["width"]) for q in ports}
    out, problems = [], []
    for st in streams:
        if st["valid"] not in bundles:
            wide = [x for x in (st["valid"], st["ready"]) if width.get(x, 1) != 1]
            if wide:  # since 2026-11-27: one FIFO with a 1-bit valid on a wide port
                problems.append(f"stream {st['label']}: {', '.join(wide)} "
                                f"{'is' if len(wide) == 1 else 'are'} "
                                f"{width[wide[0]]} bits; a stream's valid and ready are one "
                                "bit, N streams in one port group are a bundle the header "
                                f"declares `[stream x N]`")
            out.append(st)  # refused above; its ports are not reported again
            continue
        b = bundles[st["valid"]]
        decl = b if isinstance(b, dict) else {"count": str(b), "value": None}
        if decl["value"] is None and str(decl["count"]).isdigit():
            decl = {**decl, "value": int(decl["count"])}
        bundles[st["valid"]] = decl["count"]
        n = width[st["valid"]]
        if decl["value"] is not None and decl["value"] != n:
            problems.append(f"bundle {st['label']} [stream x {decl['count']}]: "
                            f"{st['valid']} is {n} bits, the header declares "
                            f"{decl['count']} = {decl['value']} streams")
            out.append(st)  # refused above; its ports are not reported again
            continue
        if width.get(st["ready"]) != n:
            problems.append(f"bundle {st['label']} [stream x {bundles[st['valid']]}]: "
                            f"{st['ready']} is {width.get(st['ready'])} bits, {st['valid']} "
                            f"{n}")
            out.append(st)  # refused above; its ports are not reported again
            continue
        bad = [f["port"] for f in st["fields"] if f["width"] % n]
        if bad:
            problems.append(f"bundle {st['label']} [stream x {bundles[st['valid']]}]: "
                            f"{', '.join(bad)} not {n} slices of one width (stream k is "
                            "[k*W +: W] of each payload port)")
            out.append(st)  # refused above; its ports are not reported again
            continue
        for k in range(n):
            fields, lo = [], 0
            for f in st["fields"]:
                w = f["width"] // n
                fields.append({"port": f"{f['port']}_{k}", "field": f["field"], "lo": lo,
                               "width": w, "unit_port": f["port"]})
                lo += w
            out.append({**st, "label": f"{st['label']}_{k}", "fields": fields, "width": lo,
                        "bundle": {"label": st["label"], "k": k, "n": n,
                                   "count": bundles[st["valid"]]}})
    return out, problems


MODES = ("call", "detached", "frames")
FRAMES = "cfg_frames"  # the frame-count scalar of --call frames


def plan(ports: list[dict[str, Any]], top: str, task: str | None = None,
         names: dict[str, str] | None = None, mode: str = "call",
         bundles: dict[str, str] | None = None) -> dict[str, Any]:
    """The wrapper of unit ``top`` (its ports as ``ports.json`` lists them): the task's
    name, its scalars, FIFOs and word layouts (module docstring). ``names``: stream label
    -> FIFO argument name (default: the label). ``mode``: ``call`` (the unit's own
    ``start``/``done``), ``detached`` (a free-running unit, ``invoke<tapa::detach>``) or
    ``frames`` (a free-running unit called for ``cfg_frames`` output frames). ``bundles``:
    the header's ``[stream x N]`` groups (valid port -> N as written); each becomes N
    FIFOs, ``<fifo>_<k>`` (2026-11-27: the linear engine's N weight streams). Raises
    :class:`ExportUsage` for a unit it cannot wrap."""
    if mode not in MODES:
        raise ExportUsage(f"--wrap tapa: mode {mode!r}: one of {', '.join(MODES)}")
    names = dict(names or {})
    by = {p["name"]: p for p in ports}
    problems = []
    clock = next((c for c in CLOCKS if by.get(c, {}).get("direction") == "input"), None)
    reset = next((r for r in RESETS if by.get(r, {}).get("direction") == "input"), None)
    if clock is None:
        problems.append("no clock input (clk)")
    if reset is None:
        problems.append("no active-low reset input (rst_n)")
    has_call = (by.get("start", {}).get("direction") == "input"
                and by.get("done", {}).get("direction") == "output")
    if mode == "call" and not has_call:
        for name, d in (("start", "input"), ("done", "output")):
            if by.get(name, {}).get("direction") != d:
                problems.append(f"no {d} {name!r} (the call's start and done; a free-running "
                                "unit is wrapped with --detached or --call frames)")
    if mode != "call" and ("start" in by or "done" in by):
        problems.append(f"--{'detached' if mode == 'detached' else 'call frames'}: the unit "
                        "has start/done of its own: wrap it as a call (the default)")
    streams, split_problems = _split(_streams(ports), ports, dict(bundles or {}))
    problems += split_problems
    labels = {s["label"] for s in streams} | {s["bundle"]["label"] for s in streams
                                              if "bundle" in s}
    bundled = {s["bundle"]["label"] for s in streams if "bundle" in s}
    if bundled & {"req", "rsp"}:
        problems.append("a memory-path read port (req, rsp) cannot be a bundle: one port "
                        "per unit, its own req/rsp FIFO pair")
    memory = "req" in labels and "rsp" in labels and not (bundled & {"req", "rsp"}) and \
        next(s for s in streams if s["label"] == "req")["direction"] == "out"
    if memory and mode != "call":
        problems.append("a memory-path read port ends a call with its end-of-call word after "
                        "the unit's done: only a unit with start/done can have one")
    frames_on, frames_in = None, []
    if mode == "frames":
        # a call of N frames reads each input to its N-th last and writes N frames on the
        # one output; anything else (a second output, an input without last) could leave
        # words in the unit or the FIFOs for the next call, which no reset clears
        def framed(st):
            return any(f["field"] == "last" for f in st["fields"])
        outs = [st for st in streams if st["direction"] == "out"]
        ins = [st for st in streams if st["direction"] == "in"]
        if len(outs) != 1:
            problems.append("--call frames needs exactly one output stream (its frames end "
                            f"the call); the unit has {len(outs)}: "
                            f"{[st['label'] for st in outs]}")
        elif not framed(outs[0]):
            problems.append(f"--call frames: output stream {outs[0]['label']!r} has no last "
                            "field to count frames by")
        else:
            frames_on = outs[0]["label"]
        unframed = [st["label"] for st in ins if not framed(st)]
        if unframed:
            problems.append(f"--call frames: input streams without last {unframed}: a call "
                            "could not tell where its input ends")
        frames_in = [st["label"] for st in ins]
    unknown = sorted(set(names) - labels)
    if unknown:
        problems.append(f"--stream names {unknown}: the unit's streams are {sorted(labels)}")
    used = {clock, reset, "start", "done"}
    for s in streams:
        used |= {s["valid"], s["ready"], *(f.get("unit_port", f["port"]) for f in s["fields"])}
    scalars: list[dict[str, Any]] = []
    n_opnd = None
    if "cfg_opnd_bytes" in by and "cfg_opnd_base" in by:
        n_opnd = int(by["cfg_opnd_bytes"]["width"]) // 32
        aw = int(by["cfg_opnd_base"]["width"]) // max(1, n_opnd)
        if n_opnd < 1 or aw > 64 or aw * n_opnd != int(by["cfg_opnd_base"]["width"]):
            problems.append("cfg_opnd_base / cfg_opnd_bytes are not an operand table of "
                            "32-bit sizes and addresses of at most 64 bits")
        for k in range(max(0, n_opnd)):
            scalars.append({"name": f"cfg_opnd_base_{k}", "width": aw,
                            "port": "cfg_opnd_base", "lo": k * aw})
        for k in range(max(0, n_opnd)):
            scalars.append({"name": f"cfg_opnd_bytes_{k}", "width": 32,
                            "port": "cfg_opnd_bytes", "lo": k * 32})
        used |= {"cfg_opnd_base", "cfg_opnd_bytes"}
    for p in ports:
        if p["name"] in used or p["direction"] != "input":
            continue
        if p["name"].startswith("cfg_") and int(p["width"]) <= 64:
            scalars.append({"name": p["name"], "width": int(p["width"]), "port": p["name"],
                            "lo": 0})
            used.add(p["name"])
    if mode == "frames" and not any(x["name"] == FRAMES for x in scalars):
        # the wrapper's own scalar: the call's frame count (the unit does not see it)
        scalars.append({"name": FRAMES, "width": 32, "port": None, "lo": 0})
    left_in = [p["name"] for p in ports if p["name"] not in used and p["direction"] == "input"]
    if left_in:
        problems.append(f"inputs the wrapper cannot drive: {left_in} (a scalar is a cfg_* "
                        "input of at most 64 bits; a stream is <p>_valid/<p>_ready)")
    if problems:
        raise ExportUsage(f"--wrap tapa: {top}: " + "; ".join(problems))
    unconnected = [p["name"] for p in ports if p["name"] not in used]
    fifos = []
    for s in streams:
        f = dict(s)
        b = s.get("bundle")
        f["fifo"] = (names.get(s["label"]) or f"{names[b['label']]}_{b['k']}"
                     if b and b["label"] in names else names.get(s["label"], s["label"]))
        if not re.fullmatch(r"[A-Za-z_]\w*", f["fifo"]):
            raise ExportUsage(f"--stream {s['label']}={f['fifo']}: not a C++/Verilog name")
        if memory and s["label"] == "req":
            f["eoc"] = s["width"]
            f["width"] = s["width"] + 1
        f["kind"] = "istream" if s["direction"] == "in" else "ostream"
        fifos.append(f)
    taken = [f["fifo"] for f in fifos]
    clash = sorted({x for x in taken if taken.count(x) > 1})
    if clash:
        raise ExportUsage(f"--wrap tapa: {top}: two FIFOs named {', '.join(clash)} (a "
                          "bundle's elements are <name>_<k>; --stream names each stream "
                          "once)")
    order = {"in": 0, "out": 2}
    fifos.sort(key=lambda f: (order.get(f["direction"], 1), f["label"] in ("req", "rsp")))
    t = task or f"{top}_tapa"
    return {"task": t, "core": f"{t}_core", "unit": top, "clock": clock, "reset": reset,
            "mode": mode, "frames_on": frames_on, "frames_in": frames_in,
            "memory": memory, "n_opnd": n_opnd, "scalars": scalars, "fifos": fifos,
            "unconnected_outputs": unconnected, "eot_bit": True}


def wrapper_ports(p: dict[str, Any]) -> list[dict[str, Any]]:
    """The wrapper's ports (name, direction, width), in order: what TAPA's stub has."""
    out = [{"name": n, "direction": d, "width": 1} for n, d in (
        ("ap_clk", "input"), ("ap_rst_n", "input"), ("ap_start", "input"),
        ("ap_done", "output"), ("ap_idle", "output"), ("ap_ready", "output"))]
    for f in p["fifos"]:
        w, x = f["width"] + EOT, f["fifo"]
        if f["kind"] == "istream":
            out += [{"name": f"{x}_s_dout", "direction": "input", "width": w},
                    {"name": f"{x}_s_empty_n", "direction": "input", "width": 1},
                    {"name": f"{x}_s_read", "direction": "output", "width": 1},
                    {"name": f"{x}_peek_dout", "direction": "input", "width": w},
                    {"name": f"{x}_peek_empty_n", "direction": "input", "width": 1},
                    {"name": f"{x}_peek_read", "direction": "output", "width": 1}]
        else:
            out += [{"name": f"{x}_s_din", "direction": "output", "width": w},
                    {"name": f"{x}_s_full_n", "direction": "input", "width": 1},
                    {"name": f"{x}_s_write", "direction": "output", "width": 1},
                    {"name": f"{x}_peek", "direction": "input", "width": w}]
    out += [{"name": s["name"], "direction": "input", "width": s["width"]}
            for s in p["scalars"]]
    return out


def _vec(w: int) -> str:
    return f"[{w - 1}:0] " if w > 1 else ""


def _layout(f: dict[str, Any]) -> str:
    parts = [f"{x['field']} [{x['lo'] + x['width'] - 1}:{x['lo']}]" if x["width"] > 1
             else f"{x['field']} [{x['lo']}]" for x in f["fields"]]
    if "eoc" in f:
        parts.append(f"eoc [{f['eoc']}]")
    eot = "(0)" if f["kind"] == "ostream" else "(a token with it set is dropped)"
    return " | ".join(parts) + f" | end-of-transfer [{f['width']}] {eot}"


MODE_TEXT = {
    "call": "ap_ctrl_hs, one call per start: the unit's own start/done",
    "detached": "detached (invoke<tapa::detach>): free-running, ap_start held high by TAPA "
                "from the first kernel start until reset, ap_done never, scalars not latched",
    "frames": "ap_ctrl_hs, one call per start: the call reads cfg_frames frames from each "
              "input and ends when it has written cfg_frames output frames (the unit has no "
              "start/done)",
}


def render(p: dict[str, Any]) -> str:
    """The wrapper's SystemVerilog core (one module, ``p["core"]``; the task's module is
    the Verilog-2001 shell :func:`shell` around it)."""
    t, u, core, mode = p["task"], p["unit"], p["core"], p.get("mode", "call")
    lines = ["// GENERATED by asp export rtl --wrap tapa (agentsparse); never edit by hand.",
             f"// {core}: unit {u} as the custom RTL of the TAPA task {t} (its Verilog-2001",
             f"// shell {t}.v instantiates this core). {MODE_TEXT[mode]}.",
             "// FIFO words, little-end first (docs/export.md, --wrap tapa):"]
    for f in p["fifos"]:
        lines.append(f"//   {f['kind']} {f['fifo']} ({f['width']} bits): {_layout(f)}")
    if p["memory"]:
        lines.append(f"// After the unit's done one end-of-call word goes to {_fifo(p, 'req')}"
                     " (eoc set, the rest 0), with ap_done.")
    lines.append("// End-of-transfer bit: 0 on every word written; an input word with it set (a "
                 "producer's close())")
    lines.append("// is read and dropped while the task runs, never given to the unit"
                 + (", never read between calls." if mode != "detached" else "."))
    if p["unconnected_outputs"]:
        lines.append(f"// Unit outputs left open: {', '.join(p['unconnected_outputs'])}.")
    ports = wrapper_ports(p)
    decl = []
    for q in ports:
        d = "input " if q["direction"] == "input" else "output"
        decl.append(f"    {d} logic {_vec(q['width'])}{q['name']}")
    lines += [f"module {core} (", ",\n".join(decl), ");"]
    latched = mode != "detached"
    if mode == "detached":
        lines += ["  logic run;  // TAPA holds ap_start high from the first start until reset",
                  "  assign run      = ap_start;",
                  "  assign ap_ready = ap_start;",
                  "  assign ap_done  = 1'b0;",
                  "  assign ap_idle  = 1'b0;", ""]
    else:
        lines += ["  typedef enum logic [1:0] {IDLE, RUN, FIN} state_e;",
                  "  state_e st_q;",
                  "  logic   run, fin;"]
        if mode == "call":
            lines.append("  logic   start_q, u_done;")
        else:
            lines += ["  logic [31:0] count_q;  // output frames of the call so far",
                      "  logic   frame_end, out_open, all_in;"]
            for lbl in p["frames_in"]:
                lines += [f"  logic [31:0] in_count_{lbl}_q;  // frames read from {lbl} so far",
                          f"  logic   in_end_{lbl}, in_open_{lbl};"]
        for sc in p["scalars"]:
            lines.append(f"  logic {_vec(sc['width'])}{sc['name']}_q;")
        lines += ["", "  assign run     = st_q == RUN;",
                  "  assign ap_idle  = st_q == IDLE;",
                  "  assign ap_ready = ap_start && st_q == IDLE;"]
        if mode == "frames":
            lines += [f"  // each input read up to its {FRAMES}-th last, the output written up "
                      "to its",
                      "  // own: no word is taken from the next call or left for it",
                      f"  assign out_open = run && count_q != {FRAMES}_q;"]
            for lbl in p["frames_in"]:
                lines.append(f"  assign in_open_{lbl} = run && in_count_{lbl}_q != {FRAMES}_q;")
            lines.append("  assign all_in  = " + (" && ".join(
                f"in_count_{lbl}_q == {FRAMES}_q" for lbl in p["frames_in"]) or "1'b1") + ";")
        if p["memory"]:
            rq = _fifo(p, "req")
            lines += [f"  assign fin     = st_q == FIN && {rq}_s_full_n;  // the end-of-call word"]
        else:
            lines += ["  assign fin     = st_q == FIN;"]
        lines += ["  assign ap_done = fin;", "",
                  "  always_ff @(posedge ap_clk) begin",
                  "    if (!ap_rst_n) begin",
                  "      st_q    <= IDLE;"]
        if mode == "call":
            lines += ["      start_q <= 1'b0;", "    end else begin", "      start_q <= 1'b0;",
                      "      unique case (st_q)",
                      "        IDLE: if (ap_start) begin",
                      "          st_q    <= RUN;",
                      "          start_q <= 1'b1;  // the unit starts on its registered "
                      "configuration",
                      "        end",
                      "        RUN: if (u_done) st_q <= FIN;"]
        else:
            zero = ["          count_q <= '0;"] + [f"          in_count_{lbl}_q <= '0;"
                                                    for lbl in p["frames_in"]]
            lines += ["      count_q <= '0;", "    end else begin",
                      "      unique case (st_q)",
                      "        IDLE: if (ap_start) begin", *zero,
                      f"          st_q    <= ({FRAMES} == 32'd0) ? FIN : RUN;",
                      "        end",
                      "        RUN: begin",
                      "          if (frame_end) count_q <= count_q + 32'd1;"]
            for lbl in p["frames_in"]:
                lines.append(f"          if (in_end_{lbl}) in_count_{lbl}_q <= "
                             f"in_count_{lbl}_q + 32'd1;")
            lines += [f"          if (count_q == {FRAMES}_q && all_in) st_q <= FIN;",
                      "        end"]
        lines += ["        FIN: if (fin) st_q <= IDLE;",
                  "        default: st_q <= IDLE;",
                  "      endcase",
                  "    end",
                  "  end", ""]
        if p["scalars"]:
            lines.append("  always_ff @(posedge ap_clk) begin  // configuration, taken with the "
                         "call")
            lines.append("    if (st_q == IDLE && ap_start) begin")
            for sc in p["scalars"]:
                lines.append(f"      {sc['name']}_q <= {sc['name']};")
            lines += ["    end", "  end", ""]
    conns = {p["clock"]: "ap_clk", p["reset"]: "ap_rst_n"}
    if mode == "call":
        conns.update({"start": "start_q", "done": "u_done"})
    for f in p["fifos"]:
        x = f["fifo"]
        lines.append(f"  // {f['kind']} {x}: the unit's {f['label']} stream")
        lines.append(f"  logic u_{f['label']}_valid, u_{f['label']}_ready;")
        for fld in f["fields"]:
            lines.append(f"  logic {_vec(fld['width'])}u_{fld['port']};")
            if "bundle" not in f:
                conns[fld["port"]] = f"u_{fld['port']}"
        if "bundle" not in f:
            conns[f["valid"]] = f"u_{f['label']}_valid"
            conns[f["ready"]] = f"u_{f['label']}_ready"
        if f["kind"] == "istream":
            for fld in f["fields"]:
                rng = f"{fld['lo'] + fld['width'] - 1}:{fld['lo']}" if fld["width"] > 1 \
                    else str(fld["lo"])
                lines.append(f"  assign u_{fld['port']} = {x}_s_dout[{rng}];")
            eot = f"{x}_s_dout[{f['width']}]"  # TAPA's end-of-transfer bit
            lbl = f["label"]
            gate = f"in_open_{lbl}" if mode == "frames" else "run"
            lines += [f"  logic {x}_eot;  // a closing producer's token: read, dropped",
                      f"  assign {x}_eot = {x}_s_empty_n && {eot} && run;",
                      f"  assign u_{lbl}_valid = {x}_s_empty_n && !{eot} && {gate};",
                      f"  assign {x}_s_read = (u_{lbl}_valid && u_{lbl}_ready) "
                      f"|| {x}_eot;",
                      f"  assign {x}_peek_read = 1'b0;"]
            if mode == "frames":
                last = next(fl["port"] for fl in f["fields"] if fl["field"] == "last")
                lines.append(f"  assign in_end_{lbl} = u_{lbl}_valid && u_{lbl}_ready && "
                             f"u_{last};")
        else:
            word = "{" + ", ".join(f"u_{fld['port']}" for fld in reversed(f["fields"])) + "}"
            if "eoc" in f:
                body = f["width"] - 1
                lines += [f"  assign u_{f['label']}_ready = {x}_s_full_n && st_q == RUN;",
                          f"  assign {x}_s_write = (u_{f['label']}_valid && "
                          f"u_{f['label']}_ready) || fin;",
                          f"  assign {x}_s_din = fin ? {{1'b0, 1'b1, {body}'d0}} : "
                          f"{{1'b0, 1'b0, {word}}};"]
            elif mode == "frames":  # written only while the call owes frames
                last = next(fl["port"] for fl in f["fields"] if fl["field"] == "last")
                lines += [f"  assign u_{f['label']}_ready = {x}_s_full_n && out_open;",
                          f"  assign {x}_s_write = u_{f['label']}_valid && {x}_s_full_n "
                          "&& out_open;",
                          f"  assign {x}_s_din = {{1'b0, {word}}};",
                          f"  assign frame_end = {x}_s_write && u_{last};"]
            else:
                lines += [f"  assign u_{f['label']}_ready = {x}_s_full_n;",
                          f"  assign {x}_s_write = u_{f['label']}_valid && {x}_s_full_n;",
                          f"  assign {x}_s_din = {{1'b0, {word}}};"]
        lines.append("")
    # a bundle's unit ports: its elements' wires, element N-1 first (bit k is element k)
    groups: dict[str, list[dict[str, Any]]] = {}
    for f in p["fifos"]:
        if "bundle" in f:
            groups.setdefault(f["bundle"]["label"], []).append(f)
    for els in groups.values():
        els = sorted(els, key=lambda e: -e["bundle"]["k"])
        conns[els[0]["valid"]] = "{" + ", ".join(f"u_{e['label']}_valid" for e in els) + "}"
        conns[els[0]["ready"]] = "{" + ", ".join(f"u_{e['label']}_ready" for e in els) + "}"
        for i, fld in enumerate(els[0]["fields"]):
            conns[fld["unit_port"]] = "{" + ", ".join(f"u_{e['fields'][i]['port']}"
                                                      for e in els) + "}"
    for sc in p["scalars"]:
        if sc["port"] == sc["name"]:
            conns[sc["port"]] = f"{sc['name']}_q" if latched else sc["name"]
    for port in ("cfg_opnd_base", "cfg_opnd_bytes"):
        parts = [sc for sc in p["scalars"] if sc["port"] == port]
        if parts:
            sfx = "_q" if latched else ""
            conns[port] = "{" + ", ".join(f"{sc['name']}{sfx}" for sc in reversed(parts)) + "}"
    for name in p["unconnected_outputs"]:
        conns[name] = ""
    width = max(len(k) for k in conns)
    pins = [f"      .{k:<{width}} ({v})" for k, v in conns.items()]
    unused = [f", {f['fifo']}_peek_dout, {f['fifo']}_peek_empty_n" if f["kind"] == "istream"
              else f", {f['fifo']}_peek" for f in p["fifos"]]
    if mode == "detached" and any(sc["port"] is None for sc in p["scalars"]):
        unused.append(", " + ", ".join(sc["name"] for sc in p["scalars"] if sc["port"] is None))
    lines += [f"  {u} u_unit (", ",\n".join(pins), "  );", "",
              "  logic unused;",
              "  assign unused = &{1'b0" + "".join(unused) + "};",
              f"endmodule : {core}", ""]
    return "\n".join(lines)


def shell(p: dict[str, Any]) -> str:
    """``<task>.v``: the task's module in Verilog-2001 with TAPA's own port list (non-ANSI
    ports, as its template ``work/template/<task>.v`` declares them), instantiating the
    SystemVerilog core. TAPA's pack replaces template files by name and checks the ports
    of ``.v`` files only, with a parser that takes no SystemVerilog (2026-11-27: the
    wrapper as ``<task>.sv`` sat beside the template ``<task>.v``, two modules of one name
    in the project, and the port check never ran)."""
    t, ports = p["task"], wrapper_ports(p)
    lines = ["// GENERATED by asp export rtl --wrap tapa (agentsparse); never edit by hand.",
             f"// {t}: TAPA task shell (Verilog-2001, its template's ports) around {p['core']}.",
             f"module {t} (", ",\n".join(f"  {q['name']}" for q in ports), ");"]
    for q in ports:
        lines.append(f"  {q['direction']} {_vec(q['width'])}{q['name']};")
    lines += [f"  {p['core']} u_core (",
              ",\n".join(f"    .{q['name']}({q['name']})" for q in ports), "  );",
              "endmodule", ""]
    return "\n".join(lines)


def _fifo(p: dict[str, Any], label: str) -> str:
    return next(f["fifo"] for f in p["fifos"] if f["label"] == label)


def _const(s: str) -> str:
    return re.sub(r"\W", "_", s).upper()


def words_header(p: dict[str, Any]) -> str:
    """``<task>_words.h``: the FIFO word layout for the C++ side (the memory task, the
    tasks that feed and drain the unit) and the task's signature."""
    t = p["task"]
    lines = ["// GENERATED by asp export rtl --wrap tapa (agentsparse); never edit by hand.",
             f"// The FIFO words of the TAPA task {t} (unit {p['unit']}): field offsets and",
             "// widths, little-end first. TAPA adds its end-of-transfer bit above each word.",
             "#pragma once", "", f"namespace {t}_words {{"]
    for f in p["fifos"]:
        n = _const(f["fifo"])
        lines.append(f"// {f['kind']} {f['fifo']}: {_layout(f)}")
        lines.append(f"constexpr int {n}_W = {f['width']};")
        for fld in f["fields"]:
            c = _const(fld["field"])
            lines.append(f"constexpr int {n}_{c}_LO = {fld['lo']}, {n}_{c}_W = {fld['width']};")
        if "eoc" in f:
            lines.append(f"constexpr int {n}_EOC_LO = {f['eoc']};  // the end-of-call word: "
                         "this bit set, the rest 0; it gets no response")
    if p["n_opnd"]:
        lines.append(f"constexpr int N_OPND = {p['n_opnd']};")
    lines.append(f"}}  // namespace {t}_words")
    args = _args(p)
    lines += ["", "// The task's C++ declaration the RTL replaces (TAPA custom RTL; definitions"
              f" in {t}_task.h, or {t}_placeholder.h in a graph with async_mmap tasks):",
              f"//   void {t}(" + ",\n//       ".join(args) + ");"]
    if p.get("mode") == "detached":
        lines.append(f"// Invoke it detached: .invoke<tapa::detach>({t}, ...).")
    if p.get("mode") == "frames":
        lines.append(f"// {FRAMES}: the call's output frames ({p['frames_on']} words with last "
                     "set); the call ends after the last of them.")
    lines.append("")
    return "\n".join(lines)


def _args(p: dict[str, Any]) -> list[str]:
    """The task's C++ parameters, in the order of TAPA's ports."""
    args = [f"tapa::{f['kind']}<ap_uint<{f['width']}>>& {f['fifo']}" for f in p["fifos"]]
    return args + [f"ap_uint<{sc['width']}> {sc['name']}" for sc in p["scalars"]]


def _call_sim(p: dict[str, Any]) -> list[str]:
    names = [f["fifo"] for f in p["fifos"]] + [sc["name"] for sc in p["scalars"]]
    return ["#ifndef TAPA_TARGET_DEVICE_",
            f"  {p['task']}_sim({', '.join(names)});  // the Verilated RTL (asp export cmodel)",
            "#endif"]


def _sim_decl(p: dict[str, Any]) -> list[str]:
    return ["#ifndef TAPA_TARGET_DEVICE_",
            "// Software simulation: the task's RTL through Verilator, stepped against the",
            f"// TAPA streams (tapa/{p['task']}_sim.cpp: asp export cmodel --wrap tapa).",
            f"void {p['task']}_sim(" + ", ".join(_args(p)) + ");",
            "#endif"]


def task_header(p: dict[str, Any]) -> str:
    """``<task>_task.h``: the task's C++ definition for a graph, TAPA's custom-RTL form
    (``[[tapa::target("ignore")]]``): ``tapa compile`` writes its port template and ``asp
    export pack`` (or ``tapa pack --custom-rtl``) puts the RTL in its place; in software
    simulation the body runs the RTL through Verilator. Not for a graph that also has
    ``async_mmap`` tasks (TAPA's ignore stub keeps the other bodies and fails there): use
    :func:`placeholder_header`."""
    t = p["task"]
    return "\n".join(
        ["// GENERATED by asp export rtl --wrap tapa (agentsparse); never edit by hand.",
         f"// The TAPA task {t} (unit {p['unit']}), custom-RTL form: include it in the kernel",
         "// file before the top. In synthesis the RTL replaces it (asp export pack).",
         "#pragma once", "#include <ap_int.h>", "#include <tapa.h>", "", *_sim_decl(p), "",
         f'[[tapa::target("ignore")]] void {t}(' + ", ".join(_args(p)) + ") {",
         *_call_sim(p), "}", ""])


def placeholder_header(p: dict[str, Any]) -> str:
    """``<task>_placeholder.h``: the task as an ordinary HLS task whose body only touches
    each port once (so its stub has every port, widths and directions as TAPA's template),
    for a graph that also has ``async_mmap`` tasks: TAPA 0.1.20250815's ignore stub keeps
    the other task bodies verbatim and an ``async_mmap`` invoke does not compile there.
    ``asp export pack`` then removes the placeholder's generated RTL and puts the unit's in
    its place, and checks the result; in software simulation the body runs the RTL."""
    t = p["task"]
    touch = ["  ap_uint<64> acc = 0;"]
    for f in p["fifos"]:
        if f["kind"] == "istream":
            touch.append(f"  acc ^= ap_uint<64>({f['fifo']}.read());")
    for sc in p["scalars"]:
        touch.append(f"  acc ^= ap_uint<64>({sc['name']});")
    for f in p["fifos"]:
        if f["kind"] == "ostream":
            touch.append(f"  {f['fifo']}.write(ap_uint<{f['width']}>(acc));")
    return "\n".join(
        ["// GENERATED by asp export rtl --wrap tapa (agentsparse); never edit by hand.",
         f"// The TAPA task {t} (unit {p['unit']}), placeholder form for a graph with",
         "// async_mmap tasks: an HLS task touching each port once, replaced by the RTL in",
         "// asp export pack (which checks that no placeholder RTL is left in the XO).",
         "#pragma once", "#include <ap_int.h>", "#include <tapa.h>", "", *_sim_decl(p), "",
         f"void {t}(" + ", ".join(_args(p)) + ") {",
         *_call_sim(p)[:-1],
         "#else",
         "  // placeholder: replaced by the unit's RTL at pack time",
         *touch, "#endif", "}", ""])


def sim_body(p: dict[str, Any]) -> str:
    """``<task>_sim.cpp``: the software-simulation body of the task, the Verilated wrapper
    (``asp export cmodel --wrap tapa``) stepped one clock at a time against the TAPA
    streams: each istream's head (``try_peek``, its end-of-transfer token as the EoT bit)
    onto ``<x>_s_dout``/``<x>_s_empty_n`` (and the peek ports), ``full()`` onto
    ``<x>_s_full_n``; the read and write strobes sampled before the edge and applied after
    it; ``ap_start`` as TAPA drives it (held until ``ap_ready``; for a detached task held
    for good); until ``ap_done`` (a detached task never returns: TAPA leaves it running).
    TAPA's ``empty()``/``full()`` yield to its scheduler, so the loop does not starve the
    other tasks. It is the RTL itself, not a model of it.

    Each call starts from a fresh model out of reset unless the build defines
    ``ASP_SIM_KEEP_STATE``: then a joined task keeps one model for all calls, reset once,
    as on the card (2026-11-27: a frames call that read past its frames showed in neither
    TAPA simulation, both of which reset per call). A detached task has one model per
    kernel invoke either way."""
    t, mode = p["task"], p.get("mode", "call")
    L = ["// GENERATED by asp export cmodel --wrap tapa (agentsparse); never edit by hand.",
         f"// Software-simulation body of the TAPA task {t}: its RTL through Verilator.",
         "// Build: tapa g++ ... this file -I cmodel -I cmodel/obj -I <verilator>/include",
         "//   -I <verilator>/include/vltstd cmodel/obj/V<task>__ALL.a cmodel/obj/verilated.o",
         "//   cmodel/obj/verilated_threads.o -lpthread -latomic (manifest.json cmodel.tapa_sim)",
         "#include <cstdint>", "#include <vector>", "", "#include <ap_int.h>",
         "#include <tapa.h>", "",
         "// this task's ports header by its own path, under a name of its own: a graph with",
         "// several RTL tasks links one model each into the simulation",
         f"#define asp_gen asp_gen_{t}",
         '#include "../cmodel/asp_ports.h"', "",
         "namespace {",
         "template <int W>",
         "std::vector<uint8_t> bytes_of(const ap_uint<W>& v, bool top, int n) {",
         "  std::vector<uint8_t> b(n, 0);",
         "  for (int i = 0; i < W; ++i)",
         "    if (v[i]) b[i / 8] |= uint8_t(1u << (i % 8));",
         "  if (top) b[W / 8] |= uint8_t(1u << (W % 8));  // the end-of-transfer bit",
         "  return b;",
         "}",
         "template <int W>",
         "ap_uint<W> word_of(const std::vector<uint8_t>& b) {",
         "  ap_uint<W> v = 0;",
         "  for (int i = 0; i < W; ++i) v[i] = (b[i / 8] >> (i % 8)) & 1;",
         "  return v;",
         "}",
         "}  // namespace", "",
         f"void {t}_sim(" + ", ".join(_args(p)) + ") {"]
    if mode == "detached":
        L += ["  // detached: one model per kernel invoke (TAPA starts the task anew each time)",
              "  asp::Model<asp_gen::Unit> m;", "  const bool first = true;"]
    else:
        L += ["#ifdef ASP_SIM_KEEP_STATE",
              "  // one model for every call, reset once: as on the card, where a task is reset",
              "  // with the kernel, not per call (a call's leftover state meets the next one)",
              "  static asp::Model<asp_gen::Unit>* kept = nullptr;",
              "  const bool first = kept == nullptr;",
              "  if (first) kept = new asp::Model<asp_gen::Unit>;",
              "  asp::Model<asp_gen::Unit>& m = *kept;",
              "#else",
              "  // a model from reset for each call (TAPA's own simulations reset per call too)",
              "  asp::Model<asp_gen::Unit> m;",
              "  const bool first = true;",
              "#endif"]
    L += ["  if (first) {", '    m.set("ap_start", 0);']
    for f in p["fifos"]:
        x = f["fifo"]
        if f["kind"] == "istream":
            L += [f'    m.set("{x}_s_empty_n", 0);', f'    m.set("{x}_peek_empty_n", 0);']
        else:
            L.append(f'    m.set("{x}_s_full_n", 1);')
    L += ["    m.reset(16);", "  }"]
    for sc in p["scalars"]:
        if sc["width"] <= 64:
            L.append(f'  m.set("{sc["name"]}", uint64_t({sc["name"]}));')
        else:  # a scalar wider than 64 bits, by its bytes
            nb = (sc["width"] + 7) // 8
            L.append(f'  {{ const auto b = bytes_of<{sc["width"]}>({sc["name"]}, false, {nb}); '
                     f'm.set_bytes("{sc["name"]}", b.data(), {nb}); }}')
    L += ["  bool start = true;", "  for (;;) {"]
    for f in p["fifos"]:
        x, w, nb = f["fifo"], f["width"], (f["width"] + EOT + 7) // 8
        if f["kind"] == "istream":
            L += [f"    ap_uint<{w}> {x}_head = 0;",
                  f"    bool {x}_eot = false;",
                  f"    const bool {x}_have = {x}.try_eot({x}_eot);",
                  f"    if ({x}_have && !{x}_eot) {x}.try_peek({x}_head);",
                  f"    const auto {x}_b = bytes_of<{w}>({x}_head, {x}_have && {x}_eot, {nb});",
                  f'    m.set_bytes("{x}_s_dout", {x}_b.data(), {nb});',
                  f'    m.set_bytes("{x}_peek_dout", {x}_b.data(), {nb});',
                  f'    m.set("{x}_s_empty_n", {x}_have);',
                  f'    m.set("{x}_peek_empty_n", {x}_have);']
        else:
            L.append(f'    m.set("{x}_s_full_n", !{x}.full());')
    L += ['    m.set("ap_start", start);', "    m.eval();"]
    for f in p["fifos"]:
        x = f["fifo"]
        if f["kind"] == "istream":
            L.append(f'    const bool {x}_rd = m.get("{x}_s_read");')
        else:
            L += [f'    const bool {x}_wr = m.get("{x}_s_write");',
                  f'    const auto {x}_o = m.get_bytes("{x}_s_din");']
    L += ['    const bool ready = m.get("ap_ready"), done = m.get("ap_done");', "    m.step();"]
    for f in p["fifos"]:
        x = f["fifo"]
        if f["kind"] == "istream":
            L.append(f"    if ({x}_rd) {{ if ({x}_eot) {x}.open(); else {x}.read(); }}")
        else:
            L.append(f"    if ({x}_wr) {x}.write(word_of<{f['width']}>({x}_o));")
    if mode == "detached":
        L += ["    (void)ready;", "    (void)done;  // detached: TAPA holds ap_start and never "
              "waits for done"]
    else:
        L += ["    if (ready) start = false;", "    if (done) break;"]
    L += ["  }", "}", ""]
    return "\n".join(L)


def layout_header(p: dict[str, Any]) -> str:
    """``tapa_layout.h`` for the example harness (``tapa_example.cpp``): the FIFO names
    and word fields of an operator-slot unit."""
    f = {x["label"]: x for x in p["fifos"]}
    for need in ("in", "out", "req", "rsp"):
        if need not in f:
            raise ExportUsage(f"--wrap tapa --run-example: the unit has no {need} stream")

    def fld(label: str, name: str) -> dict[str, Any]:
        for x in f[label]["fields"]:
            if x["field"] == name:
                return x
        raise ExportUsage(f"--wrap tapa --run-example: stream {label} has no {name} field")

    rows = [f'constexpr const char* IN = "{f["in"]["fifo"]}";',
            f'constexpr const char* OUT = "{f["out"]["fifo"]}";',
            f'constexpr const char* REQ = "{f["req"]["fifo"]}";',
            f'constexpr const char* RSP = "{f["rsp"]["fifo"]}";',
            f"constexpr int BEAT_W = {fld('in', 'data')['width']};",
            f"constexpr int IN_LAST = {fld('in', 'last')['lo']};",
            f"constexpr int OUT_LAST = {fld('out', 'last')['lo']};",
            f"constexpr int IN_EOT = {f['in']['width']};  // TAPA's end-of-transfer bit",
            f"constexpr int OUT_EOT = {f['out']['width']};",
            f"constexpr int REQ_EOT = {f['req']['width']};",
            f"constexpr int REQ_ADDR_LO = {fld('req', 'addr')['lo']}, REQ_ADDR_W = "
            f"{fld('req', 'addr')['width']};",
            f"constexpr int REQ_BEATS_LO = {fld('req', 'beats')['lo']}, REQ_BEATS_W = "
            f"{fld('req', 'beats')['width']};",
            f"constexpr int REQ_TAG_LO = {fld('req', 'tag')['lo']}, REQ_TAG_W = "
            f"{fld('req', 'tag')['width']};",
            f"constexpr int REQ_EOC = {f['req']['eoc']};",
            f"constexpr int RSP_TAG_LO = {fld('rsp', 'tag')['lo']};",
            f"constexpr int RSP_LAST = {fld('rsp', 'last')['lo']};",
            f"constexpr int N_OPND = {p['n_opnd'] or 0};"]
    return ("// GENERATED by asp export cmodel --wrap tapa (agentsparse); never edit by hand.\n"
            "#pragma once\nnamespace asp_tapa {\n" + "\n".join(rows) +
            "\n}  // namespace asp_tapa\n")
