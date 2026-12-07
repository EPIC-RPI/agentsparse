"""The generated bench of ``asp harness stall``: a SystemVerilog top ``asp_stall_tb``
around the task and a C++ main that toggles its clock, compiled once by Verilator and run
per (stall rate, seed) with plusargs (``+thr`` the stall threshold out of 65536, ``+seed``,
``+watchdog``, ``+maxcyc``, ``+report``, ``+vcd``).

What the bench does, per cycle (every decision on the clock edge, from values sampled
before it):

- reset for ``RESET_CYCLES`` cycles, then ``ap_start`` held until ``ap_ready`` (one call;
  ``ap_continue`` held high under ``ap_ctrl_chain``);
- an input stream offers its next word after a gap drawn with the stall probability and
  holds it until the task takes it (a FIFO's ``empty_n`` and a ``TVALID`` never fall
  without a transfer); while no word is offered its data ports carry :func:`poison`, so a
  task that reads without looking at valid takes a word it can be caught with;
- an ``ap_fifo`` or TAPA output writes into a model of the FIFO it would write in a
  design (``OUT_FIFO_DEPTH`` words) whose reader takes a word each cycle except with the
  stall probability: ``full_n`` falls only after a write fills it and rises only when the
  reader takes a word, as a real FIFO's does. An AXI-Stream output's ``TREADY`` is drawn
  low with the stall probability each cycle (legal for AXI-Stream). Each word taken is
  compared with the expected one (first mismatch kept, extra words counted);
- the watchdog counts cycles without a handshake on any stream and without ``ap_done``;
  at ``watchdog`` while input remains, an output word or ``ap_done`` is owed, the run ends
  as a deadlock; ``maxcyc`` cycles after the start it ends as a timeout;
- once every output word arrived and ``ap_done`` came (``ap_ctrl_*``), it runs
  ``DRAIN_CYCLES`` more cycles to see extra words, then ends. Without block control
  nothing says the task is finished, so the run ends only after ``watchdog`` cycles
  without a handshake past the last expected word: an extra word that comes later than
  that is not seen (the report says so).

Stall counts per stream (``stall_cycles`` in the record): for an input, the gap cycles
the bench inserted before a word (a cycle in which it had a word and withheld it); for an
output, the cycles its ready (``full_n``, ``TREADY``) was low while a word was owed. Both
are 0 at stall 0.

Cycle numbers in the report are those of ``asp trace`` on the run's VCD: the clock period
in which the bench saw the handshake (cycle k begins at rising edge k, counted from 0).

At its end it writes the report lines report.py reads: the verdict, the cycles, one line
per stream and one per internal FIFO found (fifos.py) with its ``if_full_n``,
``if_empty_n`` and occupancy by hierarchical name.

Each stream draws from its own 32-bit xorshift, seeded from the run's seed and the
stream's index: a run is reproduced by its seed.
"""

from __future__ import annotations

from typing import Any

from .fifos import COUNT, EMPTY, FULL, Fifo

VERSION = 5
RESET_CYCLES = 10
DRAIN_CYCLES = 64
OUT_FIFO_DEPTH = 2  # the modelled FIFO behind an ap_fifo or TAPA output
GAP_CYCLES = 64  # between batches of a task without done (at most a quarter of the watchdog)
TB = "asp_stall_tb"
FIFO_DIALECTS = ("ap_fifo", "tapa")


def poison(width: int) -> int:
    """The word on an input's data ports while no word is offered: 0xdeadbeef repeated,
    cut to the width."""
    digits = (width + 3) // 4
    return int(("deadbeef" * (digits // 8 + 1))[:digits], 16) & ((1 << width) - 1)


def _vec(width: int) -> str:
    return f"[{width - 1}:0] " if width > 1 else ""


def _cat(ports: list[str]) -> str:
    return ports[0] if len(ports) == 1 else "{" + ", ".join(ports) + "}"


def generate(spec: dict[str, Any], widths: dict[str, int], counts: dict[str, int],
             files: dict[str, str], scalars: dict[str, int],
             fifos: list[Fifo], calls: int = 1,
             bounds: dict[str, list[int]] | None = None,
             gates: list[dict[str, Any]] | None = None,
             producers: list[dict[str, Any]] | None = None) -> str:
    """The bench's SystemVerilog. ``widths``: every top port's width; ``counts`` and
    ``files``: per stream name, its words and its normalised file; ``scalars``: per scalar
    port, its value. ``calls``: the files hold that many calls' words, one after another
    (``counts`` are the totals); the task is never reset between them. Under block control
    ``ap_start`` is raised again after each ``ap_done`` and every call's input is there
    from the start (a producer that runs ahead, as a FIFO allows); a detached task, or one
    without block control, gets each batch after the previous one was taken and
    ``GAP_CYCLES`` cycles with no input (2026-11-27: a call that reads past its own words,
    or stops short of them, shows only in the next call; TAPA's simulations reset per
    call). ``bounds``: per stream, the words through each call (cumulative, ``calls``
    entries); by default each call holds an equal share. ``gates``: ``{"in", "out", "k",
    "in_last", "out_last"}`` each: input ``in``'s frame n + k is offered only after output
    ``out``'s frame n was taken (frames end on bit ``*_last`` of the word, else every word
    is one), so a task that holds a word until the next input, or reads an answer before
    sending its request, stalls here as it would in a system (2026-11-28). ``producers``:
    ``{"members", "file", "total"}`` each: the input streams of ``members`` (indices) come
    from one producer that writes ``total`` words in the order of ``file`` (one member's
    position in ``members`` a line, hex), and offers its next word only after the last
    one was taken, whatever stream either is on; its stalls are drawn once for all of
    them (the first member's draws), as an upstream task's blocking writes would."""
    ctl = spec.get("control") or {"style": "none"}
    held = ctl.get("style") == "detached"  # TAPA's detached task: ap_start held, no done
    has_ctl = ctl.get("style") not in ("none", "detached")
    reset = spec.get("reset")
    L: list[str] = []
    a = L.append
    a(f"// Generated by asp harness stall (agentsparse/harness/stall/bench.py v{VERSION}); "
      "do not edit.")
    a(f"module {TB} (input logic clk);")
    a("  int unsigned asp_thr, asp_seed, asp_watchdog, asp_maxcyc;")
    a("  string asp_report, asp_vcd;")
    a("  initial begin")
    a('    if (!$value$plusargs("thr=%d", asp_thr)) asp_thr = 0;')
    a('    if (!$value$plusargs("seed=%d", asp_seed)) asp_seed = 1;')
    a('    if (!$value$plusargs("watchdog=%d", asp_watchdog)) asp_watchdog = 2000;')
    a('    if (!$value$plusargs("maxcyc=%d", asp_maxcyc)) asp_maxcyc = 1000000;')
    a('    if (!$value$plusargs("report=%s", asp_report)) asp_report = "stall_report.txt";')
    a('    if ($value$plusargs("vcd=%s", asp_vcd)) begin')
    a("      $dumpfile(asp_vcd);")
    a(f"      $dumpvars(0, {TB});")
    a("    end")
    a("  end")
    a("  function automatic logic [31:0] asp_xs(input logic [31:0] s);")
    a("    logic [31:0] x;")
    a("    x = s ^ (s << 13);")
    a("    x = x ^ (x >> 17);")
    a("    return x ^ (x << 5);")
    a("  endfunction")
    a("  function automatic logic [31:0] asp_mix(input logic [31:0] seed, input int k);")
    a("    logic [31:0] x;")
    a("    x = seed * 32'h9E3779B1 + (k + 1) * 32'h85EBCA6B;")
    a("    return x == 0 ? 32'h1 : x;")
    a("  endfunction")
    a("  function automatic logic asp_stall(input logic [31:0] r, input int unsigned thr);")
    a("    return {16'b0, r[31:16]} < thr;")
    a("  endfunction")
    # the cycle a value is sampled in: edge k samples k - 1, the period after edge k - 1,
    # which is asp trace's cycle number of that value (flow/trace.py)
    a("  int asp_cyc = -1;")
    a("  logic asp_rst = 1'b1;")
    a("  always @(posedge clk) begin")
    a("    asp_cyc <= asp_cyc + 1;")
    a(f"    asp_rst <= asp_cyc < {RESET_CYCLES - 1};")
    a("  end")
    a("")
    a("  // the task's ports")
    for name, w in widths.items():
        a(f"  logic {_vec(w)}{name};")
    a(f"  {spec['top']} dut (")
    a(",\n".join(f"    .{n}({n})" for n in widths))
    a("  );")
    a(f"  assign {spec['clock']} = clk;")
    if reset:
        a(f"  assign {reset['port']} = {'!' if reset.get('active_low') else ''}asp_rst;")
    for sc in spec.get("scalars", []):
        a(f"  assign {sc['port']} = {sc['width']}'d{scalars[sc['port']]};")
    for port, v in (spec.get("tie") or {}).items():
        a(f"  assign {port} = {widths[port]}'d{int(v)};")
    a("")
    a("  // control")
    a("  logic asp_start_q, asp_started, asp_done_seen;")
    a("  int asp_start_cyc = -1, asp_done_cyc = -1;")
    a(f"  int unsigned asp_ndone;  // calls done (of {calls})")
    for k, st in enumerate(spec["streams"]):  # the words through each call, per stream
        cnt = counts[st["name"]]
        bnd = (bounds or {}).get(st["name"]) or [cnt * (j + 1) // max(calls, 1)
                                                 for j in range(max(calls, 1))]
        a(f"  localparam int unsigned asp_bnd_{k} [0:{len(bnd)}] = "
          "'{" + ", ".join(str(x) for x in [0, *bnd]) + "};")
    a("  int unsigned asp_batch, asp_gap_n;  // input batches released; gap cycles so far")
    a("  int asp_cross = -1, asp_cross_s = -1, asp_cross_n = 0;  // first call that crossed")
    idx = {st["name"]: k for k, st in enumerate(spec["streams"])}
    gates = list(gates or [])
    framed: dict[int, int | None] = {}  # stream index -> its last bit (None: a word a frame)
    for g in gates:
        framed[idx[g["in"]]] = g.get("in_last")
        framed[idx[g["out"]]] = g.get("out_last")
    for k in sorted(framed):
        a(f"  int unsigned asp_fr_{k}; logic asp_frx_{k};  // frames taken, one ends now")
    for k in sorted({idx[g["in"]] for g in gates}):
        a(f"  logic asp_gate_{k};  // the next frame may be offered")
    producers = list(producers or [])
    turn: dict[int, int] = {}  # member stream index -> its producer's first member
    chan: dict[int, int] = {}  # member stream index -> its channel's depth (0: none)
    for p in producers:
        for k in p["members"]:
            turn[k] = min(p["members"])
            chan[k] = int(p.get("depth", 0))
            if chan[k]:
                a(f"  int unsigned asp_w_{k}; logic asp_put_{k}, asp_pstall_{k};  // words "
                  "the producer put in its channel; one now; it withheld one now")
            else:
                a(f"  logic asp_turn_{k};  // its producer's next word is on this stream")
    done_hs = "1'b0"
    if held:
        a(f"  assign {ctl['start']} = asp_started;  // from the first cycle after reset, held")
    if has_ctl:
        done_hs = f"({ctl['done']} && !asp_done_seen)"  # its first cycle only
        a(f"  assign {ctl['start']} = asp_start_q;")
        if ctl.get("continue"):
            a(f"  assign {ctl['continue']} = 1'b1;")
    a("  always @(posedge clk) begin")
    a("    if (asp_rst) begin")
    a("      asp_start_q <= 1'b0; asp_started <= 1'b0; asp_done_seen <= 1'b0;")
    a(f"      asp_ndone <= 0; asp_gap_n <= 0; asp_batch <= {calls if has_ctl else 1};")
    a("    end else begin")
    a("      if (!asp_started) begin")
    a("        asp_started <= 1'b1; asp_start_cyc <= asp_cyc;")
    a(f"        asp_start_q <= 1'b{int(has_ctl)};")
    a("      end")
    if has_ctl:  # each call: ap_start held until ap_ready (ap_done when there is none)
        rdy = ctl.get("ready") or ctl["done"]
        a(f"      else if (asp_start_q && {rdy}) asp_start_q <= 1'b0;")
        a(f"      if ({ctl['done']} && !asp_done_seen) begin")
        a("        asp_ndone <= asp_ndone + 1; asp_done_cyc <= asp_cyc;")
        if calls > 1:  # at its done a call has moved exactly its own words on every stream
            for k in range(len(spec["streams"])):
                a(f"        {'if' if k == 0 else 'else if'} (asp_cross < 0 && asp_n_{k} + "
                  f"(asp_hs_{k} ? 1 : 0) != asp_bnd_{k}[asp_ndone + 1]) begin")
                a(f"          asp_cross <= asp_ndone; asp_cross_s <= {k}; "
                  f"asp_cross_n <= asp_n_{k} + (asp_hs_{k} ? 1 : 0);")
                a("        end")
        a(f"        if (asp_ndone + 1 >= {calls}) asp_done_seen <= 1'b1;")
        a("        else asp_start_q <= 1'b1;  // the next call, no reset between")
        a("      end")
    a("    end")
    a("  end")
    hs_terms = [done_hs]
    for k, s in enumerate(spec["streams"]):
        n, w, cnt = s["name"], s["width"], counts[s["name"]]
        depth = max(cnt, 1)
        a("")
        a(f"  // stream {n} ({s['dir']}, {s['dialect']}, {w} bits, {cnt} words)")
        a(f"  logic [{w - 1}:0] asp_mem_{k} [0:{depth - 1}];")
        if cnt:
            a(f'  initial $readmemh("{files[n]}", asp_mem_{k});')
        a(f"  int unsigned asp_n_{k}; int asp_last_{k} = -1; logic [31:0] asp_rng_{k};")
        hs_terms.append(f"asp_hs_{k}")
        if s["dir"] == "in":
            a(f"  logic asp_v_{k}, asp_off_{k}; int unsigned asp_stalls_{k};")
            a(f"  wire asp_hs_{k} = asp_v_{k} && {s['ready']};")
            a(f"  wire asp_more_{k} = asp_n_{k} + (asp_hs_{k} ? 1 : 0) < "
              f"({calls} > 1 ? asp_bnd_{k}[asp_batch] : {cnt});")
            if turn.get(k, k) != k:  # one producer: its first stream's draws
                a(f"  wire asp_gap_{k} = asp_gap_{turn[k]};")
            else:
                a(f"  wire asp_gap_{k} = asp_stall(asp_rng_{k}, asp_thr);")
            a(f"  wire [{w - 1}:0] asp_word_{k} = asp_v_{k} ? asp_mem_{k}[asp_n_{k}] : "
              f"{w}'h{poison(w):x};")
            a(f"  assign {_cat(s['data'])} = asp_word_{k};")
            a(f"  assign {s['valid']} = asp_v_{k};")
            for port, how in (s.get("drive") or {}).items():
                src = {"data": f"asp_word_{k}", "valid": f"asp_v_{k}"}.get(
                    how, f"{widths[port]}'d{how}" if isinstance(how, int) else "'0")
                a(f"  assign {port} = {src};")
            a("  always @(posedge clk) begin")
            a("    if (asp_rst) begin")
            a(f"      asp_n_{k} <= 0; asp_v_{k} <= 1'b0; asp_off_{k} <= 1'b0; "
              f"asp_stalls_{k} <= 0;")
            a(f"      asp_rng_{k} <= asp_mix(asp_seed, {k});")
            a("    end else begin")
            a(f"      asp_rng_{k} <= asp_xs(asp_rng_{k});")
            a(f"      if (asp_hs_{k}) begin")
            a(f"        asp_n_{k} <= asp_n_{k} + 1; asp_last_{k} <= asp_cyc; "
              f"asp_off_{k} <= 1'b0;")
            a(f"      end else if (asp_v_{k}) asp_off_{k} <= 1'b1;")
            a(f"      if (!asp_v_{k} || asp_hs_{k}) begin  // offer the next word, or a gap")
            gate = f" && asp_gate_{k}" if any(idx[g["in"]] == k for g in gates) else ""
            if chan.get(k):  # a word whenever the producer's channel holds one
                a(f"        asp_v_{k} <= asp_w_{k} + (asp_put_{k} ? 1 : 0) > "
                  f"asp_n_{k} + (asp_hs_{k} ? 1 : 0){gate};")
            else:
                mine = f" && asp_turn_{k}" if k in turn else ""
                a(f"        asp_v_{k} <= asp_more_{k} && !asp_gap_{k}{mine}{gate};")
                a(f"        if (asp_more_{k}{mine} && asp_gap_{k}) "
                  f"asp_stalls_{k} <= asp_stalls_{k} + 1;")
            a("      end")
            if chan.get(k):
                a(f"      if (asp_pstall_{k}) asp_stalls_{k} <= asp_stalls_{k} + 1;")
            a("    end")
            a("  end")
        else:
            a(f"  logic asp_dv_{k}; int unsigned asp_stalls_{k};")
            if s["dialect"] in FIFO_DIALECTS:  # a FIFO's full_n: falls only after a write
                a(f"  int unsigned asp_occ_{k};")
                a(f"  wire asp_r_{k} = asp_occ_{k} < {OUT_FIFO_DEPTH};")
                a(f"  wire asp_pop_{k} = asp_occ_{k} != 0 && "
                  f"!asp_stall(asp_rng_{k}, asp_thr);")
            else:  # AXI-Stream: TREADY may fall and rise at any cycle
                a(f"  wire asp_r_{k} = !asp_stall(asp_rng_{k}, asp_thr);")
            a(f"  wire asp_hs_{k} = {s['valid']} && asp_r_{k};")
            a(f"  int unsigned asp_extra_{k}, asp_bad_n_{k}; int asp_bad_{k} = -1;")
            a(f"  logic [{w - 1}:0] asp_got_{k}, asp_want_{k};")
            a(f"  wire [{w - 1}:0] asp_word_{k} = {_cat(s['data'])};")
            a(f"  assign {s['ready']} = asp_r_{k};")
            for port, how in (s.get("drive") or {}).items():
                src = f"{widths[port]}'d{how}" if isinstance(how, int) else "'0"
                a(f"  assign {port} = {src};")
            a("  always @(posedge clk) begin")
            a("    if (asp_rst) begin")
            a(f"      asp_n_{k} <= 0; asp_dv_{k} <= 1'b0; "
              f"asp_extra_{k} <= 0; asp_bad_n_{k} <= 0; asp_stalls_{k} <= 0;")
            if s["dialect"] in FIFO_DIALECTS:
                a(f"      asp_occ_{k} <= 0;")
            a(f"      asp_rng_{k} <= asp_mix(asp_seed, {k});")
            a("    end else begin")
            a(f"      asp_rng_{k} <= asp_xs(asp_rng_{k});")
            if s["dialect"] in FIFO_DIALECTS:
                a(f"      asp_occ_{k} <= asp_occ_{k} + (asp_hs_{k} ? 1 : 0) - "
                  f"(asp_pop_{k} ? 1 : 0);")
            a(f"      if (!asp_r_{k} && asp_n_{k} < {cnt}) "
              f"asp_stalls_{k} <= asp_stalls_{k} + 1;")
            a(f"      if (asp_hs_{k}) begin")
            a(f"        asp_n_{k} <= asp_n_{k} + 1; asp_last_{k} <= asp_cyc; "
              f"asp_dv_{k} <= 1'b0;")
            a(f"        if (asp_n_{k} >= {cnt}) asp_extra_{k} <= asp_extra_{k} + 1;")
            a(f"        else if (asp_word_{k} != asp_mem_{k}[asp_n_{k}]) begin")
            a(f"          asp_bad_n_{k} <= asp_bad_n_{k} + 1;")
            a(f"          if (asp_bad_{k} < 0) begin")
            a(f"            asp_bad_{k} <= asp_n_{k}; asp_got_{k} <= asp_word_{k}; "
              f"asp_want_{k} <= asp_mem_{k}[asp_n_{k}];")
            a("          end")
            a("        end")
            a(f"      end else if ({s['valid']}) asp_dv_{k} <= 1'b1;")
            a("    end")
            a("  end")
    in_left = " || ".join(f"asp_n_{k} < {counts[s['name']]}"
                          for k, s in enumerate(spec["streams"]) if s["dir"] == "in") or "0"
    out_owed = " || ".join(f"asp_n_{k} < {counts[s['name']]}"
                           for k, s in enumerate(spec["streams"]) if s["dir"] == "out") or "0"
    bad = " || ".join(f"asp_bad_{k} >= 0 || asp_extra_{k} != 0"
                      for k, s in enumerate(spec["streams"]) if s["dir"] == "out") or "0"
    if calls > 1 and not has_ctl:  # the next batch after the last was taken and a gap
        ins = [k for k, s in enumerate(spec["streams"]) if s["dir"] == "in"]
        taken = " && ".join(f"asp_n_{k} >= asp_bnd_{k}[asp_batch]" for k in ins) or "1"
        a("")
        a("  // the next batch of input, after the last one was taken and a gap")
        a("  wire [31:0] asp_gap_len = asp_watchdog / 4 < "
          f"{GAP_CYCLES} ? asp_watchdog / 4 : {GAP_CYCLES};")
        a("  always @(posedge clk) begin")
        a(f"    if (!asp_rst && asp_batch < {calls} && {taken}) begin")
        a("      if (asp_gap_n >= asp_gap_len) begin")
        a("        asp_batch <= asp_batch + 1; asp_gap_n <= 0;")
        a("      end else asp_gap_n <= asp_gap_n + 1;")
        a("    end")
        a("  end")
    if gates:
        a("")
        a("  // gates: an input's next frame only after the output frame it waits for")
        for k, bit in sorted(framed.items()):
            word = f"asp_mem_{k}[asp_n_{k}]" if spec["streams"][k]["dir"] == "in" \
                else f"asp_word_{k}"
            a(f"  assign asp_frx_{k} = asp_hs_{k}"
              + (f" && {word}[{bit}];" if bit is not None else ";"))
            a("  always @(posedge clk) begin")
            a(f"    if (asp_rst) asp_fr_{k} <= 0;")
            a(f"    else if (asp_frx_{k}) asp_fr_{k} <= asp_fr_{k} + 1;")
            a("  end")
        for k in sorted({idx[g["in"]] for g in gates}):
            terms = [f"(asp_fr_{k} + (asp_frx_{k} ? 1 : 0) < asp_fr_{idx[g['out']]} + "
                     f"(asp_frx_{idx[g['out']]} ? 1 : 0) + {int(g['k'])})"
                     for g in gates if idx[g["in"]] == k]
            a(f"  assign asp_gate_{k} = {' && '.join(terms)};")
    for g, p in enumerate(producers):
        mem, total, depth = p["members"], int(p["total"]), int(p.get("depth", 0))
        if depth:
            _channel_producer(a, g, p, spec, counts, calls)
            continue
        a("")
        a(f"  // producer {g}: streams {', '.join(spec['streams'][k]['name'] for k in mem)} "
          "from one writer, in the order of its file; the next word after the last was taken")
        a(f"  logic [7:0] asp_pseq_{g} [0:{max(total, 1) - 1}];")
        if total:
            a(f'  initial $readmemh("{p["file"]}", asp_pseq_{g});')
        a(f"  int unsigned asp_pp_{g};  // its words taken")
        a(f"  wire asp_phs_{g} = {' || '.join(f'asp_hs_{k}' for k in mem)};")
        a(f"  wire [31:0] asp_pnx_{g} = asp_pp_{g} + (asp_phs_{g} ? 1 : 0);")
        a(f"  wire [7:0] asp_pwho_{g} = asp_pnx_{g} < {total} ? asp_pseq_{g}[asp_pnx_{g}] : "
          "8'hff;")
        a("  always @(posedge clk) begin")
        a(f"    if (asp_rst) asp_pp_{g} <= 0;")
        a(f"    else asp_pp_{g} <= asp_pnx_{g};")
        a("  end")
        for j, k in enumerate(mem):
            a(f"  assign asp_turn_{k} = asp_pwho_{g} == 8'd{j};")
    a("")
    a("  // watchdog, end of run, report")
    a(f"  wire asp_any_hs = {' || '.join(hs_terms)};")
    a(f"  wire asp_in_left = {in_left};")
    a(f"  wire asp_out_owed = {out_owed};")
    a(f"  wire asp_bad = {bad};")
    a("  wire asp_crossed = asp_cross >= 0;")
    a(f"  wire asp_complete = !asp_out_owed && {'asp_done_seen' if has_ctl else '1'};")
    a("  int unsigned asp_quiet, asp_drain;")
    a("  int asp_fd;")
    a("  task automatic asp_finish(input string verdict);")
    a("    asp_fd = $fopen(asp_report, \"w\");")
    a('    $fdisplay(asp_fd, "verdict %s", verdict);')
    a('    $fdisplay(asp_fd, "cycle %0d", asp_cyc);')
    a('    $fdisplay(asp_fd, "start %0d", asp_start_cyc);')
    a('    $fdisplay(asp_fd, "done %0d", asp_done_seen ? asp_done_cyc : -1);')
    a('    $fdisplay(asp_fd, "calls_done %0d", asp_ndone);')
    a('    $fdisplay(asp_fd, "crossed %0d %0d %0d", asp_cross, asp_cross_s, asp_cross_n);')
    for g in gates:
        ki, ko = idx[g["in"]], idx[g["out"]]
        a(f'    $fdisplay(asp_fd, "gate {g["in"]} {g["out"]} {int(g["k"])} %0d %0d %0d", '
          f"asp_fr_{ki}, asp_fr_{ko}, asp_gate_{ki});")
    for g, p in enumerate(producers):
        a(f'    $fdisplay(asp_fd, "producer {g} %0d {int(p["total"])} %0d", asp_pp_{g}, '
          f"asp_pwho_{g});")
        if p.get("depth"):
            for j, k in enumerate(p["members"]):
                a(f'    $fdisplay(asp_fd, "pchan {g} {j} %0d", asp_w_{k});')
    a('    $fdisplay(asp_fd, "quiet %0d", asp_quiet);')
    a('    $fdisplay(asp_fd, "thr %0d", asp_thr);')
    a('    $fdisplay(asp_fd, "seed %0d", asp_seed);')
    for k, s in enumerate(spec["streams"]):
        cnt = counts[s["name"]]
        if s["dir"] == "in":
            a(f'    $fdisplay(asp_fd, "in {s["name"]} %0d {cnt} %0d %0d %0d %0d", asp_n_{k}, '
              f"asp_last_{k}, asp_v_{k}, asp_off_{k}, asp_stalls_{k});")
        else:
            a(f'    $fdisplay(asp_fd, "out {s["name"]} %0d {cnt} %0d %0d %0d %0d %0d %0d '
              f'%h %h %0d", asp_n_{k}, asp_last_{k}, {s["valid"]}, asp_dv_{k}, asp_extra_{k}, '
              f"asp_bad_n_{k}, asp_bad_{k}, asp_got_{k}, asp_want_{k}, asp_stalls_{k});")
    for f in fifos:
        ref = f"dut.{f.path}"
        count = f"{ref}.{COUNT}" if f.has_count else "-1"
        a(f'    $fdisplay(asp_fd, "fifo {f.path} %0d %0d %0d", {ref}.{FULL}, {ref}.{EMPTY}, '
          f"{count});")
    a("    $fclose(asp_fd);")
    a("    $finish;")
    a("  endtask")
    a("  always @(posedge clk) begin")
    a("    if (asp_rst) begin")
    a("      asp_quiet <= 0; asp_drain <= 0;")
    a("    end else begin")
    a("      asp_quiet <= asp_any_hs ? 0 : asp_quiet + 1;")
    a("      if (asp_complete) begin")
    a("        asp_drain <= asp_drain + 1;")
    # with ap_done the task said it is finished; without, only quiet says so
    end = f"asp_drain >= {DRAIN_CYCLES}" if has_ctl else "asp_quiet >= asp_watchdog"
    a(f"        if ({end})")
    a('          asp_finish(asp_bad ? "mismatch" : asp_crossed ? "crossed" : asp_in_left ? '
      '"unconsumed" : "pass");')
    a("      end else if (asp_quiet >= asp_watchdog)")
    # quiet after ap_done with words still owed: the task ended short, not a hang
    quiet = ('"deadlock"' if not has_ctl else '(asp_done_seen ? "missing" : "deadlock")'
             if calls == 1 else '(asp_crossed ? "crossed" : asp_done_seen ? "missing" : '
             '"deadlock")')
    a(f"        asp_finish({quiet});")
    a("      else if (asp_started && asp_cyc - asp_start_cyc >= asp_maxcyc)")
    a('        asp_finish("timeout");')
    a("    end")
    a("  end")
    a("endmodule")
    return "\n".join(L) + "\n"


def _channel_producer(a: Any, g: int, p: dict[str, Any], spec: dict[str, Any],
                      counts: dict[str, int], calls: int) -> None:
    """Producer ``g`` writing into a channel of ``p["depth"]`` words per stream, as an
    upstream task's blocking writes into Vitis HLS FIFOs: its next word (the order file's)
    goes into its stream's channel when that has room, unless the producer's one stall
    draw (its first stream's) withholds it; the task reads each channel as a FIFO."""
    mem, total, depth = p["members"], int(p["total"]), int(p["depth"])
    lead = min(mem)
    a("")
    a(f"  // producer {g}: streams {', '.join(spec['streams'][k]['name'] for k in mem)} from "
      f"one writer, in the order of its file, into channels {depth} words deep")
    a(f"  logic [7:0] asp_pseq_{g} [0:{max(total, 1) - 1}];")
    if total:
        a(f'  initial $readmemh("{p["file"]}", asp_pseq_{g});')
    a(f"  int unsigned asp_pp_{g};  // its words put")
    a(f"  wire [7:0] asp_pwho_{g} = asp_pp_{g} < {total} ? asp_pseq_{g}[asp_pp_{g}] : 8'hff;")
    for j, k in enumerate(mem):
        cnt = counts[spec["streams"][k]["name"]]
        bound = f"asp_bnd_{k}[asp_batch]" if calls > 1 else str(cnt)
        a(f"  wire asp_can_{k} = asp_pwho_{g} == 8'd{j} && asp_w_{k} - asp_n_{k} < {depth} "
          f"&& asp_w_{k} < {bound};  // its turn, room, a word of a released call")
        a(f"  assign asp_put_{k} = asp_can_{k} && !asp_gap_{lead};")
        a(f"  assign asp_pstall_{k} = asp_can_{k} && asp_gap_{lead};")
    a("  always @(posedge clk) begin")
    a("    if (asp_rst) begin")
    a(f"      asp_pp_{g} <= 0;" + "".join(f" asp_w_{k} <= 0;" for k in mem))
    a("    end else begin")
    a(f"      if ({' || '.join(f'asp_put_{k}' for k in mem)}) asp_pp_{g} <= asp_pp_{g} + 1;")
    for k in mem:
        a(f"      if (asp_put_{k}) asp_w_{k} <= asp_w_{k} + 1;")
    a("    end")
    a("  end")


def main_cpp(trace: bool) -> str:
    """The C++ main: toggle ``clk`` until the bench calls ``$finish``."""
    return f"""// Generated by asp harness stall (agentsparse/harness/stall/bench.py); do not edit.
#include <memory>

#include "V{TB}.h"
#include "verilated.h"

int main(int argc, char** argv) {{
  const std::unique_ptr<VerilatedContext> ctx{{new VerilatedContext}};
  ctx->commandArgs(argc, argv);
  {"ctx->traceEverOn(true);" if trace else ""}
  const std::unique_ptr<V{TB}> top{{new V{TB}{{ctx.get()}}}};
  top->clk = 0;
  top->eval();
  while (!ctx->gotFinish()) {{
    ctx->timeInc(1);
    top->clk = 1;
    top->eval();
    ctx->timeInc(1);
    top->clk = 0;
    top->eval();
  }}
  top->final();
  return 0;
}}
"""
