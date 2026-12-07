// Properties: mp_rd_adapter (live assertions in the adapter's unit bench,
//             harness/memory_path/tb/mp_rd_adapter, and nowhere else: no kernel or engine
//             simulation binds this file; asp prove --harness operator mp_rd_adapter, two
//             points: the shipped header, and the narrow one named on the second line).
//             Kept with the operator shell's property files: the shell reads through this
//             adapter, and op_rd_probe's proof rests on a_rsp_for_request below.
//
// Two halves, proven at different header points:
//
// 1. AXI master and accounting (proven at the SHIPPED header, the proof named
//    "mp_rd_adapter [default]", with the part it compiled in its name, and again at the
//    narrow point). The AR channel keeps the valid/ready contract (ARVALID low after a
//    reset, held with its payload until ARREADY); each request taken becomes
//    exactly one burst, in order, and nothing else does (address, ARLEN = beats - 1, ARID
//    = tag, INCR, the beat size), inside one 4 KiB page; RREADY is the response FIFO's
//    room (a_rready_is_room compares with the adapter's own net push_ready, so it states
//    the rule in the RTL's terms); credits are requests taken minus bursts whose last beat
//    came back, never above MAX_OUTSTANDING, and a request is taken exactly when the AR
//    register is free and a credit is left (a_ready_exact: no fewer, no more); occupancy
//    is the bursts the memory took whose last beat has not come back. Nothing here needs
//    a fact about what the response FIFO holds.
//
// 2. Toward the unit (compiled in every simulation; in a proof only at a header no wider than the
//    narrow point: gen_rsp, under RSP_HALF below). A response beat only for a request taken and not
//    yet answered, of its tag (a_rsp_owed) and of any tag (a_rsp_for_request); read beats leave in
//    the order they came, none lost, duplicated or made up, tag and last unchanged and, in
//    simulation, the data too (u_order_chk; a proof compares the data's two end bits); a request
//    followed from its handshake (any one, chosen by the solver; in simulation a pseudo-random one)
//    is answered after the requests of its tag taken before it, by exactly its beats, rsp_last on
//    the final one and on no other (a_followed_beats); the invariants over the FIFO's contents that
//    make k-induction close. NOT proven at the shipped header: proven by k-induction at TAG_W=1,
//    MAX_OUTSTANDING=4, RSP_FIFO_DEPTH=4 only, the proof named "mp_rd_adapter
//    [TAG_W=1,MAX_OUTSTANDING=4,RSP_FIFO_DEPTH=4]" (asp prove renders the harness header at that
//    point). At the shipped header (2, 32, 16) there is no proof of
//    this half: no verdict in 1500 s, and the bounded check beside it covered 2 cycles. That the
//    narrow instance stands for the shipped one is an argument, not a proof: the adapter's RTL
//    never compares or indexes by a tag (it is payload in the AR register and the FIFO word), uses
//    MAX_OUTSTANDING once, as the constant a counter is compared with, and RSP_FIFO_DEPTH only as
//    the library FIFO's depth, and its credit counter and the FIFO meet in one net (m_rready =
//    push_ready); the properties are the same text at both points. Behaviours only the shipped
//    point has (more than two tags in the FIFO at once, more bursts open than FIFO slots, a whole
//    16-beat burst inside the FIFO, wider counters) are ones the RTL treats no differently.
//
// Assumed of the unit (its contract, README): a request holds still until taken, has
// 1..MAX_BURST beats, a beat-aligned address and stays inside a page. Assumed of the
// memory (the AXI slave's rules): R holds still until taken; a read beat only for an ID
// with a burst taken (from the cycle after its AR handshake) and not finished, which
// also means the adapter is never reset with a burst in flight (in the kernel it sits on
// the kernel reset, not the soft reset); the followed burst comes back as ARLEN + 1 beats
// with RLAST on the last (all the assertion about that burst rests on). The adapter has
// no RRESP port: a read error is invisible to the unit and to every property here.
// Budget: k-induction at depth 4 at the shipped header (half 1: about 50 s; depth 6 proves
// the same in about 620 s, its bounded check is the slow part), cover depth 40 (the credit
// limit at 32 outstanding needs more than 32 steps); depth 6 at the narrow point (both
// halves, about 70 s). For the clean adapter a closed k-induction is a proof at any depth;
// the depth only bounds how far a faulty adapter is searched for a trace. The weaker claim
// that follows: at these depths a credit, limit or RREADY fault reads "unknown", not a
// counterexample (no trace for A3 or A7 even at depth 8 in 900 s), and is caught by the
// adapter's unit bench with this file bound. An "unknown" on a changed adapter means "look",
// not "slow". Planted faults:
//   fault                                      shipped, depth 4  narrow, depth 6   bench
//   A3 credit back while the last beat stalls  unknown           unknown (155 s)   a_credits
//   A5 limit + 1                               unknown           unknown (288 s)   a_limit
//   A7 RREADY always high                      unknown           unknown (330 s)   a_rready_is_room
//   A9 limit - 1                               unknown           a_ready_exact     a_ready_exact
//   A1 ARLEN one beat long                     a_ar_is_request   a_ar_is_request   a_ar_is_request
//   clean                                      proven            proven            passes
// prove: engine=smtbmc depth=4 cover_depth=40
// prove:
// prove: TAG_W=1 MAX_OUTSTANDING=4 RSP_FIFO_DEPTH=4 depth=6

`include "mp_params.svh"

/* verilator lint_off PROCASSINIT */  // checker state starts from declared values
module mp_rd_adapter_props (
    input logic clk,
    input logic rst_n,
    input logic req_valid,
    input logic req_ready,
    input logic [`MP_ADDR_W-1:0] req_addr,
    input logic [`MP_BEATS_W-1:0] req_beats,
    input logic [`MP_TAG_W-1:0] req_tag,
    input logic rsp_valid,
    input logic rsp_ready,
    input logic [`MP_BEAT_W-1:0] rsp_data,
    input logic [`MP_TAG_W-1:0] rsp_tag,
    input logic rsp_last,
    input logic m_arvalid,
    input logic m_arready,
    input logic [`MP_ADDR_W-1:0] m_araddr,
    input logic [`MP_AXI_LEN_W-1:0] m_arlen,
    input logic [`MP_TAG_W-1:0] m_arid,
    input logic [`MP_AXI_SIZE_W-1:0] m_arsize,
    input logic [`MP_AXI_BURST_W-1:0] m_arburst,
    input logic m_rvalid,
    input logic m_rready,
    input logic [`MP_BEAT_W-1:0] m_rdata,
    input logic [`MP_TAG_W-1:0] m_rid,
    input logic m_rlast,
    input logic [`MP_OCC_W-1:0] occupancy,
    // the adapter's own state (bound by name): the invariants that make the proof inductive
    input logic [`MP_OCC_W-1:0] credits_q,
    input logic push_ready,
    input logic [$clog2(`MP_RSP_FIFO_DEPTH+1)-1:0] rsp_count,
    // the response FIFO's words and pointers (bound by hierarchical name; half 2)
    input logic [`MP_BEAT_W+`MP_TAG_W:0] f_mem[`MP_RSP_FIFO_DEPTH],
    input logic [$clog2(`MP_RSP_FIFO_DEPTH)-1:0] f_rd,
    input logic [$clog2(`MP_RSP_FIFO_DEPTH)-1:0] f_wr
);

  localparam int unsigned NT = 1 << `MP_TAG_W;  // tags
  localparam int unsigned CW = `MP_OCC_W + 2;  // shadow counts: room for credits + FIFO
  localparam int unsigned PG = $clog2(`MP_PAGE_BYTES);  // byte-in-page address bits
  localparam int unsigned BB = $clog2(`MP_BEAT_BYTES);  // byte-in-beat address bits
  localparam int unsigned MAXO = `MP_MAX_OUTSTANDING;
  // half 2 in a proof: only at a header no wider than the narrow point (where k-induction
  // closes); in simulation always
`ifdef FORMAL
  localparam bit RSP_HALF = `MP_TAG_W == 1 && MAXO <= 4 && `MP_RSP_FIFO_DEPTH <= 4;
`else
  localparam bit RSP_HALF = 1'b1;
`endif

  // ════ 1. AXI master and accounting ═══════════════════════════════════════════════════
  logic seen_q = 1'b0;  // a reset has passed
  logic live, req_fire, ar_fire, r_fire, r_end, rsp_fire, rsp_end;
  logic [`MP_ADDR_W-1:0] addr_q;  // the last request taken, as its burst must show it
  logic [`MP_AXI_LEN_W-1:0] len_q;
  logic [`MP_TAG_W-1:0] tag_q;
  logic held_q;  // a request taken whose burst the memory has not taken
  logic [CW-1:0] cred_q;  // requests taken - bursts whose last beat came back
  logic [CW-1:0] open_q[NT];  // per ID: bursts the memory took - bursts finished on R
  logic [CW-1:0] open_all;
  logic open_bounded;  // every ID's open count within the limit

  assign live     = rst_n && seen_q;
  assign req_fire = req_valid && req_ready;
  assign ar_fire  = m_arvalid && m_arready;
  assign r_fire   = m_rvalid && m_rready;
  assign r_end    = r_fire && m_rlast;
  assign rsp_fire = rsp_valid && rsp_ready;
  assign rsp_end  = rsp_fire && rsp_last;

  always_comb begin
    open_all     = '0;
    open_bounded = 1'b1;
    for (int t = 0; t < NT; t++) begin
      open_all = open_all + open_q[t];
      if (open_q[t] > CW'(MAXO)) open_bounded = 1'b0;
    end
  end

  always_ff @(posedge clk) begin
    seen_q <= seen_q || !rst_n;
    if (!rst_n) begin
      addr_q <= '0;
      len_q  <= '0;
      tag_q  <= '0;
      held_q <= 1'b0;
      cred_q <= '0;
      for (int t = 0; t < NT; t++) open_q[t] <= '0;
    end else begin
      if (req_fire) begin
        addr_q <= req_addr;
        len_q  <= `MP_AXI_LEN_W'(req_beats) - `MP_AXI_LEN_W'(1);
        tag_q  <= req_tag;
      end
      held_q <= req_fire || (held_q && !ar_fire);
      cred_q <= cred_q + CW'(req_fire) - CW'(r_end);
      for (int t = 0; t < NT; t++) begin
        open_q[t] <= open_q[t] + CW'(ar_fire && m_arid == `MP_TAG_W'(t))
                     - CW'(r_end && m_rid == `MP_TAG_W'(t));
      end
    end
  end

  always @(posedge clk) begin
    if (live) begin
      // the unit (README: 1..MAX_BURST beats, beat-aligned, never across a 4 KiB page)
      m_req_shape : assume (!req_valid || (req_beats != '0
                            && req_beats <= `MP_BEATS_W'(`MP_MAX_BURST)
                            && req_addr[BB-1:0] == '0
                            && int'(req_addr[PG-1:0]) + int'(req_beats) * `MP_BEAT_BYTES
                               <= `MP_PAGE_BYTES));
      // the memory (AXI): a read beat only for an ID with a burst taken and not finished
      m_r_open : assume (!m_rvalid || open_q[m_rid] != '0);

      // AXI master: the burst is the request taken, one per request, inside a page
      a_ar_is_request : assert (!m_arvalid || (m_araddr == addr_q && m_arlen == len_q
                                && m_arid == tag_q && m_arburst == `MP_AXI_BURST_W'(1)
                                && m_arsize == `MP_AXI_SIZE_W'(BB)));
      a_ar_one_per_request : assert (m_arvalid == held_q);
      a_ar_in_page : assert (!m_arvalid || (int'(m_arlen) < `MP_MAX_BURST
                             && int'(m_araddr[PG-1:0]) + (int'(m_arlen) + 1) * `MP_BEAT_BYTES
                                <= `MP_PAGE_BYTES));
      a_rready_is_room : assert (m_rready == push_ready);
      // accounting: credits, the limit (exactly), occupancy
      a_credits : assert (CW'(credits_q) == cred_q && cred_q <= CW'(MAXO));
      a_limit : assert (!req_ready || cred_q < CW'(MAXO));
      a_ready_exact : assert (req_ready == ((!m_arvalid || m_arready) && cred_q < CW'(MAXO)));
      a_occupancy : assert (CW'(occupancy) == open_all);
      // the counts agree (they make the proof inductive)
      a_open_counts : assert (cred_q == CW'(held_q) + open_all && open_bounded);
      c_limit : cover (req_valid && !req_ready && cred_q == CW'(MAXO));
      c_back_to_back : cover (ar_fire && req_fire);
      c_rsp_stalled : cover (rsp_valid && !rsp_ready);
      c_fifo_full : cover (m_rvalid && !m_rready);
      c_two_in_flight : cover (open_all == CW'(2) && r_fire);
    end
  end

  asp_stream_in_chk #(.W($bits({req_addr, req_beats, req_tag}))) u_req_chk (
      .clk, .rst_n, .valid(req_valid), .ready(req_ready), .data({req_addr, req_beats, req_tag})
  );
  asp_stream_in_chk #(.W($bits({m_rdata, m_rid, m_rlast}))) u_r_chk (
      .clk, .rst_n, .valid(m_rvalid), .ready(m_rready), .data({m_rdata, m_rid, m_rlast})
  );
  asp_stream_out_chk #(.W($bits({m_araddr, m_arlen, m_arid, m_arsize, m_arburst}))) u_ar_chk (
      .clk, .rst_n, .valid(m_arvalid), .ready(m_arready),
      .data({m_araddr, m_arlen, m_arid, m_arsize, m_arburst})
  );

  if (RSP_HALF) begin : gen_rsp
  // ════ 2. Toward the unit ═══════════════════════════════════════════════════════════════
  logic [CW-1:0] owed_q[NT];  // per tag: requests taken - last beats delivered
  logic [CW-1:0] fin_q[NT];  // per tag: last beats taken on R - last beats delivered
  logic [CW-1:0] owed_all, fin_all;
  logic tags_agree;  // per tag: owed = the request in the AR register + open + finished,
                     // finished within the FIFO's depth

  always_comb begin
    owed_all   = '0;
    fin_all    = '0;
    tags_agree = 1'b1;
    for (int t = 0; t < NT; t++) begin
      owed_all = owed_all + owed_q[t];
      fin_all  = fin_all + fin_q[t];
      if (owed_q[t] != CW'(held_q && tag_q == `MP_TAG_W'(t)) + open_q[t] + fin_q[t]
          || fin_q[t] > CW'(`MP_RSP_FIFO_DEPTH))
        tags_agree = 1'b0;
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      for (int t = 0; t < NT; t++) begin
        owed_q[t] <= '0;
        fin_q[t]  <= '0;
      end
    end else begin
      for (int t = 0; t < NT; t++) begin
        owed_q[t] <= owed_q[t] + CW'(req_fire && req_tag == `MP_TAG_W'(t))
                     - CW'(rsp_end && rsp_tag == `MP_TAG_W'(t));
        fin_q[t] <= fin_q[t] + CW'(r_end && m_rid == `MP_TAG_W'(t))
                    - CW'(rsp_end && rsp_tag == `MP_TAG_W'(t));
      end
    end
  end

  // ── one request followed from its handshake to its last response beat ──────────────
  logic pick;  // follow the request taken in this cycle
  logic take;
  logic armed_q;  // a request is followed
  logic [`MP_TAG_W-1:0] f_tag_q;
  logic [`MP_BEATS_W-1:0] f_beats_q;
  logic f_ar_q;  // its burst is in the AR register or still to come
  logic [`MP_AXI_LEN_W-1:0] f_len_q;  // the ARLEN the memory took for it
  logic [CW-1:0] r_ahead_q;  // bursts of its tag still to finish on R before it
  logic [CW-1:0] u_ahead_q;  // requests of its tag still to finish on rsp before it
  logic [`MP_AXI_LEN_W:0] r_k_q;  // its beats taken on R
  logic [`MP_BEATS_W:0] u_k_q;  // its beats delivered
  logic r_done_q;  // its last beat was taken on R
  logic r_ours, u_ours;
  logic [`MP_AXI_LEN_W:0] u_k_l;  // u_k_q at r_k_q's width

  assign u_k_l = ($bits(u_k_l))'(u_k_q);

`ifdef FORMAL
  (* anyseq *) logic choice;  // a free input of the proof
  assign pick = choice;
`else
  logic [15:0] lfsr_q;
  always_ff @(posedge clk) begin
    if (!rst_n) lfsr_q <= 16'hb5e3;
    else lfsr_q <= {lfsr_q[14:0], lfsr_q[15] ^ lfsr_q[13] ^ lfsr_q[12] ^ lfsr_q[10]};
  end
  assign pick = lfsr_q[1] && lfsr_q[4];
`endif

  assign take   = !armed_q && req_fire && pick;
  // a beat of the followed burst: its tag, the bursts ahead of it finished
  assign r_ours = armed_q && r_fire && m_rid == f_tag_q && r_ahead_q == '0 && !r_done_q;
  assign u_ours = armed_q && rsp_fire && rsp_tag == f_tag_q && u_ahead_q == '0;

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      armed_q     <= 1'b0;
      f_tag_q     <= '0;
      f_beats_q   <= '0;
      f_ar_q      <= 1'b0;
      f_len_q     <= '0;
      r_ahead_q   <= '0;
      u_ahead_q   <= '0;
      r_k_q       <= '0;
      u_k_q       <= '0;
      r_done_q    <= 1'b0;
    end else if (take) begin
      armed_q     <= 1'b1;
      f_tag_q     <= req_tag;
      f_beats_q   <= req_beats;
      f_ar_q      <= 1'b1;
      // the requests of its tag taken before it and not finished, after this cycle's ends
      r_ahead_q   <= open_q[req_tag] + CW'(held_q && tag_q == req_tag)
                     - CW'(r_end && m_rid == req_tag);
      u_ahead_q   <= owed_q[req_tag] - CW'(rsp_end && rsp_tag == req_tag);
      r_k_q       <= '0;
      u_k_q       <= '0;
      r_done_q    <= 1'b0;
    end else if (armed_q) begin
      // its burst: the next AR taken (a request is taken only while the AR register is
      // empty or being taken, so from the next cycle the register holds the followed one)
      if (f_ar_q && ar_fire) begin
        f_ar_q      <= 1'b0;
        f_len_q     <= m_arlen;
      end
      if (r_fire && m_rid == f_tag_q && r_ahead_q != '0 && m_rlast) r_ahead_q <= r_ahead_q - 1'b1;
      if (r_ours) begin
        r_k_q <= r_k_q + 1'b1;
        if (m_rlast) r_done_q <= 1'b1;
      end
      if (rsp_fire && rsp_tag == f_tag_q && u_ahead_q != '0 && rsp_last)
        u_ahead_q <= u_ahead_q - 1'b1;
      if (u_ours) begin
        u_k_q <= u_k_q + 1'b1;
        if (rsp_last) armed_q <= 1'b0;  // answered: another request may be followed
      end
    end
  end

  // ── what the response FIFO holds (invariants that make the proof inductive) ─────────
  // Read oldest first: per tag, the last beats it holds are fin_q, and a beat with no
  // last of its tag behind it belongs to a burst still open; for the followed request,
  // the beats of its tag are those of the bursts ahead of it (u_ahead - r_ahead of them
  // end in the FIFO), then, once every burst ahead ended on R, its own r_k - u_k beats,
  // RLAST only on beat ARLEN, then only beats of later bursts, once its own ended on R.
  localparam int unsigned D = `MP_RSP_FIFO_DEPTH;
  localparam int unsigned FW = `MP_BEAT_W + `MP_TAG_W + 1;  // a FIFO word {data, tag, last}
  // what of a FIFO word the order checker compares (the r_word below), {.., tag, last}
`ifdef FORMAL
  localparam int unsigned SW = `MP_TAG_W + 3;
  function automatic logic [SW-1:0] slice(input logic [FW-1:0] w);
    return {w[FW-1], w[`MP_TAG_W+1], w[`MP_TAG_W:0]};
  endfunction
`else
  localparam int unsigned SW = FW;
  function automatic logic [SW-1:0] slice(input logic [FW-1:0] w);
    return w;
  endfunction
`endif
  // each slot read at a fixed index, then by age (a proof reads the FIFO's memory at
  // constants only; a symbolic index into it makes the solver slow)
  logic [D-1:0][SW-1:0] slot_s;
  always_comb for (int j = 0; j < D; j++) slot_s[j] = slice(f_mem[j]);

  logic fifo_agrees, followed_agrees;
  logic [CW-1:0] f_fin[NT];
  logic f_trail[NT];
  logic [CW-1:0] f_seen, f_aheadn;
  logic [`MP_AXI_LEN_W:0] f_ours;
  logic [SW-1:0] f_w;
  logic [`MP_TAG_W-1:0] f_t;
  logic [$clog2(D)-1:0] f_i;

  always_comb begin
    fifo_agrees = 1'b1;
    followed_agrees = 1'b1;
    f_seen = '0;
    f_ours = '0;
    f_aheadn = u_ahead_q - r_ahead_q;
    f_w = '0;
    f_t = '0;
    f_i = '0;
    for (int t = 0; t < NT; t++) begin
      f_fin[t]   = '0;
      f_trail[t] = 1'b0;
    end
    for (int i = 0; i < D; i++) begin
      f_i = f_rd + $clog2(D)'(i);
      f_w = slot_s[f_i];
      f_t = f_w[`MP_TAG_W:1];
      if (i < int'(rsp_count)) begin
        for (int t = 0; t < NT; t++) begin
          if (f_t == `MP_TAG_W'(t)) begin
            f_fin[t]   = f_fin[t] + CW'(f_w[0]);
            f_trail[t] = !f_w[0];
          end
        end
        if (armed_q && f_t == f_tag_q) begin
          if (f_seen < f_aheadn) begin
            if (f_w[0]) f_seen = f_seen + 1'b1;
          end else if (r_ahead_q != '0) begin
            if (f_w[0]) followed_agrees = 1'b0;  // the oldest open burst ahead: no last
          end else if (f_ours < r_k_q - u_k_l) begin
            if (f_w[0] != (u_k_l + f_ours == {1'b0, f_len_q}))
              followed_agrees = 1'b0;
            f_ours = f_ours + 1'b1;
          end else if (!r_done_q) begin
            followed_agrees = 1'b0;  // a later burst's beat before its own ended on R
          end
        end
      end
    end
    for (int t = 0; t < NT; t++) begin
      if (f_fin[t] != fin_q[t] || (f_trail[t] && open_q[t] == '0)) fifo_agrees = 1'b0;
    end
    if (armed_q && (f_seen != f_aheadn
                    || f_ours != (r_ahead_q == '0 ? r_k_q - u_k_l
                                                  : '0)))
      followed_agrees = 1'b0;
  end

  always @(posedge clk) begin
    if (live) begin
      // the memory (AXI): the followed burst is ARLEN + 1 beats, RLAST on the last
      m_r_followed : assume (!r_ours || m_rlast == (r_k_q == {1'b0, f_len_q}));

      // toward the unit: a response beat only for a request taken and not answered
      a_rsp_owed : assert (!rsp_valid || owed_q[rsp_tag] != '0);
      a_rsp_for_request : assert (!rsp_valid || owed_all != '0);
      // the followed request: exactly its beats, rsp_last on the final one only
      if (u_ours) a_followed_beats : assert (rsp_last == (u_k_q == {1'b0, f_beats_q}
                                                          - 1'b1));
      // the counts agree (they make the proof inductive)
      a_counts : assert (owed_all == cred_q + fin_all && fin_all <= CW'(rsp_count));
      a_counts_tag : assert (tags_agree);
      // the followed request's counts (they make the proof inductive)
      if (armed_q) begin
        a_followed_request : assert (f_beats_q != '0
                                     && f_beats_q <= `MP_BEATS_W'(`MP_MAX_BURST)
                                     && u_k_q <= {1'b0, f_beats_q}
                                     && (f_ar_q || f_len_q == `MP_AXI_LEN_W'(f_beats_q - 1'b1)));
        a_followed_ahead : assert (u_ahead_q >= r_ahead_q && u_ahead_q < owed_q[f_tag_q]
                                   && (r_ahead_q == '0 || r_k_q == '0) && u_k_l <= r_k_q);
        if (f_ar_q)  // its burst in the AR register: the last request taken
          a_followed_in_ar : assert (r_k_q == '0 && !r_done_q && held_q && tag_q == f_tag_q
                                     && len_q == `MP_AXI_LEN_W'(f_beats_q - 1'b1)
                                     && r_ahead_q == open_q[f_tag_q]);
        else  // the memory took it: its beats on R
          a_followed_on_r : assert (r_k_q <= {1'b0, f_len_q} + 1'b1
                                    && r_done_q == (r_k_q == {1'b0, f_len_q} + 1'b1)
                                    && u_k_l <= {1'b0, f_len_q}
                                    && r_ahead_q + CW'(!r_done_q) <= open_q[f_tag_q]);
      end
      a_fifo_holds : assert (fifo_agrees && followed_agrees
                             && f_wr == f_rd + $clog2(D)'(rsp_count));
      a_order_word : assert (int'(u_order_chk.held_q) == int'(rsp_count)
                             && (!u_order_chk.armed_q
                                 || (int'(u_order_chk.ahead_q) < int'(rsp_count)
                                     && u_order_chk.tok_q
                                        == slot_s[f_rd + $clog2(D)'(u_order_chk.ahead_q)])));
      c_answered : cover (rsp_end);
      c_followed_answered : cover (u_ours && rsp_last && f_beats_q > `MP_BEATS_W'(1));
      c_tags_interleave : cover (rsp_fire && owed_q[rsp_tag] != '0 && owed_all > owed_q[rsp_tag]
                                 && !rsp_last);
    end
  end

  // R -> rsp: the whole word in simulation; in a proof the tag, the last flag and the two
  // end bits of the data (the full beat, 16 x 259 bits of FIFO, makes pdr time out; the
  // data bits travel in the same FIFO word as these, and asp_fifo's own proof, in the
  // library suite, follows a word of any payload through it)
`ifdef FORMAL
  logic [`MP_TAG_W+2:0] r_word, rsp_word;
  assign r_word   = {m_rdata[`MP_BEAT_W-1], m_rdata[0], m_rid, m_rlast};
  assign rsp_word = {rsp_data[`MP_BEAT_W-1], rsp_data[0], rsp_tag, rsp_last};
`else
  logic [`MP_BEAT_W+`MP_TAG_W:0] r_word, rsp_word;
  assign r_word   = {m_rdata, m_rid, m_rlast};
  assign rsp_word = {rsp_data, rsp_tag, rsp_last};
`endif
  asp_stream_order_chk #(.W($bits(r_word)), .HOLD(`MP_RSP_FIFO_DEPTH)) u_order_chk (
      .clk, .rst_n, .in_valid(m_rvalid), .in_ready(m_rready), .in_data(r_word),
      .out_valid(rsp_valid), .out_ready(rsp_ready), .out_data(rsp_word)
  );
`ifdef FORMAL
  always_comb a_seen_order : assert (u_order_chk.seen_q == seen_q);  // as a_seen_same
`endif
  end : gen_rsp

`ifdef FORMAL
  // the checkers' own "a reset has passed" is this one (a lemma for k-induction, which
  // starts from any state; in simulation the flags may sample the first reset write on
  // either side of a clock edge at time 0, so it would fire before reset is released)
  always_comb a_seen_same : assert (u_req_chk.seen_q == seen_q && u_r_chk.seen_q == seen_q
                                    && u_ar_chk.seen_q == seen_q);
`endif

endmodule

bind mp_rd_adapter mp_rd_adapter_props u_props (.*, .f_mem(u_rsp_fifo.mem_q),
    .f_rd(u_rsp_fifo.rd_ptr_q), .f_wr(u_rsp_fifo.wr_ptr_q));
/* verilator lint_on PROCASSINIT */
