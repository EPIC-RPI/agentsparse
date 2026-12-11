// Module:     spa_pfetch
// Function:   The back frame's fetch commands in the order of the golden trace after its
//             centroids: the sink page (once cent_wait is low: the frame's centroids are all
//             issued), per selected page its header, key planes 0 .. npk-1 and value planes
//             0 .. npv-1, the tail's raw pages, then an end segment (no fetch). Each
//             command carries its segment: kind, beats, planes, valid tokens.
// Golden:     model/op_spa.py::page_commands
// Latency:    1 cycle per command while taken; a page's commands wait for spa_rank's next
//             page
// Interfaces: ctrl [pulse]: start;
//             frame [static]: img_base, bases, n_tail, sink, levels;
//             gate [level]: cent_wait;
//             p [stream]: p_valid, p_ready, p_page, p_npk, p_npv, p_end;
//             cmd [stream]: cmd_valid, cmd_ready, cmd_kind, cmd_addr, cmd_beats, cmd_np,
//             cmd_ntok
// Parameters: D, T, ADDR_W, BEAT_BYTES
`include "mp_params.svh"
`include "params.svh"

module spa_pfetch #(
    parameter int unsigned D = `D,  // channels per head
    parameter int unsigned T = `T,  // tokens per page
    parameter int unsigned N_W = 16,  // bits of a descriptor count
    parameter int unsigned WORD_W = 32,  // bits of a descriptor base
    parameter int unsigned NP_W = 3,  // bits of a planes count
    parameter int unsigned N_BASES = 6,  // region bases of the descriptor
    parameter int unsigned LEN_W = N_W + 2,  // bits of a fetch's beats
    parameter int unsigned TV_W = $clog2(`T + 1)  // bits of a valid-token count
) (
    input logic                      clk,
    input logic                      rst_n,
    input logic                      start,
    input logic [    `MP_ADDR_W-1:0] img_base,
    input logic [N_BASES*WORD_W-1:0] bases,     // cent, hdr, key, val, sink, tail
    input logic [           N_W-1:0] n_tail,
    input logic                      sink,
    input logic                      levels,
    input logic                      cent_wait, // the frame's centroids are not all issued

    input  logic            p_valid,
    output logic            p_ready,
    input  logic [   N_W:0] p_page,
    input  logic [NP_W-1:0] p_npk,
    input  logic [NP_W-1:0] p_npv,
    input  logic            p_end,

    output logic                  cmd_valid,
    input  logic                  cmd_ready,
    output logic [           2:0] cmd_kind,
    output logic [`MP_ADDR_W-1:0] cmd_addr,
    output logic [     LEN_W-1:0] cmd_beats,
    output logic [      NP_W-1:0] cmd_np,
    output logic [      TV_W-1:0] cmd_ntok
);

  localparam int unsigned BB = `MP_BEAT_BYTES;  // bytes per beat
  localparam int unsigned HDR_STRIDE = ((2 * T + 2 * D + BB - 1) / BB) * BB;  // 288
  localparam int unsigned HDR_BEATS_LV = HDR_STRIDE / BB;  // header with levels (9)
  localparam int unsigned PLANE_BEATS = T * D / 4 / BB;  // one 2-bit plane (16)
  localparam int unsigned PAGE_PLANES = T * D;  // the four planes of a page (2048 B)
  localparam int unsigned RAW_BYTES = 2 * T + 2 * T * D;  // a raw page (4128 B)
  localparam int unsigned RAW_BEATS = RAW_BYTES / BB;  // 129
  localparam logic [2:0] K_RAW = 3'd1, K_HDR = 3'd2;  // segment kinds (spa_route)
  localparam logic [2:0] K_KEY = 3'(3), K_VAL = 3'(4), K_END = 3'(5);
  localparam int unsigned B_HDR = 1, B_KEY = 2, B_VAL = 3, B_SINK = 4, B_TAIL = 5;  // bases
  localparam logic [NP_W-1:0] NP_FULL = NP_W'(4);  // a raw page: all four planes

  typedef enum logic [2:0] {
    IDLE,
    SINK,
    PAGE,
    HDR,
    KEY,
    VAL,
    TAIL
  } state_e;

  state_e state_q, state_d;
  logic [N_W:0] page_q, page_d;
  logic [NP_W-1:0] npk_q, npk_d, npv_q, npv_d;
  // tail tokens issued, one bit wider than n_tail: the last page of n_tail = 65,535 tokens
  // takes it to 65,536 (16 bits would wrap to 0 and refetch the tail forever)
  logic [N_W:0] tok_q, tok_d;
  logic [`MP_ADDR_W-1:0] a_off, a_base;
  logic [N_W:0] left;  // tail tokens not yet issued
  logic take;

  // x times a constant by shifts and adds (the constants have one or two bits set; a DSP
  // product here was on the critical path)
  function automatic logic [`MP_ADDR_W-1:0] cmul(input logic [`MP_ADDR_W-1:0] x,
                                                 input int unsigned c);
    cmul = '0;
    for (int unsigned b = 0; b < WORD_W; b++) if (((c >> b) & 1) != 0) cmul = cmul + (x << b);
  endfunction

  assign left = (N_W + 1)'(n_tail) - tok_q;

  always_comb begin
    cmd_valid = 1'b1;
    a_base    = '0;
    a_off     = '0;
    cmd_kind  = K_END;
    cmd_beats = '0;
    cmd_np    = NP_FULL;
    cmd_ntok  = TV_W'(T);
    case (state_q)
      SINK: begin
        cmd_valid = !cent_wait;
        a_base    = `MP_ADDR_W'(bases[B_SINK*WORD_W+:WORD_W]);
        cmd_kind  = K_RAW;
        cmd_beats = LEN_W'(RAW_BEATS);
      end
      HDR: begin
        a_base    = `MP_ADDR_W'(bases[B_HDR*WORD_W+:WORD_W]);
        a_off     = cmul(`MP_ADDR_W'(page_q), HDR_STRIDE);
        cmd_kind  = K_HDR;
        cmd_beats = levels ? LEN_W'(HDR_BEATS_LV) : LEN_W'(1);
      end
      KEY, VAL: begin
        a_base = `MP_ADDR_W'((state_q == KEY) ? bases[B_KEY*WORD_W+:WORD_W] : bases[B_VAL*WORD_W+:WORD_W]);
        a_off = cmul(`MP_ADDR_W'(page_q), PAGE_PLANES);
        cmd_kind = (state_q == KEY) ? K_KEY : K_VAL;
        cmd_np = (state_q == KEY) ? npk_q : npv_q;
        cmd_beats = LEN_W'(cmd_np) * LEN_W'(PLANE_BEATS);
      end
      TAIL: begin
        a_base    = `MP_ADDR_W'(bases[B_TAIL*WORD_W+:WORD_W]);
        a_off     = cmul(`MP_ADDR_W'(tok_q >> $clog2(T)), RAW_BYTES);
        cmd_kind  = (tok_q < (N_W + 1)'(n_tail)) ? K_RAW : K_END;
        cmd_beats = (tok_q < (N_W + 1)'(n_tail)) ? LEN_W'(RAW_BEATS) : '0;
        cmd_ntok  = (left < (N_W + 1)'(T)) ? TV_W'(left) : TV_W'(T);
      end
      default: cmd_valid = 1'b0;
    endcase
  end

  // the end segment's address is 0 (no fetch)
  assign cmd_addr = (cmd_kind == K_END) ? '0 : img_base + a_base + a_off;
  assign take     = cmd_valid && cmd_ready;
  assign p_ready  = (state_q == PAGE);

  always_comb begin
    state_d = state_q;
    page_d  = page_q;
    npk_d   = npk_q;
    npv_d   = npv_q;
    tok_d   = tok_q;
    case (state_q)
      IDLE:
      if (start) begin
        tok_d   = '0;
        state_d = sink ? SINK : PAGE;
      end
      SINK: if (take) state_d = PAGE;
      PAGE:
      if (p_valid) begin
        page_d  = p_page;
        npk_d   = p_npk;
        npv_d   = p_npv;
        state_d = p_end ? TAIL : HDR;
      end
      HDR:  if (take) state_d = KEY;
      KEY:  if (take) state_d = VAL;
      VAL:  if (take) state_d = PAGE;
      default:
      if (take) begin
        tok_d = tok_q + (N_W + 1)'(T);
        if (cmd_kind == K_END) state_d = IDLE;
      end
    endcase
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      state_q <= IDLE;
      page_q  <= '0;
      npk_q   <= '0;
      npv_q   <= '0;
      tok_q   <= '0;
    end else begin
      state_q <= state_d;
      page_q  <= page_d;
      npk_q   <= npk_d;
      npv_q   <= npv_d;
      tok_q   <= tok_d;
    end
  end

  logic unused;
  assign unused = &{1'b0, bases[0+:WORD_W]};  // the centroid base: spa_cfetch's

endmodule : spa_pfetch
