// Module:     op_cfg_hash
// Function:   Hashes the shell's call configuration at every unit start: the words are
//             captured on the start pulse and folded into a CRC-32 one word per cycle;
//             the last hash, a CRC chained over every hash since reset and their count
//             are kept, so a host-driven and a sequencer-driven run can be compared.
// Golden:     model/seq.py::cfg_hash
// Latency:    N_WORDS + 2 cycles from the start pulse to the new hash, acc and count
// Interfaces: start [pulse]: start;
//             configuration [level]: cfg (word k at bits 32k, model/seq.py::cfg_words);
//             hashes [level]: hash, acc, count, busy, overrun (sticky: a start came
//               while the previous configuration was still being hashed)
// Parameters: none (module parameters N_WORDS, the configuration's 32-bit words, and WORD)

module op_cfg_hash #(
    parameter int unsigned N_WORDS = 19,  // model/seq.py::n_cfg_words
    parameter int unsigned WORD    = 32   // CRC-32 over 32-bit words (fixed)
) (
    input logic clk,
    input logic rst_n,

    input logic                    start,
    input logic [N_WORDS*WORD-1:0] cfg,

    output logic [WORD-1:0] hash,
    output logic [WORD-1:0] acc,
    output logic [WORD-1:0] count,
    output logic            busy,
    output logic            overrun
);

  localparam logic [WORD-1:0] POLY = 'hEDB88320;  // reflected IEEE 802.3, as zlib.crc32
  localparam int unsigned IDX_W = $clog2(N_WORDS + 1);  // word index bits

  logic [N_WORDS*WORD-1:0] snap_q, snap_d;
  logic [IDX_W-1:0] idx_q, idx_d;
  logic [WORD-1:0] crc_q, crc_d, hash_q, hash_d, acc_q, acc_d, count_q, count_d, word;
  logic [WORD-1:0] crc_next, acc_next;
  logic busy_q, busy_d, overrun_q, overrun_d, fold_q, fold_d, last;

  assign word = snap_q[WORD*int'(idx_q)+:WORD];
  assign last = idx_q == IDX_W'(N_WORDS - 1);

  // one word into each CRC register, bit 0 first (model/seq.py::crc32_word)
  always_comb begin
    crc_next = crc_q;
    acc_next = acc_q;
    for (int unsigned i = 0; i < WORD; i++)
    crc_next = (crc_next >> 1) ^ ((crc_next[0] ^ word[i]) ? POLY : '0);
    for (int unsigned i = 0; i < WORD; i++)
    acc_next = (acc_next >> 1) ^ ((acc_next[0] ^ hash_q[i]) ? POLY : '0);
  end

  always_comb begin
    snap_d    = snap_q;
    idx_d     = idx_q;
    crc_d     = crc_q;
    hash_d    = hash_q;
    acc_d     = acc_q;
    count_d   = count_q;
    busy_d    = busy_q;
    fold_d    = 1'b0;
    overrun_d = overrun_q || (start && (busy_q || fold_q));
    if (fold_q) begin  // the new hash into the chain, the cycle after it is known
      acc_d   = acc_next;
      count_d = count_q + WORD'(1);
    end
    if (start) begin
      snap_d = cfg;
      idx_d  = '0;
      crc_d  = '1;
      busy_d = 1'b1;
    end else if (busy_q) begin
      crc_d = crc_next;
      idx_d = idx_q + IDX_W'(1);
      if (last) begin
        busy_d = 1'b0;
        fold_d = 1'b1;
        hash_d = ~crc_next;
      end
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      idx_q     <= '0;
      crc_q     <= '1;
      hash_q    <= '0;
      acc_q     <= '1;
      count_q   <= '0;
      busy_q    <= 1'b0;
      fold_q    <= 1'b0;
      overrun_q <= 1'b0;
    end else begin
      idx_q     <= idx_d;
      crc_q     <= crc_d;
      hash_q    <= hash_d;
      acc_q     <= acc_d;
      count_q   <= count_d;
      busy_q    <= busy_d;
      fold_q    <= fold_d;
      overrun_q <= overrun_d;
    end
  end

  always_ff @(posedge clk) begin
    snap_q <= snap_d;  // data: read only while busy, after a start loaded it
  end

  assign hash    = hash_q;
  assign acc     = ~acc_q;
  assign count   = count_q;
  assign busy    = busy_q || fold_q;
  assign overrun = overrun_q;

endmodule : op_cfg_hash
