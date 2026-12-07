// A file verible-verilog-format (commit 2024-06-10) reads but cannot format: its own
// check of its output fails on these macro uses ("Formatted output is lexically different
// from the input. Please file a bug."), it echoes the input and exits 0. Cut down from a
// shell register file by deleting lines while the failure stayed.
module unformattable #(
);
  localparam logic [DW-1:0] GEOM = DW'((`MP_BEAT_BYTES / 4) | ($clog2(`OP_N_OPND) << 6)
      | (`OP_N_COUNTERS << 24));  // a packed geometry word
  if (`MP_ADDR_W != 2 * DW || `MP_CFG_W != DW || `OP_OPND_BYTES_W != DW
      || `OP_FRAMES_W != DW || `OP_N_OPND > `OP_MAX_OPND) begin : gen_check_widths
  end
endmodule : unformattable
