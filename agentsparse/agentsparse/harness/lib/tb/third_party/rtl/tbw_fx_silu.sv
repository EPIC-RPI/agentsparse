// Test fixture: the vendored fable5_llm `fx_silu` (MIT) with our port names. ROM_FILE is
// the absolute path of third_party/fable5_llm/rtl/roms/sigmoid_pair_rom.hex.
module tbw_fx_silu #(
    parameter string ROM_FILE = ""
) (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        in_valid,
    input  logic [20:0] in_x,
    output logic        out_valid,
    output logic [15:0] out_y
);
  fx_silu #(
      .ROM_FILE(ROM_FILE)
  ) u_cell (
      .clk      (clk),
      .rstn     (rst_n),
      .in_valid (in_valid),
      .in_x     (in_x),
      .out_valid(out_valid),
      .out_y    (out_y)
  );
endmodule
