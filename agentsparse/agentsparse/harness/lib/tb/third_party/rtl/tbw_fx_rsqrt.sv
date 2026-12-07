// Test fixture: the vendored fable5_llm `fx_rsqrt` (MIT) with our port names. ROM_FILE is
// the absolute path of third_party/fable5_llm/rtl/roms/rsqrt_rom.hex (the bench passes it).
module tbw_fx_rsqrt #(
    parameter string ROM_FILE = ""
) (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        start,
    input  logic [47:0] v,
    input  logic [ 5:0] p,
    output logic        done,
    output logic [31:0] r,
    output logic [ 7:0] e
);
  fx_rsqrt #(
      .ROM_FILE(ROM_FILE)
  ) u_cell (
      .clk  (clk),
      .rstn (rst_n),
      .start(start),
      .v    (v),
      .p_in (p),
      .done (done),
      .r_out(r),
      .e_out(e)
  );
endmodule
