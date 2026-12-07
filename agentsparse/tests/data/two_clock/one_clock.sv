// The single-clock control of the clock-coverage vendor check (check_vendor.py): one clock
// port, a block RAM, a DSP multiply-accumulate and a shift register Vivado maps to SRLs.
// Every register is clocked by clk, so the clock coverage must read covered and the
// timing verdict "met" at 300 MHz.
module one_clock (
    input  logic        clk,
    input  logic        we,
    input  logic [9:0]  addr,
    input  logic [35:0] wd,
    input  logic [17:0] a,
    input  logic [17:0] b,
    input  logic [7:0]  sh_in,
    output logic [35:0] rd,
    output logic [47:0] p,
    output logic [7:0]  sh_out
);
  (* ram_style = "block" *) logic [35:0] mem [1024];
  logic [9:0] addr_q;
  always_ff @(posedge clk) begin
    addr_q <= addr;
    if (we) mem[addr_q] <= wd;
    rd <= mem[addr_q];
  end

  logic [17:0] a_q, b_q;
  logic [35:0] m_q;
  logic [47:0] acc;
  always_ff @(posedge clk) begin
    a_q <= a;
    b_q <= b;
    m_q <= a_q * b_q;
    acc <= acc + 48'(m_q);
  end
  assign p = acc;

  logic [7:0] sr [16];
  always_ff @(posedge clk) begin
    sr[0] <= sh_in;
    for (int i = 1; i < 16; i++) sr[i] <= sr[i-1];
  end
  assign sh_out = sr[15];
endmodule
