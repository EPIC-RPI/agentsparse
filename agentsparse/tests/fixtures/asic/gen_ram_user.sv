// Test design for the memory mapping: two 2**7 x 256 library RAMs under a generate loop
// (each needs two bit-sliced macros; instance names carry the loop index in brackets).
module gen_ram_user (
    input  logic         clk,
    input  logic         we,
    input  logic [  6:0] a,
    input  logic [255:0] d,
    output logic [511:0] q
);
  for (genvar k = 0; k < 2; k++) begin : gen_buf
    asp_ram_sdp #(.AW(7), .DW(256)) u_ram (
        .clk, .wr_en(we), .wr_addr(a + 7'(k)), .wr_data(d), .rd_addr(a), .rd_data(q[k*256+:256])
    );
  end
endmodule
