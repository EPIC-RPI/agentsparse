// Module:     mul_cmp42
// Function:   Signed multiplier whose K low partial-product columns are reduced by an
//             approximate 4:2 compressor: in each column c < K the bits of the magnitude
//             array, in row order, go four at a time through one compressor (sum' at 2^c,
//             carry' at 2^(c+1)); every other bit is added exactly; the sign is applied last.
// Golden:     model/mul_cmp42.py::numerical
// Latency:    combinational
// Interfaces: operands [level]: a, b (no handshake);
//             product [level]: y (no handshake)
// Parameters: none (module parameter W = operand bits, OUT_W = 2*W derived; cell
//             parameter K = compressed low columns, 0 <= K <= 2W-1, set by the harness;
//             K = 0 is exact)
//
// The compressor is Design 2 of Momeni et al. (IEEE TC 2015) as given by its truth table
// (Table III): carry' = (x1|x2) & (x3|x4), sum' = ~((x1^x2) & (x3^x4)); it errs on 4 of 16
// input patterns, among them all-zero (output 1). Where the compressors sit is this
// library's own choice (one layer, full groups of four in the K low columns), not the
// paper's Dadda-tree multipliers, so this cell's error is not the paper's.

module mul_cmp42 #(
    parameter  int W     = 8,     // operand bits
    parameter  int K     = 6,     // low columns reduced by approximate compressors
    localparam int OUT_W = 2 * W  // product bits
) (
    input  logic [    W-1:0] a,
    input  logic [    W-1:0] b,
    output logic [OUT_W-1:0] y
);

  localparam int COLS = 2 * W - 1;  // columns of the W x W magnitude array
  localparam int GROUP = 4;  // inputs of one compressor

  if (K < 0 || K > COLS) begin : g_k_check
    $error("mul_cmp42: K must satisfy 0 <= K <= 2W-1");
  end

  // {carry', sum'} of the approximate compressor on x = {x4, x3, x2, x1}; as a number it
  // is 2 * carry' + sum'.
  function automatic logic [1:0] cmp42(input logic [GROUP-1:0] x);
    logic x1, x2, x3, x4, carry, sum;
    {x4, x3, x2, x1} = x;
    carry = (x1 | x2) & (x3 | x4);
    sum = ~((x1 ^ x2) & (x3 ^ x4));
    cmp42 = {carry, sum};
  endfunction

  // Lowest row with a bit in column c, bits in column c, compressors in column c.
  function automatic int first_row(input int c);
    first_row = (c >= W) ? c - W + 1 : 0;
  endfunction
  function automatic int col_bits(input int c);
    col_bits = (c < W) ? c + 1 : COLS - c;
  endfunction
  function automatic int groups(input int c);
    groups = (c < K) ? col_bits(c) / GROUP : 0;
  endfunction

  logic neg;  // result sign
  logic [W-1:0] mag_a, mag_b;  // operand magnitudes; 2^(W-1) fits in W unsigned bits
  logic [W-1:0] pp[W];  // pp[j][i] = mag_a[i] & mag_b[j], in column i + j
  logic [COLS-1:0][OUT_W-1:0] col_y;  // compressor outputs of each column, at their weights
  logic [OUT_W-1:0] mag_y;  // approximate magnitude product

  assign neg   = a[W-1] ^ b[W-1];
  assign mag_a = a[W-1] ? -a : a;
  assign mag_b = b[W-1] ? -b : b;

  for (genvar j = 0; j < W; j++) begin : g_pp
    assign pp[j] = mag_a & {W{mag_b[j]}};
  end

  for (genvar c = 0; c < COLS; c++) begin : g_col
    localparam int R0 = first_row(c);  // lowest row of this column
    logic [OUT_W-1:0] part;  // this column's compressor outputs
    always_comb begin
      part = '0;
      for (int g = 0; g < groups(c); g++) begin
        int r;  // first row of group g
        logic [GROUP-1:0] x;  // the group's bits: row r + k, at i = c - (r + k)
        r = R0 + GROUP * g;
        for (int k = 0; k < GROUP; k++) x[k] = pp[r+k][c-r-k];
        part = part + (OUT_W'(cmp42(x)) << c);
      end
    end
    assign col_y[c] = part;
  end

  // Every bit not fed to a compressor, exactly, plus the compressor outputs.
  always_comb begin
    mag_y = '0;
    for (int j = 0; j < W; j++) begin
      for (int i = 0; i < W; i++) begin
        if (j - first_row(i + j) >= GROUP * groups(i + j)) begin
          mag_y = mag_y + (OUT_W'(pp[j][i]) << (i + j));
        end
      end
    end
    for (int c = 0; c < COLS; c++) mag_y = mag_y + col_y[c];
  end

  assign y = neg ? -mag_y : mag_y;

endmodule : mul_cmp42
