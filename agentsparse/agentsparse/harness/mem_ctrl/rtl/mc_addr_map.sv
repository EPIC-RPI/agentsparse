// Module:     mc_addr_map
// Function:   Splits a transaction address into bank group, bank, row and column by
//             fixed bit slices whose positions the generated header gives (the U280 map
//             row | BG1 | bank | column | BG0, or row | bank | column).
// Golden:     model/addr_map.py::decode
// Latency:    combinational
// Interfaces: tx_addr (transaction address: byte address >> BB_BITS) -> bank (flat
//             index bank group * NBA + bank in group; its high BG_W bits are the
//             group), row, col (no handshake)
// Parameters: TX_AW, BB_BITS, BG_W, BA_W, BANK_W, ROW_W, COL_W, COL_LSB, BG_LO_LSB,
//             BG_HI_LSB, BA_LSB, ROW_LSB
//
// Design follows Ramulator 2.1's IAddrMapper implementations (fixed slices, no hashing,
// controller/addr_mapper/impl/ro_ba_ra_co_ch.cpp); the U280 map is the deployed
// USER_MC0_ADDR_BIT of the site's HBM configuration.
`include "mc_params.svh"

module mc_addr_map (
    input  logic [ `MC_TX_AW-1:0] tx_addr,
    output logic [`MC_BANK_W-1:0] bank,
    output logic [ `MC_ROW_W-1:0] row,
    output logic [ `MC_COL_W-1:0] col
);

  // Field positions in the transaction address (the header's are byte-address bits).
  localparam int unsigned COL_AT = `MC_COL_LSB - `MC_BB_BITS;  // column
  localparam int unsigned LO_AT = `MC_BG_LO_LSB - `MC_BB_BITS;  // bank group bit 0
  localparam int unsigned HI_AT = `MC_BG_HI_LSB - `MC_BB_BITS;  // bank group bits above 0
  localparam int unsigned BA_AT = `MC_BA_LSB - `MC_BB_BITS;  // bank in group
  localparam int unsigned ROW_AT = `MC_ROW_LSB - `MC_BB_BITS;  // row

  assign bank = {tx_addr[HI_AT+:(`MC_BG_W-1)], tx_addr[LO_AT], tx_addr[BA_AT+:`MC_BA_W]};
  assign row  = tx_addr[ROW_AT+:`MC_ROW_W];
  assign col  = tx_addr[COL_AT+:`MC_COL_W];

endmodule : mc_addr_map
