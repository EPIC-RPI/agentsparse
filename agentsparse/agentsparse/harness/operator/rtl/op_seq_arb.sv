// Module:     op_seq_arb
// Function:   Shares the record fetch, the compare and the program store's read port
//             between the step and the lookahead (op_seq_ahead): a fetch or compare
//             request from either, the fetch's record index (the lookahead's while it
//             fetches, else the step's PC), and the store's reader (the compare while it
//             runs, else the fetch). The two never ask at once (the lookahead runs only
//             while the step waits for a call).
// Golden:     model/seq.py::arb
// Latency:    combinational
// Interfaces: requests [pulse]: st_fe_go, la_fe_go, st_cmp_go, la_cmp_go;
//             merged [pulse]: fe_go, cmp_go;
//             fetch index [level]: la_fe_sel, la_fe_idx, pc, fe_idx;
//             store address [level]: cmp_busy, cmp_tab_addr, fe_addr, rd_addr
// Testbench:  tb/op_seq
// Parameters: none (module parameters REC_AW, STORE_AW)

module op_seq_arb #(
    parameter int unsigned REC_AW   = 9,  // log2 records in the program store
    parameter int unsigned STORE_AW = 13  // program store word-address bits
) (
    input  logic                st_fe_go,
    input  logic                la_fe_go,
    input  logic                st_cmp_go,
    input  logic                la_cmp_go,
    output logic                fe_go,
    output logic                cmp_go,
    input  logic                la_fe_sel,
    input  logic [  REC_AW-1:0] la_fe_idx,
    input  logic [    REC_AW:0] pc,
    output logic [  REC_AW-1:0] fe_idx,
    input  logic                cmp_busy,
    input  logic [STORE_AW-1:0] cmp_tab_addr,
    input  logic [STORE_AW-1:0] fe_addr,
    output logic [STORE_AW-1:0] rd_addr
);

  assign fe_go   = st_fe_go || la_fe_go;
  assign cmp_go  = st_cmp_go || la_cmp_go;
  assign fe_idx  = la_fe_sel ? la_fe_idx : pc[REC_AW-1:0];
  assign rd_addr = cmp_busy ? cmp_tab_addr : fe_addr;

  logic unused;
  assign unused = &{1'b0, pc[REC_AW]};

endmodule : op_seq_arb
