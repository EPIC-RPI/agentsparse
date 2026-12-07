// Module:     op_seq_tokens
// Function:   The sequencer's only variables: the token counter t and the four
//             token-indexed values V[i] = init[i] + t * stride[i] (64 bits, modulo 2^64),
//             loaded at a program's start and advanced by one token at each LOOP.
// Golden:     model/seq.py::token_values
// Latency:    1 cycle (load or step -> t and V updated on the next cycle)
// Interfaces: control [pulse]: load, step;
//             values in [static]: v_init, v_stride (held while a program runs);
//             values out [level]: t, v (V[i] at bits 64i)
// Parameters: none (module parameters N_V, VAL_W, T_W: the register map's sizes)

module op_seq_tokens #(
    parameter int unsigned N_V   = 4,   // token-indexed values (model/seq.py N_V)
    parameter int unsigned VAL_W = 64,  // bits per value (V_INIT / V_STRIDE register pairs)
    parameter int unsigned T_W   = 32   // token counter bits (TOKEN, N_TOKENS registers)
) (
    input logic clk,
    input logic rst_n,

    input logic                 load,
    input logic                 step,
    input logic [N_V*VAL_W-1:0] v_init,
    input logic [N_V*VAL_W-1:0] v_stride,

    output logic [      T_W-1:0] t,
    output logic [N_V*VAL_W-1:0] v
);

  logic [T_W-1:0] t_q, t_d;
  logic [N_V*VAL_W-1:0] v_q, v_d;

  always_comb begin
    t_d = t_q;
    v_d = v_q;
    if (load) begin
      t_d = '0;
      v_d = v_init;
    end else if (step) begin
      t_d = t_q + T_W'(1);
      for (int unsigned i = 0; i < N_V; i++)
      v_d[VAL_W*i+:VAL_W] = v_q[VAL_W*i+:VAL_W] + v_stride[VAL_W*i+:VAL_W];
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      t_q <= '0;
      v_q <= '0;
    end else begin
      t_q <= t_d;
      v_q <= v_d;
    end
  end

  assign t = t_q;
  assign v = v_q;

endmodule : op_seq_tokens
