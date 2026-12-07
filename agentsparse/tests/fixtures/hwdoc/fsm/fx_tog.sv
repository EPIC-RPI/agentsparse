// Module:     fx_tog
// Function:   A one-bit state machine: toggles between EVEN and ODD on flip.
// Golden:     none (structural)
// Latency:    1 cycle
// Interfaces: flip (in); phase (out)
// Parameters: none

module fx_tog (
    input  logic clk,
    input  logic rst_n,
    input  logic flip,
    output logic phase
);

  typedef enum logic {
    P_EVEN,  // an even number of flips
    P_ODD    // an odd number
  } phase_t;

  phase_t phase_d, phase_q;

  always_comb phase_d = flip ? (phase_q == P_EVEN ? P_ODD : P_EVEN) : phase_q;

  always_ff @(posedge clk) begin
    if (!rst_n) phase_q <= P_EVEN;
    else phase_q <= phase_d;
  end

  assign phase = phase_q == P_ODD;

endmodule
