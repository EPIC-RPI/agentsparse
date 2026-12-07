// Module:     attr_list
// Function:   Lint fixture (v1.3 S9 b): attribute lists, each item judged: a steering item
//             beside an intent item with a reason, a steering item after a bare one, and
//             a list of intent items with a reason (no finding).
// Golden:     model/demo.py::attr_list
// Latency:    1 cycle
// Interfaces: see the port list (lint fixture)
// Parameters: none

module attr_list (
    input  logic [7:0] a,
    output logic [7:0] y
);
  (* use_dsp = "yes", keep_hierarchy = "yes" *) logic [7:0] m3;  // why: dsp  S9
  (* keep, dont_touch = "true" *) logic [7:0] m2;  // S9
  (* ram_style = "block", use_dsp = "yes" *) logic [7:0] m4;  // why: both intent, a reason
  assign m3 = a;
  assign m2 = a;
  assign m4 = a;
  assign y  = m3 ^ m2 ^ m4;
endmodule
