// Properties: asp_width (asp prove --library asp_width; live assertions in every
//             simulation that instantiates it)
// prove:      IN_W=8 OUT_W=32
// prove:      IN_W=32 OUT_W=8
// prove:      IN_W=8 OUT_W=8
//
// Both streams keep the valid/ready contract (payload = data and last); with the output
// side withholding ready at most two cycles in a row, an input word is accepted within
// three cycles, or within 3 K when it is serialised into K = IN_W / OUT_W output words;
// a packing instance (its output registered) shows no valid right after reset.

bind asp_width asp_stream_in_chk #(.W(IN_W + 1), .WAIT(3 * (IN_W > OUT_W ? IN_W / OUT_W : 1))) u_in_chk (.clk, .rst_n, .valid(in_valid), .ready(in_ready), .data({in_data, in_last}));
bind asp_width asp_stream_out_chk #(.W(OUT_W + 1), .FAIR(2), .RESET_LOW(IN_W < OUT_W)) u_out_chk (.clk, .rst_n, .valid(out_valid), .ready(out_ready), .data({out_data, out_last}));
