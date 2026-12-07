// Properties: asp_fifo (asp prove --library asp_fifo; live assertions in every simulation
//             that instantiates it)
// prove:      WIDTH=8 DEPTH=4
// prove:      WIDTH=3 DEPTH=2
//
// Both streams keep the valid/ready contract; a push is accepted within three cycles
// when the popping side withholds ready at most two; no word is lost, duplicated,
// reordered or created, and the FIFO never holds more than DEPTH words.

bind asp_fifo asp_stream_in_chk #(.W(WIDTH), .WAIT(3)) u_push_chk (.clk, .rst_n, .valid(push_valid), .ready(push_ready), .data(push_data));
bind asp_fifo asp_stream_out_chk #(.W(WIDTH), .FAIR(2)) u_pop_chk (.clk, .rst_n, .valid(pop_valid), .ready(pop_ready), .data(pop_data));
bind asp_fifo asp_stream_order_chk #(.W(WIDTH), .HOLD(DEPTH)) u_order_chk (.clk, .rst_n, .in_valid(push_valid), .in_ready(push_ready), .in_data(push_data), .out_valid(pop_valid), .out_ready(pop_ready), .out_data(pop_data));
