// synthetic, in the layout of Vitis HLS's generated pipeline modules
module Demux_Demux_Pipeline_dmx_loop (ap_clk, in_s_empty_n, out_0_full_n, out_0_write);
always @ (*) begin
    ap_block_state1_pp0_stage0_iter0 = ((icmp_ln10_fu_1_p2 == 1'd1) & (in_s_empty_n == 1'b0));
end

always @ (*) begin
    if (((ap_enable_reg_pp0_iter1 == 1'b1) & (1'b0 == ap_block_pp0_stage0_11001) & (1'b1 == ap_CS_fsm_pp0_stage0))) begin
        out_0_write = 1'b1;
    end else begin
        out_0_write = 1'b0;
    end
end
endmodule
