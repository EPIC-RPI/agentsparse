// A text fixture for tests/test_hlsscan.py: a Vitis HLS solution's RTL (port list only).
module Ask (ap_clk, cmd_read, rsp_read, ack_read, req_write, fwd_write, done_write);
  input ap_clk;
  output cmd_read;
  output rsp_read;
  output ack_read;
  output req_write;
  output fwd_write;
  output done_write;
endmodule
