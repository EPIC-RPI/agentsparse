// A text fixture for tests/test_hlsscan.py: the port list of a task whose request goes out
// through a sub-call (the scan reads a FIFO's direction from these ports).
module Tok (ap_clk, cmd_read, ack_read, late_read, tok_write);
  input ap_clk;
  output cmd_read;
  output ack_read;
  output late_read;
  output tok_write;
endmodule
