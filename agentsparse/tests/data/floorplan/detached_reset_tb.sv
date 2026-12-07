// A detached task in SLR2 (control SLR0) wired as asp floorplan apply wires it: TAPA's FSM
// start register (set on the global start, cleared by the FSM's reset), two asp_fp_reg_stage
// to SLR2, the task's reset from the SLR tree (SLR1 -> SLR2) or the task tree (SLR1 -> SLR2 ->
// the task's own register; the FSM behind SLR0's stage and its own). A second reset of RST2
// cycles follows a run: afterwards the task must not see a start that nobody gave.
module tb;
  logic clk = 1'b0, ap_rst_n = 1'b0, gstart = 1'b0, clear = 1'b0;
  always #1 clk = ~clk;
  logic r0, r1, r2, rinst, rfsm;
  asp_fp_rst_stage s0 (.clk(clk), .rst_n(ap_rst_n), .stage_rst_n(r0));
  asp_fp_rst_stage s1 (.clk(clk), .rst_n(ap_rst_n), .stage_rst_n(r1));
  asp_fp_rst_stage s2 (.clk(clk), .rst_n(r1), .stage_rst_n(r2));
  asp_fp_rst_stage si (.clk(clk), .rst_n(r2), .stage_rst_n(rinst));
  asp_fp_rst_stage sf (.clk(clk), .rst_n(r0), .stage_rst_n(rfsm));
  wire fsm_rst_n = `TASKTREE ? rfsm : ap_rst_n;
  wire task_rst_n = `TASKTREE ? rinst : r2;
  logic st;
  always_ff @(posedge clk) if (!fsm_rst_n) st <= 1'b0; else if (gstart) st <= 1'b1;
  logic q1, q2;
  asp_fp_reg_stage #(.WIDTH(1)) a1 (.clk(clk), .d(st), .q(q1));
  asp_fp_reg_stage #(.WIDTH(1)) a2 (.clk(clk), .d(q1), .q(q2));
  int seen = 0, in_rst = 0;
  always_ff @(posedge clk) begin
    if (clear) seen <= 0;
    else if (task_rst_n && q2) seen <= seen + 1;
    if (!task_rst_n && q2) in_rst <= in_rst + 1;
  end
  initial begin
    repeat (20) @(posedge clk);
    ap_rst_n <= 1'b1;
    gstart <= 1'b1;
    repeat (4) @(posedge clk);  // the control block holds ap_start until the FSM takes it
    gstart <= 1'b0;
    repeat (20) @(posedge clk);
    $display("FIRST seen=%0d in_rst=%0d", seen, in_rst);
    ap_rst_n <= 1'b0;
    clear <= 1'b1;
    repeat (`RST2) @(posedge clk);
    ap_rst_n <= 1'b1;
    clear <= 1'b0;
    repeat (20) @(posedge clk);
    $display("SECOND seen=%0d in_rst=%0d", seen, in_rst);
    $finish;
  end
endmodule
