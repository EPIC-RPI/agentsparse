# Vivado out-of-context synthesis of each HLS task module of the kernel program's TAPA RTL
# (tapa compile at 3.33 ns), 300 MHz, ports untimed: per-task areas for the floorplan
# solver in place of HLS's estimates, each task's own post-synthesis slack, and its checkpoint
# (post_synth.dcp: kept, so that a later question needs no re-synthesis). After
# dk-skel2's scripts/ooc_tasks.tcl. One task's failure does not stop the others.
# Usage: vivado -mode batch -source ooc_tasks.tcl -tclargs HDL_DIR OUT_DIR TASK...
set hdl [lindex $argv 0]
set out [lindex $argv 1]
foreach task [lrange $argv 2 end] {
  file mkdir $out/$task
  if {[catch {
    create_project -in_memory -part xcu280-fsvh2892-2L-e
    foreach f [glob $hdl/*.v] { read_verilog $f }
    synth_design -top $task -part xcu280-fsvh2892-2L-e -mode out_of_context
    create_clock -name ap_clk -period 3.333 [get_ports ap_clk]
    report_utilization -file $out/$task/util.rpt
    write_checkpoint -force $out/$task/post_synth.dcp
    report_timing_summary -file $out/$task/timing.rpt
  } msg]} { set fh [open $out/$task/FAILED.txt w]; puts $fh $msg; close $fh }
  catch {close_project}
  set fh [open $out/done.txt a]; puts $fh "$task [clock format [clock seconds] -format %T]"; close $fh
}
exit
