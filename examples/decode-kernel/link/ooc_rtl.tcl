# Vivado out-of-context synthesis of an exported RTL task (asp export rtl --wrap tapa --inline):
# its files in the export's compile order, top the task's shell, 300 MHz, ports untimed.
# Usage: vivado -mode batch -source ooc_rtl.tcl -tclargs EXPORT_DIR OUT_DIR TASK
set exp [lindex $argv 0]; set out [lindex $argv 1]; set task [lindex $argv 2]
file mkdir $out/$task
if {[catch {
  create_project -in_memory -part xcu280-fsvh2892-2L-e
  set fh [open $exp/filelist.f]; set files [split [string trim [read $fh]] "\n"]; close $fh
  foreach f $files { if {[string match *.v $f]} { read_verilog $exp/$f } else { read_verilog -sv $exp/$f } }
  synth_design -top $task -part xcu280-fsvh2892-2L-e -mode out_of_context
  create_clock -name ap_clk -period 3.333 [get_ports ap_clk]
  report_utilization -file $out/$task/util.rpt
  report_timing_summary -file $out/$task/timing.rpt
} msg]} { set fh [open $out/$task/FAILED.txt w]; puts $fh $msg; close $fh }
set fh [open $out/done.txt a]; puts $fh "$task [clock format [clock seconds] -format %T]"; close $fh
exit
