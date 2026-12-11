# Hierarchical utilisation of the kernel cell of a link checkpoint, opened READ-ONLY (nothing is
# written back; no write_checkpoint). provenance/breakdown.py classifies the dump offline.
#   vivado -mode batch -nojournal -source dump_util.tcl -tclargs CHECKPOINT OUT_DIR [KERNEL_CELL]
# OUT_DIR gets kernel_hier.rpt (the kernel cell, every level), top_hier.rpt (the design, two
# levels: the platform beside the kernel) and design.rpt (whole-design totals).
set dcp [lindex $argv 0]
set out [lindex $argv 1]
set k [expr {[llength $argv] > 2 ? [lindex $argv 2] : "level0_i/ulp/dk_top_1/inst"}]
file mkdir $out
open_checkpoint $dcp
report_utilization -hierarchical -hierarchical_depth 80 -cells [get_cells $k] -file $out/kernel_hier.rpt
report_utilization -hierarchical -hierarchical_depth 3 -file $out/top_hier.rpt
report_utilization -file $out/design.rpt
set fh [open $out/done.txt w]; puts $fh "$dcp $k [clock format [clock seconds]]"; close $fh
close_design
exit
