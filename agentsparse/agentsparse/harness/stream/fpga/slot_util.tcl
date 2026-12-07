# slot_util.tcl: utilisation of the stream kernel's slots, deep enough to see each slot's
# unit, feed and counters (the memory-path kernel_util.tcl stops at depth 3, which in the
# routed design is the slot itself: the compute unit appears twice above the kernel).
#
#   vivado -mode batch -source slot_util.tcl -tclargs <routed.dcp> OUT_DIR st_krnl_1
lassign $argv dcp out cu_name
open_checkpoint $dcp
set cu [get_cells -hier -filter "NAME =~ */${cu_name} && IS_PRIMITIVE == 0"]
puts "CU: $cu"
report_utilization -cells $cu -hierarchical -hierarchical_depth 5 -file $out/slot_util_hier_routed.rpt
