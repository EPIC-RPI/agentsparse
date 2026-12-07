# kernel_util.tcl: utilisation and the worst path of one kernel instance inside a linked
# design (the routed checkpoint kept by --save-temps).
#
#   vivado -mode batch -source kernel_util.tcl -tclargs \
#       <build>/_x/link/vivado/vpl/prj/prj.runs/impl_1/level0_wrapper_routed.dcp OUT_DIR mp_krnl_1
#
# Opening the full-device checkpoint takes about 10 minutes.
lassign $argv dcp out cu_name
open_checkpoint $dcp
set cu [get_cells -hier -filter "NAME =~ */${cu_name} && IS_PRIMITIVE == 0"]
puts "CU: $cu"
report_utilization -cells $cu -file $out/kernel_util_routed.rpt
report_utilization -cells $cu -hierarchical -hierarchical_depth 3 -file $out/kernel_util_hier_routed.rpt
report_timing -from [get_cells -hier -filter "NAME =~ ${cu}/*"] -max_paths 1 -file $out/kernel_worst_path.rpt
