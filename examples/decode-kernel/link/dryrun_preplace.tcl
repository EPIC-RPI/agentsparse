# Dry run of asp floorplan apply's pre-place Tcl on the link's own post-opt checkpoint.
#   vivado -mode batch -source dryrun_preplace.tcl -tclargs <level0_wrapper_opt.dcp> <preplace.tcl> <report dir>
# Nothing is written back to the checkpoint. Pass: the log shows ASP_FLOORPLAN_DONE <n> of <n>
# (the Tcl errors out on any pattern it cannot find) and one ASP_FLOORPLAN_SLOT line per half.
lassign $argv dcp pre rep
file mkdir $rep
open_checkpoint $dcp
if {[catch {source $pre} err]} {
  puts "DRYRUN_FAILED: $err"
  exit 1
}
set pbs [get_pblocks -quiet asp_fp_*]
puts "DRYRUN_PBLOCKS [llength $pbs]: $pbs"
file delete -force $rep/pblock_utilization.rpt
foreach pb [concat $pbs [get_pblocks -quiet pblock_dynamic_SLR*]] {
  report_utilization -pblocks $pb -append -file $rep/pblock_utilization.rpt
  puts "DRYRUN_CELLS $pb [llength [get_cells -quiet -of_objects $pb]]"
}
puts "DRYRUN_OK"
exit 0
