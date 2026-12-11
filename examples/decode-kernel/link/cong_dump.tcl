# Read-only placement facts of a placed link checkpoint for the congestion study (a project note); the
# analysis is offline (link/cong_analyse.py). Nothing is written back to the checkpoint.
#   vivado -mode batch -nojournal -source cong_dump.tcl -tclargs CHECKPOINT OUT_DIR
# OUT_DIR: cells_<group>.txt (one "name site" a line: the kernel's placed leaf cells, hmss_0's,
# the platform's other ulp cells), xnets.txt (every net crossing an SLR boundary: name, the
# SLRs it crosses, and each leaf pin's cell site), win_*.txt (each congestion window's slice
# range), lutram.txt (the kernel's LUT-RAM and SRL cells: name, site, ref).
set dcp [lindex $argv 0]
set out [lindex $argv 1]
file mkdir $out
open_checkpoint $dcp
set k level0_i/ulp/dk_top_1/inst
proc dump {f cells} {
  set fh [open $f w]
  foreach n [get_property NAME $cells] l [get_property LOC $cells] r [get_property REF_NAME $cells] {
    puts $fh "$n $l $r"
  }
  close $fh
}
dump $out/cells_kernel.txt [get_cells -hier -filter "IS_PRIMITIVE && LOC != \"\" && NAME =~ $k/*"]
dump $out/cells_hmss.txt [get_cells -hier -filter {IS_PRIMITIVE && LOC != "" && NAME =~ level0_i/ulp/hmss_0/*}]
dump $out/cells_ulp_other.txt [get_cells -hier -filter "IS_PRIMITIVE && LOC != \"\" && NAME =~ level0_i/ulp/* && NAME !~ $k/* && NAME !~ level0_i/ulp/hmss_0/*"]
# the congestion windows' tiles as slice ranges (from rda_congestion.rpt, the placer's report)
foreach {tag a b} {L7S CLEM_X19Y32 CLEM_X79Y159 L6S CLEL_R_X38Y51 CLEM_X69Y114 L6N CLEL_R_X84Y33 CLEM_X115Y96 S5E CLEL_R_X50Y7 CLEL_R_X65Y38} {
  set fh [open $out/win_$tag.txt w]
  puts $fh "[get_sites -of_objects [get_tiles $a]] | [get_sites -of_objects [get_tiles $b]]"
  close $fh
}
# nets crossing an SLR boundary: their leaf pins' sites
set fh [open $out/xnets.txt w]
foreach n [get_nets -hier -top_net_of_hierarchical_group -filter {CROSSING_SLRS != ""}] {
  set pins [get_pins -quiet -leaf -of_objects $n]
  set locs [get_property LOC [get_cells -quiet -of_objects $pins]]
  puts $fh "$n|[get_property CROSSING_SLRS $n]|$locs"
}
close $fh
set fh [open $out/done.txt w]; puts $fh "$dcp [clock format [clock seconds]]"; close $fh
close_design
exit
