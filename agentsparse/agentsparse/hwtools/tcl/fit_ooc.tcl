# asp fit: out-of-context synthesis, placement and routing of a kernel (a unit with its
# shell) confined to the region a platform link gives it, with the platform's clock
# uncertainty, then the physical reports of fit_phys.tcl. Invoked by agentsparse.flow.fit:
#   vivado -mode batch -source fit_ooc.tcl -tclargs <outdir> <top> <clk_port> <period_ns>
#          <uncertainty_ns> <part> <incdirs|-> <defines|-> <region.tcl|-> <src>...
# region.tcl (written by the caller) holds the pblock and the sites prohibited in it.

set outdir  [lindex $argv 0]
set top     [lindex $argv 1]
set clkport [lindex $argv 2]
set period  [lindex $argv 3]
set uncert  [lindex $argv 4]
set part    [lindex $argv 5]
set incdirs [lindex $argv 6]
set defines [lindex $argv 7]
set region  [lindex $argv 8]
set sources [lrange $argv 9 end]
source [file join [file dirname [info script]] fit_phys.tcl]
file mkdir $outdir

set t0 [clock seconds]
create_project -in_memory -part $part
if {$incdirs ne "-"} { set_property include_dirs [split $incdirs ","] [current_fileset] }
if {$defines ne "-"} { set_property verilog_define [split $defines ","] [current_fileset] }
read_verilog -sv $sources
set fh [open $outdir/clk.xdc w]
puts $fh "create_clock -period $period -name clk \[get_ports $clkport\]"
puts $fh "set_clock_uncertainty -setup $uncert \[get_clocks clk\]"
close $fh
read_xdc -mode out_of_context $outdir/clk.xdc
if {[file exists $outdir/io.xdc]} { read_xdc -mode out_of_context $outdir/io.xdc }
synth_design -top $top -mode out_of_context -part $part
set t_synth [expr {[clock seconds] - $t0}]
report_utilization -file $outdir/synth_utilization.rpt
report_utilization -hierarchical -hierarchical_depth 6 -file $outdir/synth_utilization_hier.rpt
report_timing_summary -no_detailed_paths -file $outdir/synth_timing_summary.rpt
# clock coverage (asp_clocks.tcl): asp fit refuses a kernel with registers no clock reaches
if {[catch {source [file join [file dirname [info script]] asp_clocks.tcl]} err]} {
    puts "AGENTSPARSE_NO_CLOCK_FACTS source: $err"
}
if {[catch {asp_clock_facts $outdir synth} err]} { puts "AGENTSPARSE_NO_CLOCK_FACTS synth: $err" }
source [file join [file dirname [info script]] asp_nets.tcl]
asp_wide_nets $outdir synth
puts "AGENTSPARSE_FIT_SYNTH $t_synth"

set t1 [clock seconds]
set scope ""
if {$region ne "-"} { source $region }
opt_design
place_design
phys_opt_design
set t_place [expr {[clock seconds] - $t1}]
report_timing_summary -no_detailed_paths -file $outdir/place_timing_summary.rpt
report_design_analysis -congestion -file $outdir/place_congestion.rpt
report_utilization -file $outdir/place_utilization.rpt
if {[llength [get_pblocks -quiet pb_fit]]} {
    report_utilization -pblocks [get_pblocks pb_fit] -file $outdir/place_pblock_utilization.rpt
}
puts "AGENTSPARSE_FIT_PLACED $t_place"

set t2 [clock seconds]
route_design
set t_route [expr {[clock seconds] - $t2}]
report_timing_summary -no_detailed_paths -file $outdir/route_timing_summary.rpt
# routed, and its timing written: the marker before the clock check, so a budget stop during
# check_timing still reads as routed (with the clock check unfinished)
puts "AGENTSPARSE_FIT_ROUTED $t_route"
if {[catch {asp_clock_facts $outdir route} err]} { puts "AGENTSPARSE_NO_CLOCK_FACTS route: $err" }
report_timing -setup -sort_by slack -max_paths 200 -nworst 1 -unique_pins -file $outdir/route_paths.rpt
report_utilization -file $outdir/route_utilization.rpt
report_utilization -hierarchical -hierarchical_depth 8 -file $outdir/route_utilization_hier.rpt
asp_phys $outdir/phys $scope
set fh [open $outdir/phys/phys_scope.txt w]; puts $fh $scope; close $fh
set fh [open $outdir/fit_seconds.txt w]; puts $fh "$t_synth $t_place $t_route"; close $fh
puts "AGENTSPARSE_FIT_DONE $t_synth $t_place $t_route"
