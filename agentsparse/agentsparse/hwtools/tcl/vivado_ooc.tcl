# Out-of-context synthesis (+ optional implementation) with the reports
# agentsparse.hwtools.vivado parses. Invoked by the wrapper, not by hand:
#   vivado -mode batch -source vivado_ooc.tcl -tclargs <outdir> <top> <clk_port>
#          <period_ns> <part> <impl:0|1> <incdirs:comma|-> <defines:comma|-> <src>...
set outdir  [lindex $argv 0]
set top     [lindex $argv 1]
set clkport [lindex $argv 2]
set period  [lindex $argv 3]
set part    [lindex $argv 4]
set do_impl [lindex $argv 5]
set incdirs [lindex $argv 6]
set defines [lindex $argv 7]
set sources [lrange $argv 8 end]
file mkdir $outdir

set t0 [clock seconds]
create_project -in_memory -part $part
if {$incdirs ne "-"} { set_property include_dirs [split $incdirs ","] [current_fileset] }
if {$defines ne "-"} { set_property verilog_define [split $defines ","] [current_fileset] }
read_verilog -sv $sources
# The clock constraint must be in place *before* synth_design so synthesis is
# timing-driven; an XDC read here applies to the OOC top's port.
set xdc $outdir/clk.xdc
set fh [open $xdc w]
puts $fh "create_clock -period $period -name clk \[get_ports $clkport\]"
close $fh
read_xdc -mode out_of_context $xdc
# The ports' I/O timing when the caller wrote one (asp synth --shell-io): without it no
# path through a port is timed.
if {[file exists $outdir/io.xdc]} { read_xdc -mode out_of_context $outdir/io.xdc }
synth_design -top $top -mode out_of_context -part $part
set t_synth [expr {[clock seconds] - $t0}]
report_timing_summary -file $outdir/synth_timing_summary.rpt
report_timing -max_paths 3 -file $outdir/synth_critical_paths.rpt
# which clocks exist and which register clock pins none reaches (asp_clocks.tcl): a second
# clock domain is untimed by the one create_clock above, and the verdict fails on it
if {[catch {source [file join [file dirname [info script]] asp_clocks.tcl]} err]} {
    puts "AGENTSPARSE_NO_CLOCK_FACTS source: $err"
}
if {[catch {asp_clock_facts $outdir synth} err]} { puts "AGENTSPARSE_NO_CLOCK_FACTS synth: $err" }
# asp synth explain: the 50 worst paths to distinct endpoints (one per endpoint pin), and
# the worst path into each top-level instance (a family of 50 lanes would hide the rest)
proc asp_paths {outdir stage} {
    report_timing -max_paths 50 -nworst 1 -unique_pins -file $outdir/${stage}_paths.rpt
    set f $outdir/${stage}_paths_by_instance.rpt
    close [open $f w]
    if {[catch {
        set regs [all_registers -cells]
        foreach c [get_cells -quiet -filter {IS_PRIMITIVE == 0}] {
            set ends [filter -quiet $regs "NAME =~ $c/*"]
            if {[llength $ends] > 0} {
                report_timing -to $ends -max_paths 1 -nworst 1 -append -file $f
            }
        }
    } err]} { puts "asp_paths: per-instance paths not reported: $err" }
}
asp_paths $outdir synth
# asp synth's placement warnings (asp_nets.tcl)
source [file join [file dirname [info script]] asp_nets.tcl]
asp_wide_nets $outdir synth
report_utilization    -file $outdir/synth_utilization.rpt
report_utilization    -hierarchical -file $outdir/synth_utilization_hier.rpt
set fh [open $outdir/synth_seconds.txt w]; puts $fh $t_synth; close $fh
puts "AGENTSPARSE_SYNTH_DONE $t_synth"

if {$do_impl} {
    set t1 [clock seconds]
    opt_design
    place_design
    phys_opt_design
    route_design
    set t_impl [expr {[clock seconds] - $t1}]
    report_timing_summary -file $outdir/impl_timing_summary.rpt
    report_timing -max_paths 3 -file $outdir/impl_critical_paths.rpt
    if {[catch {asp_clock_facts $outdir impl} err]} { puts "AGENTSPARSE_NO_CLOCK_FACTS impl: $err" }
    asp_paths $outdir impl
    report_utilization    -file $outdir/impl_utilization.rpt
    report_utilization    -hierarchical -file $outdir/impl_utilization_hier.rpt
    report_route_status   -file $outdir/impl_route_status.rpt
    # the congestion windows (placer final, router initial) and the cells in them; the
    # levels per direction are in the log (Place 30-612, Route 35-449): asp synth --impl
    if {[catch {report_design_analysis -congestion -file $outdir/impl_congestion.rpt} err]} {
        puts "AGENTSPARSE_IMPL_NO_CONGESTION $err"
    }
    report_power          -file $outdir/impl_power.rpt
    set fh [open $outdir/impl_seconds.txt w]; puts $fh $t_impl; close $fh
    puts "AGENTSPARSE_IMPL_DONE $t_impl"
}
