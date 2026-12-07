# Synthesize one top out of context and write its functional-simulation netlist.
# Invoked by agentsparse.verify.netlist, not by hand:
#   vivado -mode batch -source gls_netlist.tcl -tclargs <outdir> <top> <part>
#          <incdirs:comma|-> <src>...
# The netlist instantiates UNISIM primitives (LUTn, FDRE, CARRY8, DSP48E2, RAMB36E2, ...)
# and carries its own `glbl` module; it is simulated against Vivado's unisims_ver library.
set outdir  [lindex $argv 0]
set top     [lindex $argv 1]
set part    [lindex $argv 2]
set incdirs [lindex $argv 3]
set sources [lrange $argv 4 end]
file mkdir $outdir

set t0 [clock seconds]
create_project -in_memory -part $part
if {$incdirs ne "-"} { set_property include_dirs [split $incdirs ","] [current_fileset] }
read_verilog -sv $sources
synth_design -top $top -mode out_of_context -part $part
write_verilog -mode funcsim -force $outdir/${top}_netlist.v
report_utilization -file $outdir/utilization.rpt
set fh [open $outdir/seconds.txt w]; puts $fh [expr {[clock seconds] - $t0}]; close $fh
puts "ASP_GLS_NETLIST_DONE"
