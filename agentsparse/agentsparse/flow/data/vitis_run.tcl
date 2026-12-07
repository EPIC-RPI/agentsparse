# Shared Vitis HLS flow, run by `asp regress` / `asp synth` for an hls-flavor study; never
# copied into a study. Everything comes from the environment:
#   HLS_PROJ   project directory (under build/<point>/hls)   HLS_TOP   top function
#   HLS_SRCS   design sources (space separated)              HLS_TB    testbench sources
#   HLS_CFLAGS include and define flags for every source     HLS_TBFLAGS extra testbench flags
#   HLS_STEPS  comma list of csim,csynth,cosim               HLS_PART, HLS_CLK_MHZ
#   HLS_DIRECTIVES  the study's directives.tcl (optional)     HLS_RESET_ASYNC 0|1
#   HLS_PARAMS_TCL  the point's parameters as the Tcl array P (P(NAME) = value), sourced
#                   before the directives: `set_directive_pipeline -II $P(DOT_II) ...`
#                   follows a parameter, so asp sweep can vary it (optional)
#   HLS_MODULE_PREFIX  prefix of every generated module name (the unit's hand-written
#                      wrapper takes the top's name; optional)
#   HLS_FLOW_TARGET    vivado (default: an RTL block for a harness slot, scalars may be
#                      ap_none wires) or vitis (a kernel for v++)
#   HLS_REOPEN         1: open the project and solution an earlier run synthesized, as they
#                      are (no reset, no settings), and run only HLS_STEPS on them: the
#                      co-simulation step after csynth (optional)
#
# The generated RTL is a block inside the harness's own kernel, never a v++ kernel of its
# own, hence -flow_target vivado. No reset register (-register_reset_num 0; Vitis' default
# is 3): a design with AXI ports gets an active-low synchronous reset, otherwise taken
# through that many flops without a reset of their own, so outputs would follow rst_n late
# and lint S14 would see every handshake register reset by an unreset flop.
set proj   $::env(HLS_PROJ)
set top    $::env(HLS_TOP)
set srcs   $::env(HLS_SRCS)
set tbs    $::env(HLS_TB)
set cflags $::env(HLS_CFLAGS)
set tbflags $::env(HLS_TBFLAGS)
set steps  [split $::env(HLS_STEPS) ","]
set part   $::env(HLS_PART)
set mhz    $::env(HLS_CLK_MHZ)
set period [format %.3f [expr {1000.0 / $mhz}]]

if {[info exists ::env(HLS_REOPEN)] && $::env(HLS_REOPEN) == "1"} {
    open_project $proj
    open_solution sol
    if {[lsearch $steps cosim] >= 0} { cosim_design -trace_level none }
    exit
}
open_project -reset $proj
set_top $top
foreach s $srcs { add_files $s -cflags $cflags }
foreach t $tbs { add_files -tb $t -cflags "$cflags $tbflags" }
set target vivado
if {[info exists ::env(HLS_FLOW_TARGET)] && $::env(HLS_FLOW_TARGET) != ""} {
    set target $::env(HLS_FLOW_TARGET)
}
open_solution -reset sol -flow_target $target
set_part $part
create_clock -period $period -name default
# The study's directives first: they may set `hls_reset` (control, the default, resets the
# control state; state adds static variables; all every register) before config_rtl reads it.
set hls_reset control
array set P {}
if {[info exists ::env(HLS_PARAMS_TCL)] && [file exists $::env(HLS_PARAMS_TCL)]} {
    source $::env(HLS_PARAMS_TCL)
}
if {[info exists ::env(HLS_DIRECTIVES)] && [file exists $::env(HLS_DIRECTIVES)]} {
    source $::env(HLS_DIRECTIVES)
}
set rtl_opts [list -reset $hls_reset -register_reset_num 0]
if {[info exists ::env(HLS_RESET_ASYNC)] && $::env(HLS_RESET_ASYNC) == "1"} {
    lappend rtl_opts -reset_async
}
if {[info exists ::env(HLS_MODULE_PREFIX)] && $::env(HLS_MODULE_PREFIX) != ""} {
    lappend rtl_opts -module_prefix $::env(HLS_MODULE_PREFIX)
}
config_rtl {*}$rtl_opts
if {[lsearch $steps csim]   >= 0} { csim_design }
if {[lsearch $steps csynth] >= 0} { csynth_design }
if {[lsearch $steps cosim]  >= 0} { cosim_design -trace_level none }
exit
