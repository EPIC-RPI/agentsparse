# Link-time hook (a project note): after placement, replicate the driver of every kernel net with more
# than ASP_CE_MIN clock-enable loads, LUT-driven (HLS stall-pipeline / FSM enables) or
# register-driven alike. Logic-equivalent replication only: no RTL change.
# v++: --vivado.prop run.impl_1.STEPS.PHYS_OPT_DESIGN.TCL.PRE=<this file>
#      (with run.impl_1.STEPS.PHYS_OPT_DESIGN.IS_ENABLED=true)
# Set k to the kernel's cell before sourcing, or let the default stand.
if {![info exists k]} { set k level0_i/ulp/dk_top_1/inst }
if {![info exists ASP_CE_MIN]} { set ASP_CE_MIN 1500 }
set hot {}
foreach n [get_nets -quiet -hier -top_net_of_hierarchical_group \
             -filter "TYPE == SIGNAL && FLAT_PIN_COUNT > $ASP_CE_MIN && NAME =~ $k/*"] {
  set drv [get_pins -quiet -leaf -of_objects $n -filter {DIRECTION == OUT}]
  if {[llength $drv] != 1} continue
  set ref [get_property REF_NAME [get_cells -of_objects $drv]]
  if {[string match BUFG* $ref]} continue
  set ce [llength [get_pins -quiet -leaf -of_objects $n -filter {DIRECTION == IN && REF_PIN_NAME == CE}]]
  if {$ce > $ASP_CE_MIN} { lappend hot $n; puts "ASP_CE_REPL candidate $ce CE loads, driver $ref: $n" }
}
if {[llength $hot]} { phys_opt_design -force_replication_on_nets [get_nets $hot] }
puts "ASP_CE_REPL_DONE [llength $hot] nets"
