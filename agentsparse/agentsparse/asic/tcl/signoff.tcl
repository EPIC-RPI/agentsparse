# Sign-off analysis of one ORFS result at one corner: post-route (routed database and
# extracted parasitics) or pre-layout (the synthesized netlist, ideal clock, no wires).
#
# Driven by agentsparse.asic.run; every input comes from the environment:
#   ASP_MODE       "post" (default) or "pre"
#   ASP_ODB        post: routed (filled) database, 6_1_fill.odb
#   ASP_SPEF       post: extracted parasitics, 6_final.spef
#   ASP_LEFS       pre: technology, cell and macro LEFs (space separated)
#   ASP_NETLIST    pre: 1_synth.v;  ASP_TOP: its top module
#   ASP_SDC        the constraints of that stage
#   ASP_LIBS       liberty files of the corner (space separated; macros included)
#   ASP_ACTIVITY   optional Tcl file of set_power_activity commands (from a VCD/SAIF)
#   ASP_FILL_RE    regexp of master names that are not logic (fill, tap, decap)
# Every number is printed as one "ASP <key> <value>" line so the Python side parses
# exactly what it asked for; the human-readable reports follow.

set mode post
if {[info exists ::env(ASP_MODE)]} { set mode $::env(ASP_MODE) }
foreach lib $::env(ASP_LIBS) {
  read_liberty $lib
}
if {$mode eq "pre"} {
  foreach lef $::env(ASP_LEFS) { read_lef $lef }
  read_verilog $::env(ASP_NETLIST)
  link_design $::env(ASP_TOP)
  read_sdc $::env(ASP_SDC)
} else {
  read_db $::env(ASP_ODB)
  read_sdc $::env(ASP_SDC)
  set_propagated_clock [all_clocks]
  read_spef $::env(ASP_SPEF)
}

set block [ord::get_db_block]
set dbu [$block getDbUnitsPerMicron]
set fill_re $::env(ASP_FILL_RE)
set logic_area 0.0
set macro_area 0.0
set seq_cells 0
set n_cells 0
set n_macros 0
set n_fill 0
set n_async 0
foreach inst [$block getInsts] {
  set master [$inst getMaster]
  set name [$master getName]
  set a [expr {double([$master getWidth]) * [$master getHeight] / ($dbu * $dbu)}]
  if {[$master isBlock]} {
    set macro_area [expr {$macro_area + $a}]
    incr n_macros
  } elseif {[regexp $fill_re $name]} {
    incr n_fill
  } else {
    set logic_area [expr {$logic_area + $a}]
    incr n_cells
    if {[regexp {^(DFF|DHL|DLL|SDF|ICG|ASYNC_DFF)} $name]} { incr seq_cells }
    if {[regexp {^ASYNC_DFF} $name]} { incr n_async }
  }
}
if {$mode eq "pre"} {
  set core_area 0.0
} else {
  set core [$block getCoreArea]
  set core_area [expr {double([$core dx]) * [$core dy] / ($dbu * $dbu)}]
}
puts "ASP area_logic_um2 $logic_area"
puts "ASP area_macro_um2 $macro_area"
puts "ASP core_area_um2 $core_area"
puts "ASP cells $n_cells"
puts "ASP seq_cells $seq_cells"
puts "ASP macros $n_macros"
puts "ASP fill_cells $n_fill"
puts "ASP async_flops $n_async"

set clk [lindex [all_clocks] 0]
puts "ASP period_ps [get_property $clk period]"

if {[info exists ::env(ASP_ACTIVITY)] && $::env(ASP_ACTIVITY) ne ""} {
  source $::env(ASP_ACTIVITY)
}

puts "ASP wns_ps [sta::worst_slack -max]"
puts "ASP whs_ps [sta::worst_slack -min]"
puts "ASP tns_ps [sta::total_negative_slack -max]"
puts "ASP ths_ps [sta::total_negative_slack -min]"

# report_power's rows (watts): total internal switching leakage total, then per group
set pw [sta::design_power [sta::cmd_corner]]
puts "ASP power_internal_w [lindex $pw 0]"
puts "ASP power_switching_w [lindex $pw 1]"
puts "ASP power_leak_w [lindex $pw 2]"
puts "ASP power_total_w [lindex $pw 3]"
# Macro power summed per instance: OpenSTA files a Liberty cell without is_macro_cell
# (FakeRAM's) under "Combinational", so the report's Macro group reads 0 (measured).
set macro_dyn 0.0
set macro_leak 0.0
foreach inst [$block getInsts] {
  if {[[$inst getMaster] isBlock]} {
    set ip [sta::instance_power [sta::find_instance [$inst getName]] [sta::cmd_corner]]
    set macro_dyn [expr {$macro_dyn + [lindex $ip 0] + [lindex $ip 1]}]
    set macro_leak [expr {$macro_leak + [lindex $ip 2]}]
  }
}
puts "ASP power_macro_dyn_w $macro_dyn"
puts "ASP power_macro_leak_w $macro_leak"

# Worst paths by endpoint group, so a report shows what limits the clock. Flip-flops are
# named after their registers (tcl/synth_named.tcl), so start and end points are readable.
set regs_d [all_registers -data_pins]
set regs_c [all_registers -clock_pins]
foreach {group from to} [list reg2reg $regs_c $regs_d in2reg [all_inputs] $regs_d \
                             reg2out $regs_c [all_outputs] in2out [all_inputs] [all_outputs]] {
  if {[llength $from] == 0 || [llength $to] == 0} { continue }
  puts "ASP_GROUP_BEGIN $group"
  report_checks -path_delay max -from $from -to $to -group_count 1 -format full -digits 2
  puts "ASP_GROUP_TOP $group"
  report_checks -path_delay max -from $from -to $to -group_count 5 -endpoint_count 1 \
      -format end -digits 2
  puts "ASP_GROUP_END $group"
}

# Asynchronous reset and set pins: recovery (max) and removal (min) checks, OpenSTA's
# path group **async_default**. Reported on their own lines and in their own block, never
# folded silently into the clock group's numbers (wns_ps/whs_ps are over all checks, so a
# recovery or removal violation also fails them). Guarded by the async-flop count: asked
# for an unknown group, find_timing_paths returns other paths instead.
if {$n_async > 0} {
  foreach {key delay} {recovery_ps max removal_ps min} {
    set ends [find_timing_paths -path_group {**async_default**} -path_delay $delay \
                  -group_count 1]
    if {[llength $ends] > 0} { puts "ASP $key [get_property [lindex $ends 0] slack]" }
  }
  puts "ASP_ASYNC_BEGIN"
  report_checks -path_group {**async_default**} -path_delay max -format full -digits 2
  report_checks -path_group {**async_default**} -path_delay min -format full -digits 2
  puts "ASP_ASYNC_END"
}

# The clock group's worst setup then hold path (first and second endpoint of the block).
set clk_group [get_name $clk]
puts "ASP_REPORTS_BEGIN"
report_checks -path_group $clk_group -path_delay max -format full -digits 2
report_checks -path_group $clk_group -path_delay min -format full -digits 2
report_power -digits 6
puts "ASP_REPORTS_END"
