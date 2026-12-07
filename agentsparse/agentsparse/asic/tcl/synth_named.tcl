# ORFS synthesis (scripts/synth.tcl, unchanged) with the flip-flops named after the
# registers they implement: just before flip-flop mapping, every generic flop cell is
# renamed after the wire it drives, so the netlist keeps "cnt_q[3]_reg" where ORFS alone
# leaves "_965_" (its opt_clean -purge and ABC drop every internal name). Only names
# change; the mapping is ORFS's. Used as SYNTH_SCRIPT by agentsparse.asic.orfs.
yosys -import
rename dfflibmap _asp_orfs_dfflibmap
proc dfflibmap {args} {
  yosys rename -wire -suffix _reg {t:$_*DFF*}
  _asp_orfs_dfflibmap {*}$args
}
source $::env(SCRIPTS_DIR)/synth.tcl
