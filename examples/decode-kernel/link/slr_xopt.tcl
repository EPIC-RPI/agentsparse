# Pre-phys_opt hook for replace_1b.sh (a project note, lever 2): a phys_opt pass that moves the
# registers of SLR-crossing register-to-register paths into the Laguna TX/RX flops (the first
# link used none of them: 0 of 16,562 SLR0|1 SLLs). The link's own phys_opt (and its
# replication hook) runs after it.
phys_opt_design -slr_crossing_opt
puts "ASP_SLR_XOPT_DONE"
