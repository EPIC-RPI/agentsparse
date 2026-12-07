# The physical picture of a platform link from its placed or routed checkpoint (asp fit
# calibrate): where the kernel sits, what is around it, congestion, fan-out, unrouted nets,
# the failing endpoints.
#   vivado -mode batch -source fit_link.tcl -tclargs <dcp> <outdir> <scope> <windows|->
# <scope>: a cell path (used as given); "auto:NAME,NAME" (the compute-unit instances the
# xclbin's metadata names: the first found as level0_i/ulp/NAME/inst or level0_i/ulp/NAME);
# "auto" (no names known: the one child of level0_i/ulp named *_1 that is no platform
# block). No scope found: AGENTSPARSE_FIT_LINK_NOSCOPE and phys_scope_candidates.txt.
set dcp     [lindex $argv 0]
set outdir  [lindex $argv 1]
set scope   [lindex $argv 2]
set windows [lindex $argv 3]
set here [file dirname [info script]]
source [file join $here fit_phys.tcl]
source [file join $here fit_scope.tcl]
file mkdir $outdir
open_checkpoint $dcp
set found [asp_kernel_scope $scope]
if {![llength $found]} {
    set fh [open $outdir/phys_scope_candidates.txt w]
    foreach c [asp_ulp_children] { puts $fh $c }
    close $fh
    puts "AGENTSPARSE_FIT_LINK_NOSCOPE $scope"
    exit 3
}
set scope [lindex $found 0]
set fh [open $outdir/phys_scope.txt w]; puts $fh $scope; close $fh
set fh [open $outdir/phys_scope_all.txt w]; foreach c $found { puts $fh $c }; close $fh
asp_phys $outdir $scope
if {$windows ne "-"} {
    if {[catch {asp_windows $outdir $scope $windows} err]} {
        puts "AGENTSPARSE_PHYS_FAILED windows: $err"
    } else { puts "AGENTSPARSE_PHYS windows" }
}
puts AGENTSPARSE_FIT_LINK_DONE
