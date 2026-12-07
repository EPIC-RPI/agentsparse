# The platform model of a (board, shell) and the routed area of each task of a kernel,
# from any routed checkpoint of a Vitis link on that platform (asp floorplan calibrate).
#   vivado -mode batch -source floorplan_calibrate.tcl -tclargs <dcp> <outdir> <scope> <regions> <shell>
# <scope>: as fit_link.tcl's (a cell path, "auto:NAME,NAME" or "auto"); "-" reads the
# platform only. <regions>: a glob over pblock names, the platform's dynamic regions
# (pblock_dynamic_SLR* on the Alveo shells).
# Writes into <outdir>:
#   floorplan_meta.tsv     part, scope cell
#   floorplan_pblocks.tsv  every pblock: name, parent, GRID_RANGES
#   floorplan_cr.tsv       per clock region: SLR, the region pblock that holds most of its
#                          slices, that pblock's sites there (slices, RAMB18 sites, URAM,
#                          DSP) and the cells placed on them, the kernel's and everyone
#                          else's (the platform's), by class
#   floorplan_tasks.rpt    report_utilization -hierarchical -hierarchical_depth 2 of the
#                          kernel cell (depth 1 stops at a reconfigurable wrapper inst/inst)
# LUTs are counted twice: as cells, and as LUT positions taken (plat_lut_pos, kern_lut_pos),
# which is what the capacity of 8 per slice counts.
# Sites are counted by name (SLICE_X*, RAMB18_X*, URAM288_X*, DSP48E2_X*): the SITE_TYPE of
# a block RAM site differs between its two halves. Cells by REF_NAME, with filters Vivado
# applies itself (a Tcl loop over a platform's million cells takes many minutes); a
# DSP48E2 is several primitives on one site, so DSPs are counted by the sites they take.
set dcp     [lindex $argv 0]
set outdir  [lindex $argv 1]
set scope   [lindex $argv 2]
set regions [lindex $argv 3]
set shell   [lindex $argv 4]
set here [file dirname [info script]]
source [file join $here fit_scope.tcl]
file mkdir $outdir
open_checkpoint $dcp

set K ""
if {$scope ne "-"} {
    set found [asp_kernel_scope $scope]
    if {![llength $found]} {
        set fh [open $outdir/floorplan_scope_candidates.txt w]
        foreach c [asp_ulp_children] { puts $fh $c }
        close $fh
        puts "AGENTSPARSE_FLOORPLAN_NOSCOPE $scope"
        exit 3
    }
    set K [lindex $found 0]
}

set fh [open $outdir/floorplan_meta.tsv w]
puts $fh "part\t[get_property PART [current_design]]"
puts $fh "scope\t$K"
puts $fh "dcp\t$dcp"
puts $fh "shell\t$shell"
close $fh

set fh [open $outdir/floorplan_pblocks.tsv w]
foreach pb [lsort [get_pblocks -quiet]] {
    puts $fh "$pb\t[get_property -quiet PARENT $pb]\t[get_property -quiet GRID_RANGES $pb]"
}
close $fh

set CLASSES {
    lut  {REF_NAME =~ LUT* || REF_NAME =~ SRL* || (REF_NAME =~ RAM* && REF_NAME !~ RAMB*)}
    ff   {REF_NAME =~ FD* || REF_NAME =~ LD*}
    b36  {REF_NAME =~ RAMB36* || REF_NAME =~ FIFO36*}
    b18  {REF_NAME =~ RAMB18* || REF_NAME =~ FIFO18*}
    uram {REF_NAME =~ URAM*}
}
set dyn [lsort [get_pblocks -quiet $regions]]
set pbsites [dict create]
foreach pb $dyn { dict set pbsites $pb [get_sites -quiet -of_objects $pb] }

set fh [open $outdir/floorplan_cr.tsv w]
puts $fh "#cr\tslr\tregion\tslices\tramb18\turam\tdsp\tplat_lut\tplat_ff\tplat_b36\tplat_b18\tplat_uram\tplat_dsp\tkern_lut\tkern_ff\tkern_b36\tkern_b18\tkern_uram\tkern_dsp\tplat_lut_pos\tkern_lut_pos"
foreach cr [lsort [get_clock_regions]] {
    set slr [get_slrs -quiet -of_objects $cr]
    set best "-"; set sites {}; set most 0
    foreach pb $dyn {
        set s [filter -quiet [dict get $pbsites $pb] "CLOCK_REGION == $cr"]
        set k [llength [filter -quiet $s {NAME =~ SLICE_X*}]]
        if {$k > $most} { set most $k; set best $pb; set sites $s }
    }
    set row [list $cr $slr $best $most \
                 [llength [filter -quiet $sites {NAME =~ RAMB18_X*}]] \
                 [llength [filter -quiet $sites {NAME =~ URAM288_X*}]] \
                 [llength [filter -quiet $sites {NAME =~ DSP48E2_X*}]]]
    set cells {}
    if {[llength $sites]} { set cells [get_cells -quiet -of_objects $sites -filter {IS_PRIMITIVE}] }
    if {$K eq ""} {
        set groups [list $cells {}]
    } else {
        set groups [list [filter -quiet $cells "NAME !~ $K/*"] [filter -quiet $cells "NAME =~ $K/*"]]
    }
    foreach grp $groups {
        foreach {cls f} $CLASSES { lappend row [llength [filter -quiet $grp $f]] }
        set dsp [filter -quiet $grp {REF_NAME =~ DSP*}]
        lappend row [expr {[llength $dsp] ? [llength [get_sites -quiet -of_objects $dsp]] : 0}]
    }
    # LUT positions taken (a site and its LUT letter: two LUT5s of one LUT6_2 are one), the
    # unit of the capacity (8 per slice); the cell counts above count such a pair twice
    foreach grp $groups {
        set luts [filter -quiet $grp [dict get $CLASSES lut]]
        set pos [dict create]
        if {[llength $luts]} {
            foreach loc [get_property LOC $luts] bel [get_property BEL $luts] {
                dict set pos "$loc/[string index [lindex [split $bel .] end] 0]" 1
            }
        }
        lappend row [dict size $pos]
    }
    puts $fh [join $row "\t"]
}
close $fh

if {$K ne ""} {
    if {[catch {report_utilization -hierarchical -hierarchical_depth 2 -cells [get_cells $K] -file $outdir/floorplan_tasks.rpt} err]} {
        puts "AGENTSPARSE_FLOORPLAN_FAILED tasks: $err"
    }
}
puts AGENTSPARSE_FLOORPLAN_CAL_DONE
