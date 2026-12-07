# Physical reports of one cell scope of a placed or routed design: where its cells sit
# (per clock region, beside everything else placed there and the sites the region has),
# the pblocks, congestion, complexity, high fan-out nets, route status, the nets left
# unrouted and the failing setup paths (endpoint, slack, SLRs, delays). Sourced by
# fit_link.tcl (a platform link's checkpoint, scope = the kernel instance) and
# fit_ooc.tcl (asp fit's own run, scope = the top). Parsed by agentsparse.flow.fit;
# every section is caught so one failing report leaves the rest.

# Cell class of a primitive from its REF_NAME.
proc asp_class {ref} {
    if {[regexp {^LUT[1-6]} $ref]} { return lut }
    if {[regexp {^FD[CPRSE]} $ref]} { return ff }
    if {[regexp {^SRL} $ref]} { return srl }
    if {[regexp {^RAM(D|S|32|64|128|256|512)} $ref]} { return lutram }
    if {[regexp {^CARRY} $ref]} { return carry }
    if {[regexp {^RAMB} $ref]} { return bram }
    if {[regexp {^DSP} $ref]} { return dsp }
    if {[regexp {^URAM} $ref]} { return uram }
    if {[regexp {^MUXF} $ref]} { return muxf }
    return other
}

# The class filters (REF_NAME) Vivado applies itself: a Tcl loop over a platform's million
# cells takes many minutes, a filter per clock region seconds.
set ASP_CLASSES {
    lut    {REF_NAME =~ LUT*}
    ff     {REF_NAME =~ FD*}
    srl    {REF_NAME =~ SRL*}
    lutram {REF_NAME =~ RAMD* || REF_NAME =~ RAMS* || REF_NAME =~ RAM32* || REF_NAME =~ RAM64* || REF_NAME =~ RAM128* || REF_NAME =~ RAM256* || REF_NAME =~ RAM512*}
    carry  {REF_NAME =~ CARRY*}
    bram   {REF_NAME =~ RAMB*}
    dsp    {REF_NAME =~ DSP*}
    uram   {REF_NAME =~ URAM*}
    muxf   {REF_NAME =~ MUXF*}
}

# regions.tsv: per clock region and class, the scope's placed cells and everyone else's,
# with the region's site counts (SLICEL, SLICEM, RAMB36, DSP48E2, URAM288) and how many
# of its slice sites the reconfigurable (dynamic) region holds when there is one.
# other_sites.tsv: per site, what everyone else holds in the clock regions the scope
# occupies (asp fit prohibits those sites, so its own run leaves the kernel what the link
# did).
proc asp_regions {outdir scope} {
    global ASP_CLASSES
    set fh [open $outdir/phys_regions.tsv w]
    puts $fh "#region\tslr\twho\tclass\tcount"
    set fo [open $outdir/phys_other_sites.tsv w]
    puts $fo "#site\tregion\tclass\tcount"
    set dyn [get_pblocks -quiet pblock_dynamic_region]
    foreach cr [get_clock_regions] {
        set slr [get_slrs -quiet -of_objects $cr]
        set sites [get_sites -quiet -of_objects $cr]
        foreach {t f} {SLICEL {SITE_TYPE == SLICEL} SLICEM {SITE_TYPE == SLICEM}
                       RAMB36 {SITE_TYPE =~ RAMB*36*} DSP48E2 {SITE_TYPE == DSP48E2}
                       URAM288 {SITE_TYPE == URAM288}} {
            set k [llength [filter -quiet $sites $f]]
            if {$k} { puts $fh "$cr\t$slr\tsites\t$t\t$k" }
        }
        set dyn_k 0
        if {[llength $dyn]} {
            set dyn_k [llength [get_sites -quiet -of_objects $dyn -filter "CLOCK_REGION == $cr && SITE_TYPE =~ SLICE*"]]
            puts $fh "$cr\t$slr\tsites\tdynamic_slices\t$dyn_k"
        }
        set cells [get_cells -quiet -of_objects $sites -filter {IS_PRIMITIVE}]
        if {![llength $cells]} { continue }
        if {$scope eq ""} {
            set mine $cells; set others {}
        } else {
            set mine [filter -quiet $cells "NAME =~ $scope/*"]
            set others [filter -quiet $cells "NAME !~ $scope/*"]
        }
        foreach {cls f} $ASP_CLASSES {
            foreach who {scope other} grp [list $mine $others] {
                set k [llength [filter -quiet $grp $f]]
                if {$k} { puts $fh "$cr\t$slr\t$who\t$cls\t$k" }
            }
        }
        set slice_f {REF_NAME =~ LUT* || REF_NAME =~ FD* || REF_NAME =~ SRL* || REF_NAME =~ CARRY* || REF_NAME =~ RAMD* || REF_NAME =~ RAMS*}
        puts $fh "$cr\t$slr\tsites\tslices_used\t[llength [get_sites -quiet -of_objects [filter -quiet $cells $slice_f]]]"
        # what is occupied, not how many cells: LUT positions (a LUT6_2 pair is one),
        # slices, RAM and DSP sites (a DSP48E2 is several primitives on one site)
        foreach who {scope other} grp [list $mine $others] {
            if {![llength $grp]} { continue }
            set luts [filter -quiet $grp {REF_NAME =~ LUT* || REF_NAME =~ SRL* || REF_NAME =~ RAMD* || REF_NAME =~ RAMS* || REF_NAME =~ RAM32* || REF_NAME =~ RAM64* || REF_NAME =~ RAM128* || REF_NAME =~ RAM256* || REF_NAME =~ RAM512*}]
            set pos [dict create]
            if {[llength $luts]} {
                foreach loc [get_property LOC $luts] bel [get_property BEL $luts] {
                    dict set pos "$loc/[string index [lindex [split $bel .] end] 0]" 1
                }
            }
            puts $fh "$cr\t$slr\t$who\tlut_bels\t[dict size $pos]"
            set sl [get_sites -quiet -of_objects [filter -quiet $grp {REF_NAME =~ LUT* || REF_NAME =~ FD* || REF_NAME =~ SRL* || REF_NAME =~ CARRY* || REF_NAME =~ RAMD* || REF_NAME =~ RAMS* || REF_NAME =~ RAM32* || REF_NAME =~ RAM64*}]]
            puts $fh "$cr\t$slr\t$who\tslices\t[llength $sl]"
            foreach {cls f} {bram_sites {REF_NAME =~ RAMB*} dsp_sites {REF_NAME =~ DSP*} uram_sites {REF_NAME =~ URAM*}} {
                set k [llength [get_sites -quiet -of_objects [filter -quiet $grp $f]]]
                if {$k} { puts $fh "$cr\t$slr\t$who\t$cls\t$k" }
            }
        }
        if {([llength $mine] || $dyn_k) && [llength $others]} {
            set occ [dict create]
            foreach {cls f} $ASP_CLASSES {
                set of [filter -quiet $others $f]
                if {![llength $of]} { continue }
                foreach loc [get_property LOC $of] { dict incr occ "$loc\t$cls" }
            }
            dict for {k v} $occ {
                lassign [split $k "\t"] loc cls
                puts $fo "$loc\t$cr\t$cls\t$v"
            }
        }
    }
    close $fo
    close $fh
}

# bbox.txt: the scope's slice bounding box (SLICE_X/Y) and its clock regions.
proc asp_bbox {outdir scope} {
    set fh [open $outdir/phys_bbox.txt w]
    set filt [expr {$scope eq "" ? {IS_PRIMITIVE} : "IS_PRIMITIVE && NAME =~ $scope/*"}]
    set locs [get_property LOC [get_cells -quiet -hierarchical -filter $filt]]
    set x0 99999; set y0 99999; set x1 -1; set y1 -1
    foreach l [lsort -unique $locs] {
        if {[regexp {^SLICE_X(\d+)Y(\d+)$} $l -> x y]} {
            if {$x < $x0} { set x0 $x }; if {$x > $x1} { set x1 $x }
            if {$y < $y0} { set y0 $y }; if {$y > $y1} { set y1 $y }
        }
    }
    puts $fh "slice_bbox SLICE_X${x0}Y${y0}:SLICE_X${x1}Y${y1}"
    close $fh
}

proc asp_pblocks {outdir} {
    set fh [open $outdir/phys_pblocks.tsv w]
    foreach pb [get_pblocks -quiet] {
        set parent [get_property -quiet PARENT $pb]
        set r [get_property -quiet GRID_RANGES $pb]
        puts $fh "$pb\t$parent\t[llength [get_cells -quiet -of_objects $pb]]\t$r"
    }
    close $fh
}

# The nets of the scope whose route is not complete (failed links) and route status.
proc asp_route {outdir scope} {
    report_route_status -file $outdir/phys_route_status.rpt
    set fh [open $outdir/phys_unrouted.txt w]
    set filt {TYPE == SIGNAL && (ROUTE_STATUS == CONFLICTS || ROUTE_STATUS == UNROUTED || ROUTE_STATUS == PARTIAL)}
    foreach net [get_nets -quiet -hierarchical -top_net_of_hierarchical_group -filter $filt] {
        puts $fh "[get_property ROUTE_STATUS $net]\t[get_property FLAT_PIN_COUNT $net]\t$net"
    }
    close $fh
}

# fanout.tsv: the scope's nets with the largest fan-out, with the clock regions and SLRs
# their pins span (a net that reaches across the region is a routing load wherever its
# driver sits).
proc asp_fanout {outdir scope limit} {
    set fh [open $outdir/phys_fanout.tsv w]
    puts $fh "#fanout\tregions\tslrs\tdriver\tnet"
    set filt {TYPE == SIGNAL && FLAT_PIN_COUNT > 129}
    set nets [get_nets -quiet -hierarchical -top_net_of_hierarchical_group -filter $filt]
    set rows {}
    if {![llength $nets]} { close $fh; return }
    foreach net $nets fo [get_property FLAT_PIN_COUNT $nets] {
        if {$scope ne "" && ![string match "$scope/*" $net]} { continue }
        lappend rows [list [expr {$fo - 1}] $net]
    }
    set rows [lsort -integer -decreasing -index 0 $rows]
    foreach r [lrange $rows 0 [expr {$limit - 1}]] {
        lassign $r fo net
        set n [get_nets $net]
        set pins [get_pins -quiet -leaf -of_objects $n]
        set sites [get_sites -quiet -of_objects [get_cells -quiet -of_objects $pins]]
        set crs [llength [lsort -unique [get_clock_regions -quiet -of_objects $sites]]]
        set slrs [llength [lsort -unique [get_slrs -quiet -of_objects $sites]]]
        set drv [get_cells -quiet -of_objects [get_pins -quiet -leaf -of_objects $n -filter {DIRECTION == OUT}]]
        set dref [expr {[llength $drv] ? [get_property REF_NAME [lindex $drv 0]] : "-"}]
        puts $fh "$fo\t$crs\t$slrs\t$dref\t$net"
    }
    close $fh
}

# failing.tsv: the failing setup paths of the design, worst first (one per endpoint,
# -nworst 1; at most $limit), one row each: slack, path group, logic levels, logic and
# net delay of the data path, the SLRs of its start and end cells, and the endpoint pin
# (asp fit groups them by the instance holding the endpoint, a few levels below the
# scope). A port endpoint has no SLR ("-").
proc asp_slr_of {pin} {
    if {[catch {get_slrs -quiet -of_objects [get_cells -quiet -of_objects [get_pins -quiet $pin]]} s]} { return - }
    if {![llength $s]} { return - }
    return [lindex $s 0]
}

proc asp_failing {outdir {limit 20000}} {
    set fh [open $outdir/phys_failing.tsv w]
    puts $fh "#slack\tgroup\tlevels\tlogic_ns\tnet_ns\tstart_slr\tend_slr\tendpoint"
    set paths [get_timing_paths -quiet -setup -sort_by slack -max_paths $limit -nworst 1 -slack_lesser_than 0]
    if {[llength $paths]} {
        foreach p $paths s [get_property SLACK $paths] g [get_property GROUP $paths] \
                lv [get_property LOGIC_LEVELS $paths] ld [get_property DATAPATH_LOGIC_DELAY $paths] \
                nd [get_property DATAPATH_NET_DELAY $paths] \
                sp [get_property STARTPOINT_PIN $paths] ep [get_property ENDPOINT_PIN $paths] {
            puts $fh "$s\t$g\t$lv\t$ld\t$nd\t[asp_slr_of $sp]\t[asp_slr_of $ep]\t$ep"
        }
    }
    puts $fh "#read [llength $paths] limit $limit"
    close $fh
}

proc asp_phys {outdir scope {fanout_limit 40}} {
    file mkdir $outdir
    foreach {name body} {
        regions {asp_regions $outdir $scope}
        bbox {asp_bbox $outdir $scope}
        pblocks {asp_pblocks $outdir}
        congestion {report_design_analysis -congestion -file $outdir/phys_congestion.rpt}
        complexity {
            # whole design only: with -cells on a platform link's kernel Vivado reports
            # "cells satisfying given conditions are not present" (2023.2)
            if {$scope eq ""} {
                report_design_analysis -complexity -hierarchical_depth 3 -file $outdir/phys_complexity.rpt
            }
        }
        route {asp_route $outdir $scope}
        fanout {asp_fanout $outdir $scope $fanout_limit}
        failing {asp_failing $outdir}
        utilization {
            if {$scope eq ""} {
                report_utilization -hierarchical -hierarchical_depth 6 -file $outdir/phys_utilization_hier.rpt
            } else {
                report_utilization -cells [get_cells $scope] -hierarchical -hierarchical_depth 6 -file $outdir/phys_utilization_hier.rpt
            }
        }
    } {
        set t0 [clock seconds]
        if {[catch $body err]} {
            puts "AGENTSPARSE_PHYS_FAILED $name: [string map {"\n" " "} $err]"
        } else {
            puts "AGENTSPARSE_PHYS $name [expr {[clock seconds] - $t0}] s"
        }
    }
}

# windows.tsv: the cells placed in congestion windows (INT tile coordinates, as the router
# names them: "x0,y0,x1,y1;..."), grouped two levels below the scope ("u_unit2/u_vacc";
# "(other)" outside it), with each window's slice site count.
proc asp_windows {outdir scope windows} {
    set fh [open $outdir/phys_windows.tsv w]
    puts $fh "#window\tgroup\tclass\tcount"
    set tiles [get_tiles -quiet -filter {TYPE =~ CLE*}]
    set xy {}
    foreach t $tiles {
        if {[regexp {_X(\d+)Y(\d+)$} $t -> x y]} { lappend xy [list $t $x $y] }
    }
    set w 0
    foreach win [split $windows ";"] {
        lassign [split $win ","] x0 y0 x1 y1
        set sel {}
        foreach r $xy {
            lassign $r t x y
            if {$x >= $x0 && $x <= $x1 && $y >= $y0 && $y <= $y1} { lappend sel $t }
        }
        set sites [get_sites -quiet -of_objects [get_tiles -quiet $sel] -filter {SITE_TYPE =~ SLICE*}]
        puts $fh "$w\t(sites)\tslices\t[llength $sites]"
        set cells [get_cells -quiet -of_objects $sites -filter {IS_PRIMITIVE}]
        set h [dict create]
        set n [string length "$scope/"]
        foreach c $cells ref [get_property REF_NAME $cells] {
            if {$scope eq "" || [string equal -length $n "$scope/" $c]} {
                set rest [expr {$scope eq "" ? $c : [string range $c $n end]}]
                set parts [split $rest "/"]
                set g [join [lrange $parts 0 [expr {min(1, [llength $parts] - 2)}]] "/"]
                if {$g eq ""} { set g "(top)" }
            } else { set g "(other)" }
            dict incr h "$g\t[asp_class $ref]"
        }
        dict for {k v} $h { puts $fh "$w\t$k\t$v" }
        incr w
    }
    close $fh
}
