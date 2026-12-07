# Which cell of a platform link is the kernel (fit_link.tcl). Only get_cells and
# get_property are used, so tests/test_fit_scope.py runs these procs in tclsh with stubs.

# Platform blocks below level0_i/ulp of the Alveo shells (never a kernel): the HBM
# subsystem, the memory subsystem, the shell's clocking and control, interconnect and
# register slices.
set ASP_PLATFORM_BLOCKS {hmss_* ii_level* memory_subsystem* ulp_ucs* ulp_cmp* axi_* regslice* xbar* slr* ss_* blp_*}

# The direct children of level0_i/ulp (full names), sorted.
proc asp_ulp_children {} {
    set out {}
    foreach c [get_cells -quiet -hierarchical -filter {PARENT == level0_i/ulp}] {
        lappend out [get_property NAME $c]
    }
    return [lsort -unique $out]
}

proc asp_platform_block {name} {
    global ASP_PLATFORM_BLOCKS
    set leaf [lindex [split $name /] end]
    foreach pat $ASP_PLATFORM_BLOCKS {
        if {[string match $pat $leaf]} { return 1 }
    }
    return 0
}

# The cell of one compute-unit instance: level0_i/ulp/NAME/inst, else level0_i/ulp/NAME.
proc asp_cu_cell {name} {
    foreach c [list level0_i/ulp/$name/inst level0_i/ulp/$name] {
        set cell [get_cells -quiet $c]
        if {[llength $cell]} { return [get_property NAME [lindex $cell 0]] }
    }
    return ""
}

# The scope cells for the fit_link.tcl argument (see there), first the one to read; empty
# when nothing matches (a named instance absent, an explicit path absent, or no guess).
proc asp_kernel_scope {arg} {
    if {[string match "auto:*" $arg]} {
        set found {}
        foreach n [split [string range $arg 5 end] ,] {
            if {$n eq ""} { continue }
            set c [asp_cu_cell $n]
            if {$c ne "" && [lsearch -exact $found $c] < 0} { lappend found $c }
        }
        return $found
    }
    if {$arg eq "auto"} {
        set found {}
        foreach c [asp_ulp_children] {
            if {![string match *_1 $c] || [asp_platform_block $c]} { continue }
            set cell [asp_cu_cell [lindex [split $c /] end]]
            if {$cell ne ""} { lappend found $cell }
        }
        return $found
    }
    set cell [get_cells -quiet $arg]
    if {[llength $cell]} { return [list [get_property NAME [lindex $cell 0]]] }
    return {}
}
