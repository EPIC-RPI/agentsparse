# A stand-in for the Vivado commands asp_clocks.tcl uses (tests/test_clock_facts_tcl.py).
# A design is a few dicts of names; every query returns *fresh handles* ("h<n>"), as a
# Vivado collection returns objects: their names come only from get_property NAME. Tcl code
# that compares objects as strings (dict keys, lsearch) instead of their names sees two
# queries of the same pin as different pins here; in Vivado it gets the right answer but
# builds every object's name one at a time, which is what did not finish on 43k
# flip-flops. ::names counts the pin names built (get_property NAME on pins): the cost
# that grows with the design, printed as "MOCK_PIN_NAMES <n>".
#
# argv: <outdir> <stage> <design: small | big> <N flip-flops of big> <asp_clocks.tcl>

set ::next 0
set ::obj [dict create]      ;# handle -> {kind name}
set ::names 0

proc h {kind name} {
    set id "h[incr ::next]"
    dict set ::obj $id [list $kind $name]
    return $id
}
proc hs {kind names} { set out {}; foreach n $names { lappend out [h $kind $n] }; return $out }
proc nm {id} { lindex [dict get $::obj $id] 1 }

# design: pin -> {net dir isclock connected}, net -> type, clock -> {period src pins}
set ::pins [dict create]
set ::nets [dict create]
set ::clocks [dict create]
proc pin {name net {dir IN} {isclock 1} {connected 1}} {
    dict set ::pins $name [list $net $dir $isclock $connected]
}

lassign $argv outdir stage design count script bound
if {$design eq "small"} {
    dict set ::nets clk SIGNAL; dict set ::nets clk2 SIGNAL; dict set ::nets <const0> GND
    dict set ::nets d0 SIGNAL
    pin a_reg/C clk; pin b_reg/C clk
    pin c_reg/C clk2; pin d_reg/C clk2                 ;# a second clock, not constrained
    pin dsp/CLK <const0>                               ;# a DSP clock pin tied low
    pin ram/CLKB {} IN 1 0                             ;# an unconnected block RAM port
    pin dsp/A0 <const0> IN 0                           ;# a tied data input: not a clock pin
    pin a_reg/D d0 IN 0
    set ::regpins {a_reg/C b_reg/C c_reg/C d_reg/C dsp/CLK ram/CLKB}
    dict set ::clocks clk [list 3.333 clk {a_reg/C b_reg/C}]
    set ::fanin [dict create c_reg/C clk2 d_reg/C clk2]
} elseif {$design in {ramtied ramunconn noclock ghost}} {
    # ramtied: a block RAM whose port B clock is tied low, and a clock that reaches port A
    # returns both its clock pins; ramunconn: port B unconnected instead; c_reg on an
    # undefined clk2 in both (the unclocked register a reached tied pin must not cancel).
    # noclock: registers and no clock defined. ghost: a reached pin that is no register
    # clock pin at all (the count guard; not a Vivado case)
    dict set ::nets clk SIGNAL; dict set ::nets clk2 SIGNAL; dict set ::nets <const0> GND
    pin a_reg/C clk; pin c_reg/C clk2; pin ram/CLKA clk
    if {$design eq "ramunconn"} { pin ram/CLKB {} IN 1 0 } else { pin ram/CLKB <const0> }
    set ::regpins {a_reg/C ram/CLKA ram/CLKB c_reg/C}
    set ::fanin [dict create c_reg/C clk2 a_reg/C clk ram/CLKA clk]
    switch $design {
        noclock { }
        ghost   { foreach g {g1/C g2/C g3/C} { pin $g clk }
                  dict set ::clocks clk [list 3.333 clk {a_reg/C ram/CLKA g1/C g2/C g3/C}] }
        default { dict set ::clocks clk [list 3.333 clk {a_reg/C ram/CLKA ram/CLKB}] }
    }
} else {
    # big: count flip-flops on clk; bigfail: the last 3 of them on an unconstrained clk2;
    # bigtied: one more on a constant net
    dict set ::nets clk SIGNAL; dict set ::nets clk2 SIGNAL; dict set ::nets <const0> GND
    set ::regpins {}
    set clocked {}
    for {set i 0} {$i < $count} {incr i} {
        set net [expr {$design eq "bigfail" && $i >= $count - 3 ? "clk2" : "clk"}]
        pin r$i/C $net; lappend ::regpins r$i/C
        if {$net eq "clk"} { lappend clocked r$i/C }
        pin r$i/R <const0> IN 0
    }
    if {$design eq "bigtied"} { pin t0/C <const0>; lappend ::regpins t0/C }
    for {set i 0} {$i < 512} {incr i} { pin dsp$i/CEP <const0> IN 0 }  ;# tied data inputs
    dict set ::clocks clk [list 3.333 clk $clocked]
    set ::fanin [dict create]
    for {set i [expr {$count - 3}]} {$i < $count} {incr i} { dict set ::fanin r$i/C clk2 }
}

proc strip {args} { lsearch -all -inline -not -glob $args -* }
proc get_clocks {args} { hs clock [dict keys $::clocks] }
proc all_registers {args} {
    set i [lsearch $args -clock]
    if {$i < 0} { return [hs pin $::regpins] }
    if {![llength [lindex $args [expr {$i + 1}]]]} {
        error "ERROR: \[Vivado 12-xxxx\] all_registers -clock: no clock given"
    }
    set pins {}
    foreach h [lindex $args [expr {$i + 1}]] {  ;# one clock or several: the union
        foreach q [lindex [dict get $::clocks [nm $h]] 2] { dict set pins $q 1 }
    }
    hs pin [dict keys $pins]
}
proc get_property {args} {
    set a [strip {*}$args]
    lassign $a prop objs
    set out {}
    foreach o $objs {
        lassign [dict get $::obj $o] kind name
        switch $prop {
            NAME { lappend out $name; if {$kind eq "pin"} { incr ::names } }
            PERIOD { lappend out [lindex [dict get $::clocks $name] 0] }
            SOURCE_PINS { lappend out [lindex [dict get $::clocks $name] 1] }
        }
    }
    if {[llength $objs] == 1} { return [lindex $out 0] }
    return $out
}
proc pinprop {name p} {
    lassign [dict get $::pins $name] net dir isclock connected
    switch $p { IS_CONNECTED { return $connected } DIRECTION { return $dir }
                IS_CLOCK { return $isclock } }
}
proc filter {args} {
    lassign [strip {*}$args] objs expr
    set out {}
    foreach o $objs {
        lassign [dict get $::obj $o] kind name
        if {$kind eq "net"} {
            set t [dict get $::nets $name]
            set ok [expr {$t in {GND VCC GROUND POWER}}]
        } elseif {[string match "*IS_CONNECTED == 0*" $expr]} {
            set ok [expr {[pinprop $name IS_CONNECTED] == 0}]
        } else {
            error "mock filter: no pin expression $expr"
        }
        if {$ok} { lappend out $o }
    }
    return $out
}
proc get_nets {args} {
    set objs [lindex $args end]
    set names {}
    foreach o $objs {
        set n [lindex [dict get $::pins [nm $o]] 0]
        if {$n ne "" && $n ni $names} { lappend names $n }
    }
    hs net $names
}
proc get_pins {args} {
    set i [lsearch $args -of_objects]
    if {$i < 0} {
        return [hs pin [list [lindex $args end]]]
    }
    set nets {}
    foreach o [lindex $args [expr {$i + 1}]] { lappend nets [nm $o] }
    set clockonly [expr {[string match "*IS_CLOCK*" [lindex $args end]]}]
    set out {}
    dict for {p v} $::pins {
        lassign $v net dir isclock
        if {$net in $nets && $dir eq "IN" && (!$clockonly || $isclock)} { lappend out $p }
    }
    hs pin $out
}
proc all_fanin {args} {
    set p [nm [lindex $args end]]
    hs pin [list [dict get $::fanin $p]]
}
proc check_timing {args} {
    set f [open [lindex $args end] w]; puts $f "mock"; close $f
}

source $script
if {$bound ne ""} { set ::ASP_CLOCK_NAME_MAX $bound }
asp_clock_facts $outdir $stage
puts "MOCK_PIN_NAMES $::names"
