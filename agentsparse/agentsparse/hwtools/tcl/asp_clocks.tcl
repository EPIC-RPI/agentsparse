# Clock coverage of a design (sourced by vivado_ooc.tcl and fit_ooc.tcl): which clocks are
# defined, and how many register clock pins no defined clock reaches. The flow writes one
# create_clock on the clock port; registers clocked from another port, or from a clock
# made in logic (a register's output), are reached by no clock and Vivado times none of
# their paths, so WNS and WHS alone read "met" with them untimed. Clock pins tied to a
# constant or left unconnected (a DSP or block RAM port with no register behind it) are
# not counted. agentsparse.hwtools.vivado (parse_clock_facts, parse_check_timing,
# clock_coverage) reads what this writes: Vivado's check_timing decides when present, these
# facts name the pins and decide only without it.
#
# <outdir>/<stage>_clocks.txt, one fact per line, tab-separated:
#   clock <name> <period_ns> <source pins, comma-separated>
#   register_clock_pins <n>        clock pins of every register and latch, connected and
#                                  not tied to a constant
#   tied_clock_pins <n>            those left out: tied to a constant or unconnected
#   unclocked_clock_pins <n>       those counted that no defined clock reaches
#   unclocked_pin <pin> <startpoints of its clock net, comma-separated>   (the first 20)
#   error <message>                a fact that could not be computed
# <outdir>/<stage>_check_timing.rpt: Vivado's own check_timing -verbose (no_clock,
# unconstrained_internal_endpoints, multiple_clock, ...).
# Log lines: "AGENTSPARSE_NO_CHECK_TIMING <stage>: <error>" when check_timing failed (the
# callers print "AGENTSPARSE_NO_CLOCK_FACTS <stage>: <error>" when the proc failed), and
# "AGENTSPARSE_CLOCK_FACTS_DONE <stage>" when it finished: a run stopped before that line
# has its clock check unfinished; "AGENTSPARSE_CLOCK_FACTS_TIME <stage> <s>" before it.
#
# Cost (2026-11-25): the first version compared pins in Tcl (a dict key per register clock
# pin, twice, and per input pin of the constant nets), and each such use of a Vivado object
# makes Vivado build its hierarchical name: on a 43k flip-flop HLS module (deep names) it had
# not finished after 23 min; on a flat synthetic one of that size it took 74 s. Now the
# counts come from Vivado's own collection queries and no name is built: the register clock
# pins, those unconnected, and those any defined clock reaches (all_registers -clock with
# every clock at once: one union), less the unconnected ones among them. Unclocked = live -
# reached holds when every reached pin is live; Vivado may return a tied clock pin of a
# cell another of whose clock pins a clock reaches (assumed, not measured: a block RAM with
# a tied port B), so when some pin is tied the count is a set difference by name, and a
# count that comes out negative is an error line, not a pass. Names are built only for
# at most $ASP_CLOCK_NAME_MAX register clock pins, and only when needed:
#   - a register clock pin on a constant net (only the clock pins of those nets are taken:
#     the nets reach every tied input, 189k pins on a 512-DSP module), matched by name; rare
#     (Vivado 2023.2 leaves a register with a constant clock out of all_registers). Above the
#     bound they are not matched and count as live (unclocked: the safe side), with a
#     "tied_unmatched <n>" line;
#   - some pin unclocked: the first 20 are named. Above the bound an
#     "unclocked_unnamed <reason>" line says so, and check_timing's report names them.
set ASP_CLOCK_NAME_MAX 20000

# The NAME of every object of a collection, in one call (an empty list for none, a list of
# one for one: get_property returns a bare value then, which a space would split).
proc asp_names {objs} {
    set n [llength $objs]
    if {$n == 0} { return {} }
    if {$n == 1} { return [list [get_property NAME $objs]] }
    return [get_property NAME $objs]
}

proc asp_clock_facts {outdir stage} {
    set t0 [clock milliseconds]
    set f [open $outdir/${stage}_clocks.txt w]
    set clocks [get_clocks -quiet]
    foreach c $clocks {
        set src [join [get_property -quiet SOURCE_PINS $c] ","]
        puts $f "clock\t[get_property NAME $c]\t[get_property PERIOD $c]\t$src"
    }
    if {[catch {
        set all [all_registers -clock_pins]
        set n_all [llength $all]
        set small [expr {$n_all <= $::ASP_CLOCK_NAME_MAX}]
        # a clock pin tied to a constant or unconnected has no register behind it to time
        set unconnected [filter -quiet $all {IS_CONNECTED == 0}]
        set n_tied [llength $unconnected]
        set tied [dict create]
        set const [filter -quiet [get_nets -quiet -of_objects $all] {TYPE == GROUND || TYPE == POWER || TYPE == GND || TYPE == VCC}]
        if {[llength $const]} {
            if {[catch {get_pins -leaf -of_objects $const -filter {DIRECTION == IN && IS_CLOCK == 1}} on_const]} {
                set on_const [get_pins -quiet -leaf -of_objects $const -filter {DIRECTION == IN}]
            }
            if {$small} {
                set cand [dict create]
                foreach n [asp_names $on_const] { dict set cand $n 1 }
                foreach n [asp_names $unconnected] { dict unset cand $n }
                set all_names [asp_names $all]
                foreach n $all_names { if {[dict exists $cand $n]} { dict set tied $n 1 } }
                incr n_tied [dict size $tied]
            } else {
                puts $f "tied_unmatched\t[llength $on_const]"
            }
        }
        set n_live [expr {$n_all - $n_tied}]
        # no clock defined: none reached (all_registers -clock takes no empty list)
        set reached {}
        if {[llength $clocks]} { set reached [all_registers -quiet -clock $clocks -clock_pins] }
        # a reached pin must be a live one: a clock that reaches one clock pin of a cell
        # may return its other, tied or unconnected, clock pins too (a block RAM with a
        # tied port B), which must not cancel an unclocked register. Unconnected ones are
        # taken out by a filter; when some pin is tied and the design is within the name
        # bound, the count is a set difference by name.
        set n_reached [expr {[llength $reached] - [llength [filter -quiet $reached {IS_CONNECTED == 0}]]}]
        set n_missing [expr {$n_live - $n_reached}]
        set missing {}
        set by_name 0
        if {$small && ($n_tied > 0 || $n_missing > 0)} {
            set skip $tied
            foreach n [asp_names $unconnected] { dict set skip $n 1 }
            if {![info exists all_names]} { set all_names [asp_names $all] }
            set live_names {}
            foreach n $all_names { if {![dict exists $skip $n]} { lappend live_names $n } }
            foreach n [asp_names $reached] { dict set skip $n 1 }
            foreach n $live_names { if {![dict exists $skip $n]} { lappend missing $n } }
            set n_missing [llength $missing]
            set by_name 1
        }
        puts $f "register_clock_pins\t$n_live"
        puts $f "tied_clock_pins\t$n_tied"
        if {$n_missing < 0} {
            # more pins reached than live ones: some reached pin is not live and was not
            # matched (above the name bound); no count is written, so the check fails
            # unless check_timing decides
            puts $f "error\t[llength $reached] register clock pins reached by a clock but only $n_live live ones: the unclocked count cannot be read by counts (above the $::ASP_CLOCK_NAME_MAX named); check_timing decides"
        } else {
            puts $f "unclocked_clock_pins\t$n_missing"
        }
        if {$n_missing > 0 && !$by_name} {
            puts $f "unclocked_unnamed\t$n_all register clock pins, above the $::ASP_CLOCK_NAME_MAX named: check_timing's report names them"
        }
        foreach p [lrange $missing 0 19] {
            set from {}
            catch {
                set from [asp_names [all_fanin -quiet -flat -startpoints_only [get_pins $p]]]
            }
            puts $f "unclocked_pin\t$p\t[join $from ,]"
        }
    } err]} { puts $f "error\t[string map {"\n" " "} $err]" }
    close $f
    if {[catch {check_timing -verbose -file $outdir/${stage}_check_timing.rpt} err]} {
        puts "AGENTSPARSE_NO_CHECK_TIMING $stage: [string map {"\n" " "} $err]"
    }
    puts "AGENTSPARSE_CLOCK_FACTS_TIME $stage [expr {([clock milliseconds] - $t0) / 1000.0}]"
    puts "AGENTSPARSE_CLOCK_FACTS_DONE $stage"
}
