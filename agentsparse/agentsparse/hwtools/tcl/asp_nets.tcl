# asp synth's placement warnings (flow/fitwarn.py): the widest nets, and every address net
# of distributed RAM with more than `over` pins, each with how many distributed-RAM cells
# and flip-flop enables it drives (docs/fit.md, early warnings: in one calibration link that
# missed its clock the worst paths ran into a LUTRAM write address driving 774 loads, far
# from the widest nets).
set ASP_LUTRAM {REF_NAME =~ RAMD* || REF_NAME =~ RAMS* || REF_NAME =~ RAM32* || REF_NAME =~ RAM64* || REF_NAME =~ RAM128* || REF_NAME =~ RAM256* || REF_NAME =~ RAM512*}

proc asp_net_row {fh name} {
    global ASP_LUTRAM
    set net [get_nets $name]
    set fo [expr {[get_property FLAT_PIN_COUNT $net] - 1}]
    set pins [get_pins -quiet -leaf -of_objects $net -filter {DIRECTION == IN}]
    set lr [llength [filter -quiet [get_cells -quiet -of_objects $pins] $ASP_LUTRAM]]
    set ce [llength [filter -quiet $pins {REF_PIN_NAME == CE}]]
    set sr [llength [filter -quiet $pins {REF_PIN_NAME == R || REF_PIN_NAME == S || REF_PIN_NAME == CLR || REF_PIN_NAME == PRE}]]
    set drv [get_cells -quiet -of_objects [get_pins -quiet -leaf -of_objects $net -filter {DIRECTION == OUT}]]
    set dref [expr {[llength $drv] ? [get_property REF_NAME [lindex $drv 0]] : "-"}]
    puts $fh "$fo\t$dref\t$lr\t$ce\t$sr\t$name"
}

proc asp_wide_nets {outdir stage {limit 30} {over 200}} {
    global ASP_LUTRAM
    set fh [open $outdir/${stage}_fanout.tsv w]
    puts $fh "#fanout\tdriver\tlutram_loads\tce_loads\tsr_loads\tnet"
    set seen [dict create]
    if {[catch {
        set nets [get_nets -quiet -hierarchical -top_net_of_hierarchical_group \
                  -filter "TYPE == SIGNAL && FLAT_PIN_COUNT > $over"]
        set rows {}
        if {[llength $nets]} {
            foreach n $nets fo [get_property FLAT_PIN_COUNT $nets] { lappend rows [list [expr {$fo - 1}] $n] }
        }
        foreach r [lrange [lsort -integer -decreasing -index 0 $rows] 0 [expr {$limit - 1}]] {
            dict set seen [lindex $r 1] 1
            asp_net_row $fh [lindex $r 1]
        }
    } err]} { puts "asp_wide_nets: widest nets: $err" }
    if {[catch {
        set mem [get_cells -quiet -hierarchical -filter "IS_PRIMITIVE && ($ASP_LUTRAM)"]
        if {[llength $mem]} {
            set adr [get_pins -quiet -of_objects $mem -filter {DIRECTION == IN && (REF_PIN_NAME =~ ADDR* || REF_PIN_NAME =~ RADR* || REF_PIN_NAME =~ WADR* || REF_PIN_NAME =~ DPRA* || REF_PIN_NAME =~ A?)}]
            # the net segments at the RAM cells (named after the cells they reach)
            set wide [filter -quiet [get_nets -quiet -of_objects $adr] "FLAT_PIN_COUNT > $over"]
            # one row per flat net: segments of one net share its driver pin
            set drivers [dict create]
            foreach n [lsort -unique $wide] {
                if {[dict exists $seen $n]} { continue }
                set d [get_pins -quiet -leaf -of_objects [get_nets $n] -filter {DIRECTION == OUT}]
                if {[dict exists $drivers $d]} { continue }
                dict set drivers $d 1
                dict set seen $n 1
                asp_net_row $fh $n
            }
        }
    } err]} { puts "asp_wide_nets: distributed-RAM addresses: $err" }
    close $fh
}
