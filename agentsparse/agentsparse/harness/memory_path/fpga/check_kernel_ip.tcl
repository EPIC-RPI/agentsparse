# check_kernel_ip.tcl: elaborate a packaged kernel IP the way the platform linker
# synthesises it, in minutes instead of 13 minutes into a v++ link.
#
#   vivado -mode batch -source check_kernel_ip.tcl -tclargs PART IP_REPO VLNV WORK_DIR
#
# IP_REPO is the directory holding the packaged component.xml (the .xo's ip_repo entry,
# unzipped); VLNV the core's vendor:library:name:version. The script does what the link's
# out-of-context run of the kernel does (in-memory project, the IP repository, one
# instance of the core, its synthesis target, synth_design -mode out_of_context), stopping
# after RTL elaboration (-rtl): every source, include and macro of the IP's synthesis file
# set is resolved exactly as there, but nothing is mapped. component.xml is checked too:
# every file either file set names (synthesis and simulation) is present in the IP at a
# path relative to its root, and so is every include root it records (a path outside the
# IP is not delivered with it; the link's synthesis ignores the roots, the check does not
# rely on them).
#
# Prints "check_kernel_ip: PASS" or "check_kernel_ip: FAIL <reason>" and exits 1 on a
# failure, including any ERROR raised during elaboration (missing include, undefined
# macro, unknown module).

if {$argc != 4} {
    puts "usage: check_kernel_ip.tcl PART IP_REPO VLNV WORK_DIR"
    exit 2
}
lassign $argv part ip_repo vlnv work_dir

proc fail {why} {
    puts "check_kernel_ip: FAIL $why"
    exit 1
}

file delete -force $work_dir
file mkdir $work_dir
cd $work_dir
create_project -in_memory -part $part
set_property target_language Verilog [current_project]
set_property ip_repo_paths [list $ip_repo] [current_project]
update_ip_catalog
if {[llength [get_ipdefs -quiet $vlnv]] == 0} {
    fail "the IP repository $ip_repo does not hold $vlnv"
}
set inst chk_krnl_0
if {[catch {create_ip -vlnv $vlnv -module_name $inst -dir $work_dir} msg]} {
    fail "create_ip: $msg"
}
if {[catch {generate_target synthesis [get_ips $inst]} msg]} {
    fail "generate_target: $msg"
}

set rc [catch {synth_design -top $inst -part $part -mode out_of_context -rtl \
                   -name chk_rtl} msg]
set errors [get_msg_config -count -severity ERROR]
set problems {}
if {$rc || $errors > 0} {
    lappend problems "RTL elaboration of the packaged IP: $errors error(s) ($msg)"
}
# Every include file of both file sets must lie inside the IP (a path that leaves the IP
# root, or an absolute one, is not delivered with the core to the link's ipshared copy).
set comp [open [file join $ip_repo component.xml] r]
set xml [read $comp]
close $comp
foreach {all name} [regexp -all -inline {<spirit:name>([^<]*\.(?:svh|vh|v|sv))</spirit:name>} $xml] {
    if {[file pathtype $name] ne "relative" || [string match "../*" $name]} {
        lappend problems "component.xml references $name, outside the IP root"
    }
    if {![file exists [file join $ip_repo $name]]} {
        lappend problems "component.xml lists $name, which the IP does not hold"
    }
}
foreach {all dep} [regexp -all -inline {<spirit:dependency>([^<]*)</spirit:dependency>} $xml] {
    if {[file pathtype $dep] ne "relative" || [string match "../*" $dep]} {
        lappend problems "component.xml carries include root $dep, outside the IP root"
    }
}

if {[llength $problems] > 0} {
    fail [join $problems "; "]
}
puts "check_kernel_ip: PASS $vlnv"
exit 0
