# package_kernel.tcl: package one harness RTL kernel as a Vitis .xo (user-managed
# control, one AXI-Lite slave, the AXI4 masters MASTERS). The one script of every harness
# kernel: the memory-path and stream kernels (MASTERS m_axi_gmem) and the operator kernel
# (m_axi_in,m_axi_res,m_axi_out) call it through memory_path.fpga.build.package_xo.
#
#   vivado -mode batch -source package_kernel.tcl -tclargs \
#       PART XO_PATH WORK_DIR TOP KERNEL_XML MASTERS DESCRIPTION
#
# WORK_DIR is laid out by memory_path.fpga.build.stage_ip before this runs:
#   WORK_DIR/ip/src/*.sv        every source, in compile order (WORK_DIR/sources.txt)
#   WORK_DIR/ip/include/...     every header the sources include, at the path the
#                               `include names (WORK_DIR/headers.txt): include/op_params.svh,
#                               include/common_cells/assertions.svh, include/axi/typedef.svh
# The IP root is WORK_DIR/ip and every file already sits inside it, so the core is packaged
# in place (no -import_files, which flattened the headers into src/): its file groups name
# the files relative to the root, headers as include files. The platform linker's
# synthesis of its copy of the core (ipshared/<id>/) searches the directory of every
# include file; it ignores the include root recorded here (IP_Flow 19-4656 warns so), so
# include/ is searched because the generated mp_params.svh sits in it, and
# `include "common_cells/assertions.svh" resolves from there. The include root is set on
# both file sets anyway, for the packaging project's own compile order. The project
# lives in WORK_DIR/prj, outside the IP root. MASTERS is a comma-separated list of the
# kernel's AXI4 master bus interfaces; DESCRIPTION the core's description text.
#
# No macro is defined for the vendored cells: Vivado synthesis predefines SYNTHESIS, and
# common_cells/include/common_cells/assertions.svh (v1.40.0) leaves INC_ASSERT undefined
# under SYNTHESIS (or ASSERTS_OFF, or XSIM), so every `ASSERT* macro expands to nothing
# in synthesis, which is what upstream intends.
#
# Pitfalls encoded here (each cost a failed link before):
#  - every bus interface (the slave and each master) needs an explicit clock association,
#    or the HBM memory-subsystem mapper crashes at link time ("Invalid option value ''");
#  - package_xo refuses to overwrite a kernel inside an existing container: clean first;
#  - headers outside the IP root, or flattened next to the sources by -import_files, are
#    not found by the link's synthesis of the core ("cannot open include file
#    'common_cells/assertions.svh'", 13 minutes into the link): stage first.

if {$argc != 7} {
    puts "usage: package_kernel.tcl PART XO_PATH WORK_DIR TOP KERNEL_XML MASTERS DESCRIPTION"
    exit 2
}
lassign $argv part xo_path work_dir top kernel_xml masters description

set ip_dir [file normalize [file join $work_dir ip]]
set inc_dir [file join $ip_dir include]
set prj_dir [file join $work_dir prj]
if {![file isdirectory $ip_dir]} {
    puts "package_kernel: FAILED, $ip_dir is not staged"
    exit 2
}
file delete -force $xo_path
file delete -force $prj_dir
file mkdir [file dirname $xo_path]

proc read_list {path} {
    set fh [open $path r]
    set items [split [string trim [read $fh]] "\n"]
    close $fh
    return [lsearch -all -inline -not -exact $items ""]
}

create_project -force kernel_pkg $prj_dir -part $part
set sources [read_list [file join $work_dir sources.txt]]
set headers [read_list [file join $work_dir headers.txt]]
add_files -norecurse -fileset sources_1 $sources
if {[llength $headers] > 0} {
    add_files -norecurse -fileset sources_1 $headers
    foreach header $headers {
        set f [get_files -of_objects [get_filesets sources_1] $header]
        set_property file_type {Verilog Header} $f
        set_property is_global_include false $f
    }
}
set_property include_dirs [list $inc_dir] [get_filesets sources_1]
set_property include_dirs [list $inc_dir] [get_filesets sim_1]
set_property top $top [get_filesets sources_1]
update_compile_order -fileset sources_1

ipx::package_project -root_dir $ip_dir -vendor agentsparse.org -library harness \
    -taxonomy /KernelIP -set_current true

set core [ipx::current_core]
set_property name $top $core
set_property version 1.0 $core
set_property display_name $top $core
set_property description $description $core

ipx::associate_bus_interfaces -busif s_axi_control -clock ap_clk $core
foreach busif [split $masters ","] {
    ipx::associate_bus_interfaces -busif $busif -clock ap_clk $core
}

set memmap  [::ipx::add_memory_map "s_axi_control" $core]
set addrblk [::ipx::add_address_block "reg0" $memmap]
set_property usage register $addrblk
set_property range 0x1000 $addrblk

set_property sdx_kernel true $core
set_property sdx_kernel_type rtl $core

ipx::create_xgui_files $core
ipx::update_checksums $core
ipx::check_integrity -kernel $core
ipx::save_core $core

package_xo -xo_path $xo_path -kernel_name $top -ip_directory $ip_dir -kernel_xml $kernel_xml

if {[file exists $xo_path]} {
    puts "package_kernel: SUCCESS $xo_path"
} else {
    puts "package_kernel: FAILED, no .xo produced"
    exit 1
}
