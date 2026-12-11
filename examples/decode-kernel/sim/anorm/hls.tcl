# Vitis HLS: C simulation, synthesis and C/RTL co-simulation of d_anorm alone on its task
# bench (tb_anorm.cpp), at one configuration's sizes. The run's settings come from the
# environment (vitis_hls passes no arguments reliably):
#   AN_CFG   the configuration's params.h directory (sim/cfg/<config>)
#   AN_KV, AN_E   its N_KV and E
#   AN_CASES the cases file (gen_anorm.py)      AN_PROJ  the project directory to write
#   AN_PKG   the package's hls_compat.h directory
#   vitis_hls -f sim/anorm/hls.tcl
set here [file dirname [file normalize [info script]]]
set sim [file dirname $here]
set root [file dirname $sim]
set fl "-std=c++17 -DAN_KV=$::env(AN_KV) -DAN_E=$::env(AN_E) -I$here -I$root/hw/glue -I$::env(AN_CFG) -I$root/hw/elem/hls -I$root/hw/elem/hls/gen -I$::env(AN_PKG)"
open_project -reset $::env(AN_PROJ)
set_top d_anorm
add_files $here/d_anorm_top.cpp -cflags $fl
add_files -tb $here/tb_anorm.cpp -cflags $fl
open_solution -reset sol
set_part xcu280-fsvh2892-2L-e
create_clock -period 3.33
config_rtl -reset all -reset_level low
config_compile -pipeline_style stp
csim_design -argv $::env(AN_CASES)
csynth_design
cosim_design -argv $::env(AN_CASES)
exit
