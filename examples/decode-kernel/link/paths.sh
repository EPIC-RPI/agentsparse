# Paths of the 1B build, floorplan, link and co-simulation scripts (sourced by them). Every
# default is relative to this repository or to one work directory, DK_WORK; set any of these
# in the environment to override. Nothing here is a hardware source.
#
#   DK_WORK      regenerable outputs (TAPA work directory, unit exports, host binary, the
#                refused call, link directories); default <study>/build/dk-work (ignored by git)
#   DK_ENV_BIN   a bin directory put first on PATH: python with agentsparse importable, asp,
#                Verilator, yosys (the framework's hardware environment); default none
#   TAPA_HOME    TAPA's install root (its tapa and tapa g++ under usr/bin); default none
#                (tapa on PATH)
#   XILINX_ROOT  the vendor tools' root (Vitis/2023.2, Vivado/2023.2, xrt); default /opt/xilinx
#   DK_PY        the python the scripts run; default python from that PATH
_DKP_HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DK_STUDY="$(dirname "$_DKP_HERE")"
: "${DK_WORK:=$DK_STUDY/build/dk-work}"
: "${XILINX_ROOT:=/opt/xilinx}"
[[ -n ${TAPA_HOME:-} ]] && PATH="$TAPA_HOME/usr/bin:$PATH"
[[ -n ${DK_ENV_BIN:-} ]] && PATH="$DK_ENV_BIN:$PATH"
export PATH DK_WORK XILINX_ROOT
: "${DK_PY:=$(command -v python || command -v python3)}"
export DK_PY
unset _DKP_HERE
