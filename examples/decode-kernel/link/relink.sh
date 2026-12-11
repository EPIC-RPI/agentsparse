#!/usr/bin/env bash
# A repeat of the link of the bitstream on the card (link_1b_n2) from this snapshot, into an
# empty directory: copy this tree and clone the framework, regenerate what is not committed,
# run the link's stages with the committed settings, compare. Detaches itself and returns at
# once; every stage leaves DIR/mark/<stage>.DONE (its exit code inside), and the whole run
# DIR/mark/ALL.DONE. link/RELINK.md says what each stage does, what it costs and what "same
# result" means. A card build: it needs the licensed vendor tools and hours of a large host.
#
#   FW_REPO=<the framework repository> INJ_REPO=<the injector repository (the framework's
#   asp export needs it beside itself)> DK_ENV_BIN=<bin of the hardware environment>
#   TAPA_HOME=<TAPA install root> [XILINX_ROOT=/opt/xilinx] [CORES=0-23,56-63] [JOBS=8]
#   [FW_COMMIT=03208d61] [INJ_COMMIT=2abdf61] [STOP_AFTER=<stage>] link/relink.sh DIR
#
# Stages, in order: copy compile host refused pre opt gate place compare. A stage whose
# DONE holds 0 is skipped when the script is started again on the same DIR (resume).
# The original repeat link (2026-12, evidence/relink/) ran the same stages from clones of the
# source studies at their tags (linked-1b-n2); this tree holds the files of those tags.
set -uo pipefail
DIR=${1:?usage: relink.sh DIR}
SELF="$(cd "$(dirname "$0")" && pwd)/$(basename "$0")"
SRC="$(dirname "$(dirname "$SELF")")"     # this snapshot

if [[ -z ${RELINK_CHILD:-} ]]; then
  : "${FW_REPO:?set FW_REPO (the framework repository)}"
  : "${INJ_REPO:?set INJ_REPO (the injector repository)}"
  if [[ -e $DIR && -n $(ls -A "$DIR" 2>/dev/null) && ! -d $DIR/mark ]]; then
    echo "$DIR is not empty (and not an earlier relink to resume)"; exit 2
  fi
  mkdir -p "$DIR/mark" "$DIR/log"; DIR="$(cd "$DIR" && pwd)"
  RELINK_CHILD=1 setsid nohup "$SELF" "$DIR" > "$DIR/log/relink.log" 2>&1 < /dev/null &
  echo "relink started (pid $!): watch $DIR/mark/ALL.DONE; stages in $DIR/mark, logs in $DIR/log"
  exit 0
fi

cd "$DIR" || exit 2
S=$DIR/tree
export DK_WORK=$DIR/work ASP_BUILD_DIR=$DIR/build ASP_SLOT_POLICY=wait
export PYTHONPATH=$DIR/agentsparse ASP_SRC=$DIR/agentsparse
: "${DK_ENV_BIN:=}" "${TAPA_HOME:=}" "${XILINX_ROOT:=/opt/xilinx}" "${JOBS:=8}"
export DK_ENV_BIN TAPA_HOME XILINX_ROOT   # TAPA finds Vitis HLS under XILINX_ROOT's default
[[ -n $DK_ENV_BIN ]] && PATH="$DK_ENV_BIN:$PATH"
[[ -n $TAPA_HOME ]] && PATH="$TAPA_HOME/usr/bin:$PATH"
export PATH
say() { echo "== $1: $(date '+%F %T')"; }
stage() {  # stage NAME COMMAND...: run once, record rc and time, stop the run on failure
  local n=$1; shift
  if [[ -f mark/$n.DONE && $(cat "mark/$n.DONE" 2>/dev/null | head -1) == 0 ]]; then
    say "$n: done before, skipped"; return 0; fi
  say "$n"; date -Is > "mark/$n.started"
  ( "$@" ) > "log/$n.log" 2>&1; local rc=$?
  { echo "$rc"; date -Is; } > "mark/$n.DONE"; say "$n: exit $rc"
  if [[ $rc != 0 || ${STOP_AFTER:-} == "$n" ]]; then
    { echo "$rc"; date -Is; echo "stopped after $n"; } > mark/ALL.DONE; exit "$rc"; fi
}

do_copy() {
  set -e
  # this tree, as committed when it is a git checkout (no uncommitted change may enter a
  # link), else as it is on disk
  if git -C "$SRC" rev-parse -q --verify HEAD > /dev/null 2>&1; then
    local dirty; dirty=$(git -C "$SRC" status --porcelain -- hw link sim model card)
    [[ -z $dirty ]] || { echo "uncommitted changes in the snapshot: $dirty"; exit 3; }
    mkdir -p "$S"; git -C "$SRC" archive HEAD | tar -x -C "$S"
    echo "tree $(git -C "$SRC" rev-parse HEAD)"
  else
    mkdir -p "$S"; (cd "$SRC" && tar --exclude=./build -cf - .) | tar -x -C "$S"
    echo "tree copied from $SRC (not a git checkout)"
  fi
  [[ -d agentsparse ]] || git clone -q "$FW_REPO" agentsparse
  git -C agentsparse checkout -q "${FW_COMMIT:-03208d61}"
  echo "agentsparse $(git -C agentsparse rev-parse HEAD)"
  # the framework finds the injector beside its own checkout
  [[ -d torch-model-injector ]] || git clone -q "$INJ_REPO" torch-model-injector
  git -C torch-model-injector checkout -q "${INJ_COMMIT:-2abdf61}"
  echo "torch-model-injector $(git -C torch-model-injector rev-parse HEAD)"
  python -c "import agentsparse, sys; print('framework from', agentsparse.__file__)"
  # the link's committed inputs are there
  for f in link/link_1b_n2/settings.env link/link_1b_n2/floorplan.json link/link_1b_n2/applied.sha256 \
           link/link_1b_n2/areas/README.md link/link_1b_n2/cal/phys_regions.tsv; do
    [[ -f $S/$f ]] || { echo "missing $f"; exit 3; }
  done
  echo "the link's committed inputs are in the copy"
}
do_compile() { cd "$S" && JOBS=$JOBS link/compile.sh l1b "$DK_WORK/hw_l1b" "$DK_WORK/units_np22"; }
do_host() { cd "$S" && BUILD_ONLY=1 sim/tapa/run_l1b.sh "$DK_WORK/tapa_l1b"; }
do_refused() { cd "$S" && python link/refused_call.py "$DK_WORK/refused"; }
do_link() {  # do_link STAGE: link_1b.sh with the committed settings
  cd "$S" || return 2
  set -a; source link/link_1b_n2/settings.env; set +a
  [[ -n ${FLOORPLAN:-} && $FLOORPLAN != /* ]] && FLOORPLAN=$S/$FLOORPLAN
  export FLOORPLAN CORES="${RELINK_CORES:-$CORES}"
  link/link_1b.sh "$DK_WORK/link_1b_n2" "$1" || return $?
  if [[ $1 == pre && -n ${FLOORPLAN:-} ]]; then   # the applied floorplan must be the original's
    ( cd "$DK_WORK/link_1b_n2" && sha256sum -c "$S/link/link_1b_n2/applied.sha256" ) \
      || { echo "the applied top or pre-place Tcl is not the original's: stop before Vivado"; return 7; }
  fi
}
do_gate() {  # chain rule of the original run: place only after the dry run placed every pattern
  local l=$DK_WORK/link_1b_n2/dryrun.log
  grep -q "^DRYRUN_OK" "$l" || { echo "no DRYRUN_OK"; return 1; }
  grep -Eq "ASP_FLOORPLAN_DONE ([0-9]+) of \1 patterns" "$l" || { echo "not every pattern"; return 1; }
  grep -h "ASP_FLOORPLAN_DONE" "$l" | tail -1
}
do_compare() { cd "$S" && python link/relink_compare.py "$DK_WORK/link_1b_n2"; }

RELINK_CORES=${CORES:-}   # a CORES given to relink.sh wins over the settings file's
stage copy do_copy
stage compile do_compile
stage host do_host
stage refused do_refused
stage pre do_link pre
stage opt do_link opt
stage gate do_gate
stage place do_link place
stage compare do_compare
{ echo 0; date -Is; echo "all stages ended 0: $DK_WORK/link_1b_n2/compare.md"; } > mark/ALL.DONE
