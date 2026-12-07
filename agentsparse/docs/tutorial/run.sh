#!/usr/bin/env bash
# Re-run the getting-started tutorial (docs/tutorial/README.md) from scratch and write a
# transcript of every command and its output. The pasted outputs in README.md come from
# this script; re-run it after a change to `asp` and update the pastes.
#
#   docs/tutorial/run.sh WORKDIR [TEMPLATE] [--no-licence]
#
# WORKDIR must not exist. TEMPLATE defaults to the site config's `template`. Needs
# Verilator + cocotb (simulation) and, for steps 11 on, Vivado (synthesis). With
# --no-licence, steps 11 on are the no-licence branch instead: yosys's FPGA estimate
# (`est_fpga`) for both roles and the dossier, no vendor tool. `asp` must be on PATH.
#
# A step's exit code is written to the transcript. Exit 3 is `asp regress`'s
# "PASSED WITH GAPS" (here: the `prove` step is skipped, the tutorial unit has no
# property file); any other non-zero exit stops the script.
set -euo pipefail

work=${1:?usage: run.sh WORKDIR [TEMPLATE] [--no-licence]}
template=""
nolicence=0
for a in "${@:2}"; do
  case $a in --no-licence) nolicence=1 ;; *) template=$a ;; esac
done
src=$(cd "$(dirname "$0")/sat-add" && pwd)
[ -e "$work" ] && { echo "run.sh: $work exists" >&2; exit 2; }
mkdir -p "$work"
work=$(cd "$work" && pwd)  # a relative WORKDIR too: the steps run from inside it
log="$work/transcript.txt"
study="$work/sat-add"

gaps=()
step() {  # step "title" command...: run in the study, append command, output, exit code
  printf '\n### %s\n$ %s\n' "$1" "${*:2}" | tee -a "$log"
  local rc=0
  (cd "$study" 2>/dev/null || cd "$work"; "${@:2}") 2>&1 | tee -a "$log" || rc=$?
  [ "$rc" = 0 ] || printf '(exit %s)\n' "$rc" | tee -a "$log"
  [ "$rc" = 3 ] && gaps+=("$1")
  [ "$rc" = 0 ] || [ "$rc" = 3 ] || exit "$rc"
}
finish() {  # the steps that passed with gaps (exit 3), said at the end: a skipped step
  # (the prove step without property files; synthesis without Vivado) is not a failure,
  # but the transcript then holds no number from it
  if [ "${#gaps[@]}" -gt 0 ]; then
    printf '\n%s step(s) passed with gaps (exit 3; their output names what was skipped):\n' \
      "${#gaps[@]}" | tee -a "$log"
    printf '  %s\n' "${gaps[@]}" | tee -a "$log"
  fi
  echo "transcript: $log"
}
commit() { git -C "$study" add -A && git -C "$study" commit -qm "$1"; }

cd "$work"
step "1 create the study" asp new sat-add --flavor rtl ${template:+--template "$template"}
step "2 what next" asp next

cp "$src/brief.md" "$study/"
commit "Brief"
step "3 after the brief" asp next

cp "$src/contract.md" "$study/"
commit "Contract draft"
step "4 after the contract draft" asp next

sed -i 's/Status: \*\*draft\*\*/Status: **approved** (2026-11-20, by the researcher)/' \
  "$study/contract.md"
commit "Contract approved"
step "5 after approval" asp next

# The unit, golden model first; the worked example goes.
cp "$src/model/config.py" "$src/model/sat_add.py" "$src/model/test_sat_add.py" "$study/model/"
git -C "$study" rm -q model/sparsify.py model/test_sparsify.py hw/rtl/abs_mag.sv \
  hw/rtl/keep_filter.sv hw/rtl/kept_counter.sv hw/rtl/sparsify_unit.sv
git -C "$study" rm -rq tb/abs_mag tb/keep_filter tb/kept_counter tb/sparsify_unit hw/fv
sed -i 's/^top        = "sparsify_unit"/top        = "sat_add"/' "$study/study.toml"
sed -i 's/^asic    = "asap7".*/asic    = "none"               # ASAP7 is beyond the stop tier/' \
  "$study/study.toml"
cat >> "$study/study.toml" <<'EOF'

[baseline]                     # the baseline is this unit wrapping instead of clamping
params  = {SATURATE = 0}
variant = "wrap"
EOF
step "6 regenerate the header, golden tests (nothing recorded)" \
  asp regress --regen --through golden --no-record
cp "$src/hw/rtl/sat_add.sv" "$study/hw/rtl/"
mkdir -p "$study/tb/sat_add"
cp "$src/tb/sat_add/test_sat_add.py" "$study/tb/sat_add/"
cp "$src/walkthrough.md" "$study/"
commit "sat_add: golden model, RTL, testbench, walkthrough, baseline; worked example removed"
step "7 lint" asp lint
step "7b walkthrough check" asp doc --check
step "8 what next" asp next
step "9 simulation" asp regress --through sim_rtl
commit "Records: sim_rtl"
step "10 what next" asp next

if [ "$nolicence" = 1 ]; then  # the no-licence branch: yosys's estimate, then the dossier
  step "11n estimate, candidate" asp regress --through est_fpga
  commit "Records: candidate through est_fpga"
  step "12n the baseline" asp regress --role baseline --through est_fpga
  commit "Records: baseline through est_fpga"
  step "13n records" asp results table --tier est_fpga --columns id,role,variant,lut,ff
  step "14n against the baseline" asp results vs-baseline --metric lut --tier est_fpga
  step "15n the dossier" asp dossier
  commit "Dossier (estimate)"
  step "16n questions and what was not shown (dossier.md)" \
    awk '/^## (Questions|What was not shown)/ {f = 1} /^## / && !/^## (Questions|What was not shown)/ {f = 0} f' dossier.md
  step "17n what next" asp next
  finish
  exit 0
fi

step "11 synthesis, candidate" asp regress --through synth_fpga
commit "Records: candidate through synth_fpga"
step "12 what next" asp next
step "13 the baseline" asp regress --role baseline --through synth_fpga
commit "Records: baseline through synth_fpga"
step "14 records" asp results table --tier synth_fpga --columns id,role,variant,lut,ff,wns_ns
step "15 against the baseline" asp results vs-baseline --metric lut --tier synth_fpga
step "16 throughput" asp results table --tier sim_rtl \
  --columns id,role,variant,bit_exact,cycles_per_elem,latency_cycles
step "17 what next" asp next

# verdict.md is written by the author; the ids below are looked up from the records
# only so this script can replay it. Writing by hand, copy them from step 14 and 16.
python3 - "$study" <<'EOF'
import json, subprocess, sys
study = sys.argv[1]
rows = json.loads(subprocess.run(["asp", "results", "table", "--json"], cwd=study,
                                 capture_output=True, text=True, check=True).stdout)
def rid(tier, role, metric):
    hits = [r for r in rows if r["tier"] == tier and r["role"] == role and metric in r["metrics"]]
    return hits[-1]["id"].rsplit("-", 1)[1], hits[-1]["metrics"]
c, cm = rid("synth_fpga", "candidate", "lut")
b, bm = rid("synth_fpga", "baseline", "lut")
s, sm = rid("sim_rtl", "candidate", "cycles_per_elem")
t, _ = rid("sim_rtl", "baseline", "cycles_per_elem")
v = lambda m, k: m[k]["value"]
text = f"""# Verdict: sat-add

## Answer: Q1
Out-of-context Vivado synthesis at 300 MHz (`synth_fpga`): the saturating adder takes
{v(cm,'lut')} LUT and {v(cm,'ff')} FF with WNS {v(cm,'wns_ns')} ns (`{c}`); the wrap-around baseline at the same
point takes {v(bm,'lut')} LUT and {v(bm,'ff')} FF with WNS {v(bm,'wns_ns')} ns (`{b}`). Not placed and routed (stop
tier `synth_fpga`).

## Answer: Q2
Bit-exact against the golden model in RTL simulation (`sim_rtl`), including gaps, stalls
and a reset mid-stream, at {v(sm,'cycles_per_elem')} cycles per element and {v(sm,'latency_cycles')} cycle of latency (`{s}`);
the baseline runs at the same rate (`{t}`).
"""
open(f"{study}/verdict.md", "w").write(text)
EOF
step "18 the verdict as written" cat verdict.md
commit "Verdict: answers to Q1 and Q2"
step "19 the dossier" asp dossier
# dossier.md carries the brief (Trade-off, Questions, What was not shown);
# audit.md carries the full evidence audit (including section 9, What was not done).
grep -q '^## Questions' "$study/dossier.md"
grep -q '^## .*What was not done' "$study/audit.md"
step "20 trade-off, questions and what was not shown (dossier.md)" \
  awk '/^## (Trade-off|Questions|What was not shown)/ {f = 1} /^## / && !/^## (Trade-off|Questions|What was not shown)/ {f = 0} f' dossier.md
step "21 what was not done (audit.md)" \
  awk '/^## .*What was not done/ {f = 1; print; next} /^## / {f = 0} f' audit.md
commit "Dossier"
step "22 what next" asp next
finish
