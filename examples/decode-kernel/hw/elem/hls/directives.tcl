# Directives of the element tasks that the package's Vitis flow applies. What sets a
# task's rate or structure (pipelines, banked stores, d_had's dataflow region, its
# dependence distances, the multiplier's DSP latency) is NOT here: it is in the cores, as
# the DK_ macros of hw/hls/dk_words.h, because TAPA, the kernel's flow, reads no directives
# file (a review). Here: tool configuration of this flow's Vitis runs
# and the trip counts of csynth's estimate. One Vitis top a run ([study] top); directives
# for functions the top does not call are harmless. $P(NAME) reads the point's parameters.
#
# Trip counts: every task loops over commands until END, and over a length taken from the
# command, so csynth knows no trip count. The counts below are for its estimate only (they
# change no hardware): one command of the longest l1b length, then END. The estimate's
# latency_max_cycles is then the cycles of that one command.

# The float adder at the shortest latency that still meets the clock: sum_sq's 16 partials
# each take one add a trip (contract 6.1 order), so this latency (plus the flush) is
# d_norm's pass-1 trip interval (the study's design log).
config_op fadd -impl fulldsp -latency 4

# The own multiplier's DSP latency is in the core (DK_DSP3 in fmul_own, dk_fp.h): three
# cycles; at two, d_rope's operand selection plus the DSP's input missed 300 MHz by 0.023 ns
# in Vivado (record 30ee7f). No recurrence holds a multiply, so the cycle costs latency only.

# Every pipeline in the stall style (stp): Vitis HLS 2023.2 otherwise picks the free-running
# style for some loops, whose generated helpers (frp_fifoout, frp_pipeline_valid) use casex
# with overlapping cases, which the flow's lint of generated RTL refuses (a framework limitation noted by the study).
config_compile -pipeline_style stp

# Reset every register, not only the control state (the flow's default): with registers
# started at random (the framework's RTL simulation does that), d_swiglu's word loop left
# at once after reset and answered a framing error without reading a word (the study's design log):
# a register the loop's exit and its flags start from is not reset under 'control'.
set hls_reset all

# An active-low reset (ap_rst_n), the house's rst_n: the wrappers hw/rtl/<task>.sv then only
# rename the clock (the flow's synthesis times the port named clk).
config_rtl -reset_level low

# WORKAROUND, stated in a framework limitation noted by the study: the flow passes -module_prefix, so Vitis HLS writes
# the co-simulation report as sol/sim/report/<prefix><top>_cosim.rpt, while the flow reads
# sol/sim/report/<top>_cosim.rpt (agentsparse flow/hls.py, vitis()) and records a failed
# co-simulation without a report. After cosim_design the tool's own report is copied,
# unchanged, to the name the flow reads; nothing else of the run changes.
if {[info commands cosim_design] ne "" && [info commands u2_cosim_design] eq ""} {
    rename cosim_design u2_cosim_design
    proc cosim_design {args} {
        set rc [catch {uplevel 1 [list u2_cosim_design {*}$args]} msg opts]
        set rep [file join $::env(HLS_PROJ) sol sim report]
        set src [file join $rep "$::env(HLS_MODULE_PREFIX)$::env(HLS_TOP)_cosim.rpt"]
        if {[file exists $src]} {
            file copy -force $src [file join $rep "$::env(HLS_TOP)_cosim.rpt"]
        }
        return -options $opts $msg
    }
}

# d_had's dataflow channels as LUTRAM FIFOs: the default shift-register FIFO instantiates
# its storage without the reset pin it declares, which this flow's lint of generated RTL
# refuses (PINMISSING; a framework limitation noted by the study). A matter of this flow's lint, not of the design's
# rate: a TAPA compile keeps Vitis' default. No other task has an internal channel.
config_storage fifo -impl lutram

set n_vec [expr {$P(D_MAX) / $P(W_E)}]
set n_q   [expr {$P(N_MAX) / $P(W_E)}]

# Trip counts (the estimate only): one command of the longest l1b length a task sees.
set_directive_loop_tripcount -min 1 -max 2 -avg 2 norm_task/cmd_loop
set_directive_loop_tripcount -min 1 -max [expr {$P(D_MAX) / 16}] norm_sumsq/sumsq_grp
set_directive_loop_tripcount -min 1 -max [expr {$P(D_MAX) / 16 * $P(NORM_SHARE)}] norm_sumsq_sh/sumsq_grp
set_directive_loop_tripcount -min 1 -max $n_vec norm_scale/scale_word
set_directive_loop_tripcount -min 1 -max 2 -avg 2 quant_task/cmd_loop
set_directive_loop_tripcount -min 1 -max $n_q quant_load/load_word
set_directive_loop_tripcount -min 1 -max $n_q quant_codes/code_chunk
set_directive_loop_tripcount -min 1 -max 2 -avg 2 swiglu_task/cmd_loop
set_directive_loop_tripcount -min 1 -max [expr {16384 / $P(W_E) * $P(SWIGLU_SHARE)}] swiglu_job/swiglu_word
set_directive_loop_tripcount -min 1 -max 2 -avg 2 rope_task/cmd_loop
set_directive_loop_tripcount -min 1 -max [expr {$P(HEAD_DIM) / $P(W_E)}] rope_table/tab_word
set_directive_loop_tripcount -min 1 -max [expr {(3072 + $P(HEAD_DIM)) / $P(W_E) * $P(ROPE_SHARE)}] rope_job/rope_word
set_directive_loop_tripcount -min 1 -max 2 -avg 2 rscale_task/cmd_loop
set_directive_loop_tripcount -min 1 -max 128256 rscale_job/rscale_rowloop
set_directive_loop_tripcount -min 1 -max 2 -avg 2 state_task/cmd_loop
set_directive_loop_tripcount -min 1 -max $n_vec state_load/load_h
set_directive_loop_tripcount -min 1 -max $n_vec state_emit/emit_h
set_directive_loop_tripcount -min 1 -max [expr {$n_vec * $P(STATE_SHARE)}] state_add/add_h
set_directive_loop_tripcount -min 1 -max 2 -avg 2 argmax_task/cmd_loop
set_directive_loop_tripcount -min 1 -max [expr {(128256 + $P(W_E) - 1) / $P(W_E)}] argmax_scan/scan_word

# The drains of refused commands (dk_words.h): a frame's length is the producer's; for the
# estimate one short frame.
set_directive_loop_tripcount -min 1 -max 4 -avg 2 drain_vec/drain_v
set_directive_loop_tripcount -min 1 -max 4 -avg 2 drain_acc/drain_a
set_directive_loop_tripcount -min 1 -max 4 -avg 2 drain_chk/drain_c

# d_had: the frame as HAD_SHARE chunks a word (d_had.h).
set n_c [expr {$P(HAD_NMAX) / $P(W_E) * $P(HAD_SHARE)}]
set_directive_loop_tripcount -min 1 -max 2 -avg 2 had_task/cmd_loop
foreach l {had_in/had_iw had_chunkp/had_ww had_out/had_ow} {
    set_directive_loop_tripcount -min 2 -max $n_c $l
}
set_directive_loop_tripcount -min 2 -max [expr {$n_c + 1}] had_x1/had_x1t
set_directive_loop_tripcount -min 2 -max [expr {$n_c + $n_c / 2}] had_sdf/had_sdf_t

# d_hadq / d_hadqf: the frame as HQ_SHARE chunks a word (d_hadq.h), the division of the
# quantiser's reciprocal, the code pass a word a trip.
set q_c [expr {$P(HAD_NMAX) / $P(W_E) * $P(HQ_SHARE)}]
foreach t {hadq_task hadqf_task} {
    set_directive_loop_tripcount -min 1 -max 2 -avg 2 $t/cmd_loop
}
foreach l {hq_in/hq_iw hq_chunkp/hq_ww hq_qload/hq_yl hq_fout/hq_ow} {
    set_directive_loop_tripcount -min 2 -max $q_c -avg $q_c $l
}
set_directive_loop_tripcount -min 2 -max [expr {$P(HAD_NMAX) / $P(W_E)}] hq_load/hq_lw
set_directive_loop_tripcount -min 2 -max [expr {$P(HAD_NMAX) / $P(W_E)}] hq_qcodes/hq_cw
set_directive_loop_tripcount -min 2 -max [expr {$q_c + 1}] hq_x1/hq_x1t
set_directive_loop_tripcount -min 2 -max [expr {$q_c + $q_c / 2}] hq_sdf/hq_sdf_t
