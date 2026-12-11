# Tuning directives of dk_seq, applied by the package's Vitis flow so the portable core
# stays free of vendor pragmas (rule H3). $P(NAME) reads the point's parameters.
#
# The settings first four come from dk-elem (a framework limitation noted by the study): the same
# flow and tool, the same reasons.

# Every pipeline in the stall style: Vitis HLS 2023.2 otherwise may pick the free-running
# style, whose helper modules the flow's lint of generated RTL refuses (dk-elem F11).
config_compile -pipeline_style stp

# Reset every register: the framework's RTL simulations start registers at random
# (dk-elem F18 found a task that misbehaved after reset under 'control').
set hls_reset all

# Active-low reset, the house's rst_n: hw/rtl/dk_seq.sv then only renames the clock.
config_rtl -reset_level low

# WORKAROUND (a framework limitation noted by the study, a framework limitation noted by the study): the flow passes
# -module_prefix, Vitis HLS 2023.2 then writes sol/sim/report/<prefix><top>_cosim.rpt while
# the flow reads sol/sim/report/<top>_cosim.rpt; the tool's report is copied, unchanged,
# to the name the flow reads.
if {[info commands cosim_design] ne "" && [info commands k5_cosim_design] eq ""} {
    rename cosim_design k5_cosim_design
    proc cosim_design {args} {
        set rc [catch {uplevel 1 [list k5_cosim_design {*}$args]} msg opts]
        set rep [file join $::env(HLS_PROJ) sol sim report]
        set src [file join $rep "$::env(HLS_MODULE_PREFIX)$::env(HLS_TOP)_cosim.rpt"]
        if {[file exists $src]} {
            file copy -force $src [file join $rep "$::env(HLS_TOP)_cosim.rpt"]
        }
        return -options $opts $msg
    }
}

# The loops' rates (phase_loop and end_loop at II = 2, stat_out at 1), the per-port counters
# as registers and the inlined stages are in the core now (SQ_PIPELINE, SQ_REGS, SQ_INLINE
# of dk_seq.h): TAPA's compile of the kernel's graph reads no directives file, so a rate set
# here was not the rate the kernel built. Why II = 2: each loop carries a recurrence (the
# token register's take decision, the best refusal's rank, END's count) that csynth put at
# 4.7 ns in one cycle (the study's design log); it adds about 13,000 cycles a token at l1b, 1.2 % of
# its 1.1 million weight-stream cycles (contract 3.6), an estimate.

# Trip counts, for csynth's estimate only (no hardware changes): a phase of the l1b table's
# longest phase with its tokens and a few waiting trips, END with every token, one step.
set_directive_loop_tripcount -min 1 -max 64 -avg 32 seq_phase/phase_loop
set_directive_loop_tripcount -min 1 -max 128 -avg 64 seq_end/end_loop
set_directive_loop_tripcount -min 1 -max 1 -avg 1 seq_task/step_loop
set_directive_loop_tripcount -min 2 -max 40 -avg 2 seq_drain/drain_wait
