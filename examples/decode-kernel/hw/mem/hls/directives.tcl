# Directives of the memory tasks for the package's Vitis flow. Pipelining (II = 1) and the
# order queues' registers are in the core as DK_PIPELINE / DK_PARTITION (mem_words.h),
# because TAPA, the kernel's own flow, reads no directives file; what is here is
# configuration of the Vitis run only. One Vitis top a run ([study] top).
#
# Trip counts for csynth's estimate only (they change no hardware): every task loops over
# commands until END and over a count from a command, which csynth cannot bound (dk-elem
# a framework limitation noted by the study: an unknown latency fails the flow's hls step). One command of the longest
# count, then END.
set_directive_loop_tripcount -max 2 w_rd_task/w_rd_cmds
set_directive_loop_tripcount -max 65536 w_rd_stream/w_rd_beats
set_directive_loop_tripcount -max 65536 kv_mem_task/kv_mem_loop
set_directive_loop_tripcount -max 2 kv_app_task/kv_app_cmds
set_directive_loop_tripcount -max 6 kv_tok_read/kv_tok_words
set_directive_loop_tripcount -max 2 kv_burst/kv_burst_beats
set_directive_loop_tripcount -max 5 kv_append/kv_resp
set_directive_loop_tripcount -max 2 row_rd_task/row_rd_cmds
set_directive_loop_tripcount -max 1024 row_rd_row/row_rd_beats
set_directive_loop_tripcount -max 2 e_rd_task/e_rd_cmds
set_directive_loop_tripcount -max 65 e_rd_row/e_rd_beats
set_directive_loop_tripcount -max 65536 rmux_task/rmux_loop
set_directive_loop_tripcount -max 2 p_wr_task/p_cmds
set_directive_loop_tripcount -max 257 p_frame/p_frame_words
set_directive_loop_tripcount -max 128 p_vec_frame/p_vec_words
set_directive_loop_tripcount -max 512 p_wr_task/p_drain
#
# csynth's clock uncertainty at 12.5 % of the period instead of its default 27 %: with the
# default, csynth estimates the tasks' FIFO-to-FIFO beat move (input empty -> read ->
# output write, one cycle) at 3.7 ns and the flow's hls step fails before Vivado runs
# (a framework limitation noted by the study). The schedule is the same one-stage move either way; Vivado's timing of
# the generated RTL is the measure.
set_clock_uncertainty 12.5%
#
# Reset every register (dk-elem F18: under the default 'control' reset, a register a loop's
# exit depends on started at random in the framework's RTL simulation).
set hls_reset all
# An active-low reset (ap_rst_n), the house's rst_n: the wrapper only renames clock and reset.
config_rtl -reset_level low
# Every pipeline in the stall style (dk-elem F11: the free-running style's generated helpers
# use casex with overlapping cases, which the flow's lint of generated RTL refuses).
config_compile -pipeline_style stp
