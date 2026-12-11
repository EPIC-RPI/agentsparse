# Tuning directives of d_qkv, applied by the package's Vitis flow so the portable core
# stays free of vendor pragmas (rule H3). $P(NAME) reads the point's parameters. Global
# settings as dk-elem's (its directives.tcl at 27dc7b2, where each is argued).

# The own multiplier's 24 x 24 significand product in DSPs with three cycles of latency
# (dk-elem: at two, an operand selection into the DSP missed 300 MHz).
set_directive_bind_op -op mul -impl dsp -latency 3 fmul_own p
# Every pipeline in the stall style (the free-running style's helpers fail the flow's lint).
config_compile -pipeline_style stp
# Reset every register, active low (the house's rst_n).
set hls_reset all
config_rtl -reset_level low
# Internal FIFOs as LUTRAM (the shift-register FIFO fails the flow's lint, dk-elem F32).
config_storage fifo -impl lutram

# WORKAROUND (a framework limitation noted by the study): the flow passes -module_prefix, so the co-simulation
# report is written under the prefixed name; copy it to the name the flow reads.
if {[info commands cosim_design] ne "" && [info commands qkv_cosim_design] eq ""} {
    rename cosim_design qkv_cosim_design
    proc cosim_design {args} {
        set rc [catch {uplevel 1 [list qkv_cosim_design {*}$args]} msg opts]
        set rep [file join $::env(HLS_PROJ) sol sim report]
        set src [file join $rep "$::env(HLS_MODULE_PREFIX)$::env(HLS_TOP)_cosim.rpt"]
        if {[file exists $src]} {
            file copy -force $src [file join $rep "$::env(HLS_TOP)_cosim.rpt"]
        }
        return -options $opts $msg
    }
}

# One word a cycle through the input and output loops.
set_directive_pipeline -style stp -II 1 head_pass/h_trip
set_directive_pipeline -style stp -II 1 read_rest/qkv_rest
set_directive_pipeline -style stp -II 1 write_tok/tok_codes
set_directive_pipeline -style stp -II 1 write_frame/q_beat

# Trip counts for csynth's estimate only (one BUILD then END): they change no hardware.
set_directive_loop_tripcount -min 1 -max 2 -avg 2 qkv_task/cmd_loop
set_directive_loop_tripcount -min 0 -max 1 -avg 0 read_rest/qkv_rest
set_directive_loop_tripcount -min 1 -max [expr {$P(N_KV) + 1}] quant_heads/b_head
set_directive_loop_tripcount -min 1 -max $P(KVT_WORDS) read_kvt/kvt_word
set_directive_loop_tripcount -min 0 -max 4 -avg 0 qkv_task/drain_n
# take_ack's wait while S18 is empty: none in the estimate (kv_app answers a token in a few
# cycles; the kernel's own timing is the integration's).
set_directive_loop_tripcount -min 0 -max 1 -avg 0 take_ack/ack_poll
