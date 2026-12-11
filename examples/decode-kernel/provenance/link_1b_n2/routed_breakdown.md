# Provenance of the kernel cell level0_i/ulp/dk_top_1/inst: routed, link_1b_n2 (sha256 fe78d8d2)

Dump: dump; tasks from work/graph.json. Script run, not a record.

| class | what | LUT | % | FF | % | BRAM tiles | DSP |
|---|---|---|---|---|---|---|---|
| A | logic Vitis HLS generated from agent-written C++ tasks | 133,029 | 32.0 | 183,101 | 42.4 | 151.0 | 1 |
| F | Vitis HLS operator and control templates inside the HLS tasks | 28,614 | 6.9 | 10,561 | 2.4 | 0.0 | 177 |
| B | agent-written RTL units (attention unit, INT4 linear engine) | 85,254 | 20.5 | 95,827 | 22.2 | 2.0 | 372 |
| C1 | floorplan-inserted control (agent-written framework RTL, inserted by asp floorplan apply) | 259 | 0.1 | 3,183 | 0.7 | 0.0 | 0 |
| C2 | agent-written framework cell library (asp_*, used inside the RTL units) | 108,211 | 26.0 | 84,803 | 19.7 | 188.0 | 320 |
| D | TAPA compiler templates (the top's FIFOs, relay stations, memory adapters, control) | 57,605 | 13.9 | 48,590 | 11.3 | 12.0 | 0 |
| E | adopted open third-party cells | 2,869 | 0.7 | 5,362 | 1.2 | 0.0 | 0 |
| unassigned | unassigned (no rule matched) | 0 | 0.0 | 0 | 0.0 | 0.0 | 0 |
| | kernel total | 415,841 | | 431,427 | | 353.0 | 870 |
| G | platform (outside the kernel cell) | 172,223 | | 263,834 | | 199.5 | 4 |

By study / unit inside a class:

| class | study or unit | LUT | FF | BRAM | DSP |
|---|---|---|---|---|---|
| A | dk-elem | 59,378 | 64,373 | 52.0 | 0 |
| A | dk-mem | 40,110 | 59,829 | 67.5 | 0 |
| A | dk-seq | 20,671 | 39,685 | 18.5 | 1 |
| A | dk-qkv | 12,863 | 19,160 | 13.0 | 0 |
| A | ? K_seq_clk | 7 | 54 | 0.0 | 0 |
| F | dk-seq | 13,001 | 141 | 0.0 | 15 |
| F | dk-elem | 11,788 | 9,063 | 0.0 | 150 |
| F | dk-mem | 2,684 | 163 | 0.0 | 2 |
| F | dk-qkv | 1,137 | 1,192 | 0.0 | 10 |
| F | K_seq_clk | 4 | 2 | 0.0 | 0 |
| B | dk-attn | 70,920 | 62,053 | 2.0 | 328 |
| B | lin4 | 14,334 | 33,774 | 0.0 | 44 |
| C1 | - | 259 | 3,183 | 0.0 | 0 |
| C2 | - | 108,211 | 84,803 | 188.0 | 320 |
| D | - | 57,605 | 48,590 | 12.0 | 0 |
| E | - | 2,869 | 5,362 | 0.0 | 0 |

Per task type (the kernel cell's direct children; a type's LUT is its whole subtree):

| type | instances | LUT | FF | class of the type |
|---|---|---|---|---|
| lin4_lane | 22 | 101,435 | 96,892 | B |
| attn_task | 2 | 92,112 | 88,457 | B |
| d_quant | 1 | 34,522 | 30,640 | A |
| async_mmap | 32 | 23,104 | 8,214 | D |
| d_anorm | 1 | 21,087 | 24,384 | A |
| fifo | 201 | 17,195 | 2,347 | D |
| d_qkv | 1 | 14,000 | 20,352 | A |
| relay_station | 85 | 13,951 | 34,596 | D |
| d_norm | 1 | 11,595 | 14,572 | A |
| w_rd | 22 | 11,405 | 16,808 | A |
| kv_app | 8 | 11,186 | 12,184 | A |
| kv_mem | 8 | 8,714 | 10,800 | A |
| d_rope | 1 | 7,263 | 11,645 | A |
| K_seq | 1 | 5,823 | 9,434 | A |
| d_state | 1 | 5,816 | 5,504 | A |
| d_swiglu | 1 | 4,332 | 5,123 | A |
| d_argmax | 1 | 4,181 | 3,809 | A |
| d_rscale | 1 | 3,457 | 2,143 | A |
| attn_rmux | 2 | 3,447 | 6,818 | A |
| dk_top_control_s_axi | 1 | 3,164 | 3,225 | D |
| d_embed | 1 | 2,408 | 2,513 | A |
| lin4_coll | 1 | 2,112 | 375 | B |
| K_merge | 1 | 1,212 | 464 | A |
| e_rd_sb | 1 | 1,151 | 1,616 | A |
| p_wr_sb | 1 | 1,085 | 972 | A |
| K_stat_sb | 1 | 1,076 | 1,432 | A |
| xa_kvt_merge | 1 | 1,063 | 22 | A |
| sb_arb_rw | 1 | 1,038 | 1,891 | A |
| sb_rw | 1 | 986 | 1,166 | A |
| g_rd_sb | 1 | 958 | 2,128 | A |
| r_rd_sb | 1 | 942 | 2,139 | A |
| t_rd_sb | 1 | 704 | 1,077 | A |
| sb_arb_rd | 1 | 618 | 1,694 | A |
| sb_rd | 1 | 560 | 699 | A |
| K_scan_kvm | 1 | 437 | 293 | A |
| lin4_dec | 1 | 436 | 232 | B |
| dk_top_fsm | 1 | 300 | 208 | D |
| asp_fp_ctrl_local | 52 | 259 | 208 | C1 |
| lin4_fork | 1 | 239 | 36 | B |
| K_mrg_app | 1 | 204 | 714 | A |
| K_scan_rmux | 1 | 170 | 235 | A |
| K_demux | 1 | 58 | 157 | A |
| xb_ack_merge | 1 | 50 | 74 | A |
| xb_kvt_split | 1 | 35 | 22 | A |
| xa_ack_split | 1 | 19 | 74 | A |
| K_fan_w | 1 | 12 | 2 | A |
| K_seq_clk | 1 | 11 | 56 | A |
| K_fan_kv | 1 | 7 | 2 | A |
| xa_fan_app | 1 | 6 | 2 | A |
| xb_fan_app | 1 | 5 | 2 | A |
| asp_fp_reg_stage | 214 | 0 | 2,396 | C1 |
| asp_fp_rst_stage | 106 | 0 | 579 | C1 |

Source lines:

| written source | lines |
|---|---|
| dk-elem (C++) | 4,025 |
| dk-mem (C++) | 2,969 |
| dk-qkv (C++) | 1,453 |
| dk-seq (C++: sequencer, glue, d_anorm, d_embed, task bodies) | 2,335 |
| dk-seq (generator of the top, Python) | 455 |

| Verilog / SV in the packed .xo, by class | lines |
|---|---|
| A | 319,597 |
| F | 16,766 |
| B | 14,444 |
| C1 | 144 |
| C2 | 743 |
| D | 28,924 |
| E | 714 |
