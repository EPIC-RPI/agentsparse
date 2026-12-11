| slot | tasks | task LUT | non-task LUT | predicted occupancy |
|---|---|---|---|---|
| SLR0 | 50 | 40,101 | 53,395 | 70 % |
| SLR1L | 23 | 102,545 | 10,252 | 72 % |
| SLR1R | 3 | 57,119 | 1,223 | 75 % |
| SLR2L | 17 | 100,407 | 12,837 | 80 % |
| SLR2R | 9 | 73,800 | 5,551 | 80 % |

| boundary | FIFO wires | share of usable | from whole SLR0 | widest at one task |
|---|---|---|---|---|
| 0-1 | 1,196 | 9 % | 0 | sb_rw_0 516, K_merge_0 387, attn_rmux_0 333 |
| 0-1L | 5,471 | 63 % | 5,160 | sb_arb_rw_0 258, lin4_lane_0 258, lin4_lane_10 258 |
| 0-1R | 1,438 | 33 % | 776 | attn_task_1 333, lin4_lane_14 258, lin4_lane_21 258 |
| 1-2L | 1,731 | 20 % | 903 | K_merge_0 516, sb_arb_rw_0 516, lin4_dec_0 387 |
| 1-2R | 1,527 | 35 % | 293 | attn_task_1 516, attn_task_0 333, d_anorm_0 258 |

SLR0|1 total: 8,105 wires, 63 % of the usable 12,960 (link 4 met 300 MHz at 6,729, 52 %)

SLR1|2 total: 3,258 wires, 25 % of the usable 12,960

bundles over 600: none

slots by task:

- SLR0: K_fan_kv_0, K_fan_w_0, K_mrg_app_0, K_scan_kvm_0, K_scan_rmux_0, attn_rmux_0, attn_rmux_1, kv_app_0, kv_app_1, kv_app_2, kv_app_3, kv_app_4, kv_app_5, kv_app_6, kv_app_7, kv_mem_0, kv_mem_1, kv_mem_2, kv_mem_3, kv_mem_4, kv_mem_5, kv_mem_6, kv_mem_7, sb_rd_0, sb_rw_0, w_rd_0, w_rd_1, w_rd_10, w_rd_11, w_rd_12, w_rd_13, w_rd_14, w_rd_15, w_rd_16, w_rd_17, w_rd_18, w_rd_19, w_rd_2, w_rd_20, w_rd_21, w_rd_3, w_rd_4, w_rd_5, w_rd_6, w_rd_7, w_rd_8, w_rd_9, xb_ack_merge_0, xb_fan_app_0, xb_kvt_split_0
- SLR1L: lin4_coll_0, lin4_dec_0, lin4_fork_0, lin4_lane_0, lin4_lane_1, lin4_lane_10, lin4_lane_11, lin4_lane_12, lin4_lane_13, lin4_lane_15, lin4_lane_16, lin4_lane_17, lin4_lane_18, lin4_lane_19, lin4_lane_2, lin4_lane_20, lin4_lane_3, lin4_lane_4, lin4_lane_5, lin4_lane_6, lin4_lane_7, lin4_lane_8, lin4_lane_9
- SLR1R: attn_task_1, lin4_lane_14, lin4_lane_21
- SLR2L: K_merge_0, K_seq_clk_0, K_stat_sb_0, d_anorm_0, d_argmax_0, d_norm_0, d_quant_0, d_rope_0, d_rscale_0, d_state_0, d_swiglu_0, g_rd_sb_0, p_wr_sb_0, r_rd_sb_0, sb_arb_rd_0, sb_arb_rw_0, t_rd_sb_0
- SLR2R: K_demux_0, K_seq_0, attn_task_0, d_embed_0, d_qkv_0, e_rd_sb_0, xa_ack_split_0, xa_fan_app_0, xa_kvt_merge_0

warnings:

- SLR2R: the calibration link's kernel shared 1,101 slices with the platform there (left out of the floor); with 79,351 kernel LUT against the link's 42,545 the prediction may be about 4 points too high
- SLR boundary 0-1, both halves (a whole-SLR slot crosses it): 8,105 FIFO wires cross it, 63 % of the 12,960 its usable Laguna columns carry; above 55 % (a routed U280 link met 300 MHz with 52 % of SLR0|1's usable columns); --pin wide streams' ends to one SLR, or rebind memory ports
- SLR boundary 0-1, left half (5,160 of its wires from a whole-SLR slot, ending here): 5,471 FIFO wires cross it, 63 % of the 8,640 its usable Laguna columns carry; above 55 % (a routed U280 link met 300 MHz with 52 % of SLR0|1's usable columns); --pin wide streams' ends to one SLR, or rebind memory ports
- AutoBridge: "Failed to balance reconvergent paths": no latency balancing of reconvergent paths was done (harmless when the FIFOs are elastic; a design that relies on equal path latencies needs FIFO depths checked by hand)
