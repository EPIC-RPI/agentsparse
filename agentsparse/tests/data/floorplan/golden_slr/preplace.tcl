# asp floorplan apply: SLR floorplan, per-SLR reset tree, intra-SLR FIFOs and relay-station stages in their SLR's pblock (docs/floorplan.md)
proc asp_fp_pin {pb pat {fallback ""}} {
  global k n_cells n_pins
  set c [get_cells -quiet $k/$pat]
  if {[llength $c] == 0 && $fallback ne ""} {
    set c [get_cells -quiet -hierarchical -filter "IS_PRIMITIVE && NAME =~ $k/$fallback"]
  }
  if {[llength $c] == 0} { error "asp floorplan: $k/$pat matched no cell" }
  if {$fallback eq "" && [llength $c] != 1} {
    error "asp floorplan: $k/$pat matched [llength $c] cells, not 1"
  }
  add_cells_to_pblock $pb $c
  incr n_cells [llength $c]
  incr n_pins
}
set k level0_i/ulp/toy_kernel/inst
set n_cells 0
set n_pins 0
set want 52
set pb [get_pblocks -quiet pblock_dynamic_SLR0]
if {[llength $pb] != 1} { error "asp floorplan: pblock pblock_dynamic_SLR0 not found" }
asp_fp_pin $pb load_0
asp_fp_pin $pb x_store_0
asp_fp_pin $pb asp_fp_rst_stage_slr0
asp_fp_pin $pb control_s_axi_U
asp_fp_pin $pb __tapa_fsm_unit
asp_fp_pin $pb axi_crossbar_2x1__src
asp_fp_pin $pb a/inst?0?.unit a/inst?0?.unit/*
asp_fp_pin $pb b/inst?0?.unit b/inst?0?.unit/*
asp_fp_pin $pb e_tail/inst?2?.unit e_tail/inst?2?.unit/*
asp_fp_pin $pb f_0/inst?4?.unit f_0/inst?4?.unit/*
puts "ASP_FLOORPLAN: 10 patterns to pblock_dynamic_SLR0"
set pb [get_pblocks -quiet pblock_dynamic_SLR1]
if {[llength $pb] != 1} { error "asp floorplan: pblock pblock_dynamic_SLR1 not found" }
asp_fp_pin $pb scale_0
asp_fp_pin $pb store_0
asp_fp_pin $pb asp_fp_ctl_scale_0
asp_fp_pin $pb asp_fp_ctl_store_0
asp_fp_pin $pb asp_fp_d1_mix_0
asp_fp_pin $pb asp_fp_d1_scale_0
asp_fp_pin $pb asp_fp_d1_scale_1
asp_fp_pin $pb asp_fp_d1_store_0
asp_fp_pin $pb asp_fp_rst_stage_slr1
asp_fp_pin $pb asp_fp_s1_mix_0
asp_fp_pin $pb asp_fp_s1_scale_0
asp_fp_pin $pb asp_fp_s1_scale_1
asp_fp_pin $pb asp_fp_s1_store_0
asp_fp_pin $pb asp_fp_sc1_mix_0___base__q0
asp_fp_pin $pb asp_fp_sc1_mix_0___n__q0
asp_fp_pin $pb asp_fp_sc1_scale_0___n__q0
asp_fp_pin $pb asp_fp_sc1_scale_1___n__q0
asp_fp_pin $pb asp_fp_sc1_store_0___n__q0
asp_fp_pin $pb a/inst?2?.unit a/inst?2?.unit/*
asp_fp_pin $pb b/inst?2?.unit b/inst?2?.unit/*
asp_fp_pin $pb c/inst?0?.unit c/inst?0?.unit/*
asp_fp_pin $pb e/inst?2?.unit e/inst?2?.unit/*
asp_fp_pin $pb e_tail/inst?0?.unit e_tail/inst?0?.unit/*
asp_fp_pin $pb f_0/inst?2?.unit f_0/inst?2?.unit/*
puts "ASP_FLOORPLAN: 24 patterns to pblock_dynamic_SLR1"
set pb [get_pblocks -quiet pblock_dynamic_SLR2]
if {[llength $pb] != 1} { error "asp floorplan: pblock pblock_dynamic_SLR2 not found" }
asp_fp_pin $pb mix_0
asp_fp_pin $pb scale_1
asp_fp_pin $pb tbl__m_axi
asp_fp_pin $pb d
asp_fp_pin $pb asp_fp_ctl_mix_0
asp_fp_pin $pb asp_fp_ctl_scale_1
asp_fp_pin $pb asp_fp_d2_mix_0
asp_fp_pin $pb asp_fp_d2_scale_1
asp_fp_pin $pb asp_fp_rst_stage_slr2
asp_fp_pin $pb asp_fp_s2_mix_0
asp_fp_pin $pb asp_fp_s2_scale_1
asp_fp_pin $pb asp_fp_sc2_mix_0___base__q0
asp_fp_pin $pb asp_fp_sc2_mix_0___n__q0
asp_fp_pin $pb asp_fp_sc2_scale_1___n__q0
asp_fp_pin $pb b/inst?4?.unit b/inst?4?.unit/*
asp_fp_pin $pb c/inst?2?.unit c/inst?2?.unit/*
asp_fp_pin $pb e/inst?0?.unit e/inst?0?.unit/*
asp_fp_pin $pb f_0/inst?0?.unit f_0/inst?0?.unit/*
puts "ASP_FLOORPLAN: 18 patterns to pblock_dynamic_SLR2"
if {$n_pins != $want} { error "asp floorplan: $n_pins of $want patterns pinned" }
puts "ASP_FLOORPLAN_DONE $n_pins of $want patterns, $n_cells cells"
