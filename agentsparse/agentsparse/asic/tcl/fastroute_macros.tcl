# Global-routing setup for designs with FakeRAM macros (FASTROUTE_TCL): the ORFS default,
# except that every layer keeps 70 % of its tracks instead of 50 %. A FakeRAM macro has all
# its signal pins on one edge (a 2**7 x 128 dual-port macro: 530 pins on 85 um), and with
# half the tracks withheld the escape from that edge overflows global routing even with
# the core three quarters empty (measured, GRT-0118).
set_global_routing_layer_adjustment $::env(MIN_ROUTING_LAYER)-$::env(MAX_ROUTING_LAYER) 0.3
set_routing_layers -signal $::env(MIN_ROUTING_LAYER)-$::env(MAX_ROUTING_LAYER)
set_macro_extension 2
