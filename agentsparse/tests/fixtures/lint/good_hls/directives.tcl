# Tuning for the Vitis flow, by loop label; the core stays free of vendor pragmas.
set_directive_pipeline -II 1 gate_stage/gate_loop
set_directive_loop_tripcount -min 1 -max 256 gate_stage/gate_loop
