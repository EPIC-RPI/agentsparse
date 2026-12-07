Generic-gate netlists (yosys `synth -flatten; abc -g AND,NAND,OR,NOR,XOR,XNOR,ANDNOT,ORNOT,MUX`,
attributes stripped) of three cells of the hardware framework's open cell library
(`mul_trunc6`, `mul_exact_p2` with its two pipeline registers, `mul_cmp42` at K = 4) and of
`acc_state`, a deliberately stateful accumulator the emulator must refuse. `twins.py` holds
the twins the tests name. Used by `tests/test_netlist.py`; no yosys is needed to run them.
