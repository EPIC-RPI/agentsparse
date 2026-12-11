# Repeat link against the bitstream on the card

Link directory: `<relink>/work/link_1b_n2`. Bands: clock >= 298.0 MHz, post-route phys_opt WNS in (-0.25, 0.1) ns, routed utilisation within 1 %.

| quantity | original | repeat | verdict |
|---|---|---|---|
| fp/apply/asp_floorplan/preplace.tcl | 1eeeb5556147293d | 1eeeb5556147293d | same |
| fp/apply/hdl/dk_top.v | b7dbcbb489ee231c | b7dbcbb489ee231c | same |
| kernel clock chosen by v++, MHz | 299.8 | 299.3 | within band |
| WNS after route, ns | -0.093 | -0.008 | n/a |
| WNS of the bitstream's netlist, ns | -0.002 | -0.008 | within band |
| routed CLB LUTs | 588064.0 | 588064.0 | within band |
| routed CLB Registers | 695261.0 | 695261.0 | within band |
| routed Block RAM Tile | 552.5 | 552.5 | within band |
| routed DSPs | 874.0 | 874.0 | within band |
| xclbin sha256 (never expected equal) | fe78d8d2... | 2f398a647f175280 | n/a |

Overall: SAME RESULT (by these bands; the card evidence set is the rest of the proof, RELINK.md).
