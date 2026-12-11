# Floorplan calibration of the N2 link

`fp_1b.py` and `floorplan_l1b.sh` pass these to `asp floorplan solve` as
`--occupancy-from` (this directory) and `--calibration-floorplan` (`floorplan.json`).

| File | What | Origin |
|---|---|---|
| `phys_regions.tsv` | per clock region and SLR: sites, slices used, kernel and platform LUTs of a routed link (`asp fit link`'s output; the only file of it the solver reads) | `dk-skel2` link 4 (the memory-side skeleton: 32 HBM masters, routed, met 300 MHz on the card), its `fit_link/` directory; sha256 `3f5eeed155bf15ec2f39c54f21082c60050d49b0cba7afe27ce58c2cef814470` |
| `floorplan.json` | the floorplan link 4 was built from (its `fp9` solve) | `dk-skel2` link 4 inputs; byte-identical copy (its `inputs` record names the paths of the machine it was solved on: metadata, not read by the solver beyond the platform digest) |

Regenerating them needs that skeleton linked and routed again (Vivado) and `asp fit link` on its
routed checkpoint; they are kept here because the floorplan the N2 link used was solved
against exactly these numbers.
