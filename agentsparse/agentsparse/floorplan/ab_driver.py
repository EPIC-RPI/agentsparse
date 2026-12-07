"""Run AutoBridge's floorplanner on a device built from a calibrated platform model.

Runs in AutoBridge's own interpreter (``asp floorplan solve`` starts it with ``python -I``),
so it imports nothing of agentsparse and keeps to the Python AutoBridge runs on (3.8+)::

    python -I ab_driver.py <device.json> <config.json> <result.json>

``device.json`` (``agentsparse.floorplan.solve.device_model``): the clock-region grid and
each region's free LUT, FF, BRAM, URAM and DSP. AutoBridge knows two parts by built-in
tables (U250, U280 of the 2019.2/2020.1 shells); its device manager is replaced here so
every board name gets this device, the part check passes for any part the model names,
and no area is taken a second time for the platform (the calibration already left out
what the platform's logic holds, DDR controllers included).
"""

import json
import sys
from collections import defaultdict

RESOURCES = ("LUT", "FF", "BRAM", "URAM", "DSP")


def install(dev):
    import autobridge.main as ab_main
    from autobridge.Device import DeviceManager as dm

    grid = defaultdict(lambda: defaultdict(dict))
    for x in range(dev["cols"]):
        for y in range(dev["rows"]):
            grid[x][y] = dict(dev["cr_area"].get(f"{x},{y}", dict.fromkeys(RESOURCES, 0)))
    total = {k: sum(grid[x][y][k] for x in range(dev["cols"]) for y in range(dev["rows"]))
             for k in RESOURCES}

    class DeviceCalibrated(dm.DeviceU280):
        NAME = "CALIBRATED"
        FPGA_PART_NAME = dev.get("part") or "unknown"
        SLR_NUM = dev["autobridge_slr_num"]
        ACTUAL_SLR_NUM = dev["slrs"]
        CR_NUM_HORIZONTAL = dev["cols"]
        CR_NUM_VERTICAL = dev["rows"]
        CR_NUM_VERTICAL_PER_SLR = dev["rows_per_slr"]
        CR_AREA = grid
        TOTAL_AREA = total

        def _getVitisRegions(self, ddr_list, is_vitis_enabled):
            return []  # the platform's logic is already out of CR_AREA

    def init(self, board_name, ddr_list=(), is_vitis_enabled=False):
        self.board = DeviceCalibrated([], is_vitis_enabled)

    dm.DeviceManager.__init__ = init
    ab_main.is_device_supported = lambda config: True
    ab_main.get_board_num = lambda config: "CALIBRATED"
    return total


def install_allowed(allowed):
    """``asp floorplan solve --pin TASKS=SLOT|SLOT``: keep each named vertex in one of its
    allowed slots, ``[slr, half]`` (half -1: either), by forbidding every other leaf of
    AutoBridge's partition, (y1, y2[, x]) with SLR = 2 y1 + y2, a linear constraint each."""
    if not allowed:
        return
    import autobridge.Floorplan.EightWayPartition as ew
    import autobridge.Floorplan.FourWayPartition as fw
    from mip import xsum

    def bit(var, b):
        return (1 - var) if b else var

    def forbid(m, v, halves, y1, y2, x):
        ok = {tuple(a) for a in allowed[v.name]}
        for slr in range(4):
            for h in ((0, 1) if halves else (None,)):
                if (slr, -1) in ok or (slr, h) in ok:
                    continue
                terms = [bit(y1[v], slr // 2), bit(y2[v], slr % 2)]
                if h is not None:
                    terms.append(bit(x[v], h))
                m += xsum(terms) >= 1

    eight, four = ew._add_pre_assignment, fw._add_pre_assignment

    def pre8(m, v_list, slot_to_idx, pre_assignments, v2var_x, v2var_y1, v2var_y2):
        eight(m, v_list, slot_to_idx, pre_assignments, v2var_x=v2var_x, v2var_y1=v2var_y1,
              v2var_y2=v2var_y2)
        for v in v_list:
            if v.name in allowed:
                forbid(m, v, True, v2var_y1, v2var_y2, v2var_x)

    def pre4(m, v_list, slot_to_idx, pre_assignments, v2var_y1, v2var_y2):
        four(m, v_list, slot_to_idx, pre_assignments, v2var_y1=v2var_y1, v2var_y2=v2var_y2)
        for v in v_list:
            if v.name in allowed:
                forbid(m, v, False, v2var_y1, v2var_y2, None)

    ew._add_pre_assignment, fw._add_pre_assignment = pre8, pre4


def main(argv):
    if len(argv) != 4:
        print(__doc__)
        return 2
    with open(argv[1]) as f:
        dev = json.load(f)
    with open(argv[2]) as f:
        config = json.load(f)
    total = install(dev)
    install_allowed(config.get("asp_allowed_slots") or {})
    print("calibrated device: {} x {} clock regions, {} SLRs, free {}".format(
        dev["cols"], dev["rows"], dev["slrs"], json.dumps(total)))
    from autobridge.main import annotate_floorplan

    result = annotate_floorplan(config)
    with open(argv[3], "w") as f:
        json.dump(result, f, indent=1)
    print("AGENTSPARSE_AUTOBRIDGE", result.get("floorplan_status"))
    return 0 if result.get("floorplan_status") == "SUCCEED" else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
