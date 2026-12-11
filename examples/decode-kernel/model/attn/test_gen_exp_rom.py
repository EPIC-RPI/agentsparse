"""The committed exponent-table header is the one model/gen_exp_rom.py writes now."""

import gen_exp_rom


def test_exp_rom_header_is_current():
    assert gen_exp_rom.HEADER.read_text() == gen_exp_rom.text(), (
        "hw/rtl/gen/exp_rom.svh is stale: run python model/gen_exp_rom.py")
