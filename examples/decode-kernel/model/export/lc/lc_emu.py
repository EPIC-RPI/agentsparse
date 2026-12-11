"""The kernel's sparse l1b emulator bound to the long-context card calls: one
class a call, as the kernel's DkEmulatorSparseL1b is bound to its 2,048-token call (F24). The
arithmetic is the kernel's DkEmulatorUnitL1b unchanged; only SPARSE (prompt length, budget,
capacity) differs. Used by lc/system_l1b_<call>.toml."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import dk_emu  # noqa: E402
import dk_pack  # noqa: E402

STEPS = 8


def _bound(n: int, bud: str):
    class C(dk_emu.DkEmulatorUnitL1b):
        SPARSE = {"n_prompt": n, "tiers": dk_pack.BUDGETS[bud], "capacity": n + STEPS}
    C.__name__ = C.__qualname__ = f"DkEmulatorSparseL1b_{n}_{bud}"
    return C


DkEmulatorSparseL1b_4096_B70 = _bound(4096, "B70")
DkEmulatorSparseL1b_16384_B70 = _bound(16384, "B70")
DkEmulatorSparseL1b_4096_B140 = _bound(4096, "B140")
DkEmulatorSparseL1b_16384_B140 = _bound(16384, "B140")
