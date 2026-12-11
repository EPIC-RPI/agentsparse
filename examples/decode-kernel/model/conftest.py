"""Shared fixtures of the emulator tests (NumPy only; run under the `asparse-hw`
environment, or any Python 3.11+ with NumPy and the framework checkout on PYTHONPATH)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

MODEL = Path(__file__).resolve().parent
if str(MODEL) not in sys.path:
    sys.path.insert(0, str(MODEL))

import dk_pack  # noqa: E402
import dk_run as R  # noqa: E402


@pytest.fixture(scope="session")
def toya():
    m = R.manifest("system.toml")
    return m, R.emulator(m)


@pytest.fixture(scope="session")
def toyb():
    m = R.manifest("system_toyB.toml")
    emu = R.emulator(m)
    images, index = dk_pack.pack(emu.t, emu.cfg)
    return m, emu, images, index


@pytest.fixture(scope="session")
def toyb_a4():
    m = R.manifest("system_toyB_a4.toml")
    emu = R.emulator(m)
    images, _ = dk_pack.pack(emu.t, emu.cfg)
    return m, emu, images


@pytest.fixture(scope="session")
def toyd():
    m = R.manifest("system_toyD.toml")
    emu = R.emulator(m)
    images, index = dk_pack.pack(emu.t, emu.cfg)
    return m, emu, images, index
