"""Determinism: the emulator's tensors, images and short runs at toy-A, toy-B,
toy-B-a4 and toy-D reproduce the digests in `model/dk_golden_digests.json` (written once under the
`asparse-hw` interpreter). Running this file under a second interpreter (the CI venv,
Python 3.11, another NumPy) checks the two give the same bits.

Regenerate (only after a deliberate arithmetic change, with the study's design log entry):
``PYTHONPATH=<framework checkout> python model/test_dk_determinism.py --write``
"""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
from pathlib import Path

GOLDEN = Path(__file__).with_name("dk_golden_digests.json")
STEPS = 8


def _digests() -> dict[str, str]:
    import numpy as np

    import dk_pack
    import dk_run as R
    import dk_standin as S
    from agentsparse.bridge.system import rundir

    out: dict[str, str] = {}

    def probes(path: Path, tag: str) -> None:
        run = rundir.open_run(path)
        for name in sorted(run.doc["probes"]):
            out[f"{tag}/{name}"] = rundir.array_digest(run.probe(name))

    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        m = R.manifest("system.toml")
        dk = R.emulator(m)
        st = dk.prefill(R.prompt_tokens(1, 512))
        for k in sorted(st):
            out[f"toyA/state/{k}"] = rundir.array_digest(np.asarray(st[k]))
        sf = R.write_state(d / "a.npz", st)
        probes(R.emulator_run(dk, m, sf, STEPS, d / "a", kernel="dk toy-A").parent, "toyA/emu")
        for name, bits, tag, steps in (("system_toyB.toml", 8, "toyB", STEPS),
                                       ("system_toyB_a4.toml", 4, "toyB_a4", STEPS),
                                       ("system_toyD.toml", 8, "toyD", 2)):
            m = R.manifest(name)
            emu = R.emulator(m)
            if tag != "toyB_a4":
                h = hashlib.sha256()
                for k in sorted(emu.t):
                    h.update(k.encode() + rundir.array_digest(np.asarray(emu.t[k])).encode())
                out[f"{tag}/tensors"] = h.hexdigest()
            images, _ = dk_pack.pack(emu.t, emu.cfg)
            for k in sorted(images):
                out[f"{tag}/image/{k}"] = hashlib.sha256(images[k]).hexdigest()
            st = emu.prefill(R.prompt_tokens(1, 512))
            sf = R.write_state(d / f"{tag}.npz", st)
            probes(R.emulator_run(emu, m, sf, steps, d / f"{tag}e", kernel="dk").parent,
                   f"{tag}/emu")
            probes(S.write_run(images, emu.cfg, bits, m, sf, steps, d / f"{tag}s").parent,
                   f"{tag}/standin")
    return out


def test_digests_match_the_golden_file():
    golden = json.loads(GOLDEN.read_text())
    now = _digests()
    assert now.keys() == golden.keys()
    differ = sorted(k for k in now if now[k] != golden[k])
    assert not differ, f"differs from {GOLDEN.name} ({sys.version.split()[0]}): {differ}"


def test_emulator_and_stand_in_equal_in_the_golden_runs():
    g = json.loads(GOLDEN.read_text())
    for tag in ("toyB", "toyB_a4", "toyD"):
        emu = {k.split("/")[-1]: v for k, v in g.items() if k.startswith(f"{tag}/emu/")}
        stand = {k.split("/")[-1]: v for k, v in g.items() if k.startswith(f"{tag}/standin/")}
        assert emu == stand


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    if "--write" in sys.argv:
        GOLDEN.write_text(json.dumps(_digests(), indent=1, sort_keys=True) + "\n")
        print(f"wrote {GOLDEN}")
