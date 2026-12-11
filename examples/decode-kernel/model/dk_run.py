"""Run directories of an emulator decoding on its own (executor ``emulator``), prompt
states, and the helpers the scripts and tests share.

:func:`emulator_run` decodes ``steps`` tokens with any emulator of the framework protocol
(dk_emu at either configuration, or the fixture's K0 and K1 constructed on this study's
manifest) and writes a ``system-run`` 1 directory with the manifest's probes, from the
emulator's own taps. Prompt states are written once and passed by file, so two runs from
the same state carry byte-equal ``prompt_state.npz`` (a pair check compares its digest).
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np

from agentsparse.bridge.system import manifest as mf
from agentsparse.bridge.system import rundir
from agentsparse.bridge.system.emulator import load_class

STUDY = Path(__file__).resolve().parents[1]


def _out() -> Path:
    """Run outputs of this study (never inside a tool repository; brief, Limits):
    ``$DK_OUT``, else ``r1/`` under the study's build directory (``study.toml`` ``[build]
    dir``, through the framework's ``study.build_root``)."""
    import os

    env = os.environ.get("DK_OUT", "").strip()
    if env:
        return Path(env).expanduser()
    from agentsparse import study

    return study.build_root(STUDY) / "r1"


OUT = _out()


def manifest(name: str = "system.toml"):
    return mf.load(STUDY / "model" / "systems" / name)


def emulator(m, **kw):
    cls, _, _ = load_class(m.emulator, m.root)
    return cls(m, **kw)


def fixture_dir() -> Path:
    """The framework checkout's tinydec fixture (K0, K1)."""
    import agentsparse

    return Path(agentsparse.__file__).resolve().parents[1] / "tests/fixtures/system/tinydec"


def fixture_k0_class():
    cls, _, _ = load_class("model/tinydec_emu.py:TinyDecEmulator", fixture_dir())
    return cls


def fixture_k1_module():
    name = "_dk_tinydec_k1"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, fixture_dir() / "kernel_k1.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return sys.modules[name]


def prompt_tokens(seed: int, vocab: int, n: int | None = None) -> list[int]:
    """A seeded prompt: ``n`` tokens (default 12 + seed % 21)."""
    rng = np.random.default_rng([seed, 0x5052])
    n = 12 + seed % 21 if n is None else n
    return [int(t) for t in rng.integers(0, vocab, size=n)]


def write_state(path: Path, state: dict) -> Path:
    rundir.write_prompt_state(path, state)
    return path


def emulator_run(emu, m, state_file: Path, steps: int, out: Path, *, kernel: str,
                 kernel_file: Path | None = None, taps: bool = True) -> Path:
    """Decode ``steps`` tokens with ``emu`` from the prompt state in ``state_file`` and
    write the run directory ``out`` (module docstring): every probe the manifest declares
    that the emulator's own taps give (histories, quantiser taps, zero points, the head's
    codes, the token fed and the top-2 logits, values)."""
    state = rundir.read_prompt_state(state_file)
    L = m.layers
    lp, hp = m.teacher("layer"), m.teacher("head")
    hps = m.histories()
    hist = [{p.name: np.asarray(state[m.history_key(p)][ly]) for p in hps} for ly in range(L)]
    pos0, tok = int(state["position"]), int(state["token"])
    zpr = {q.zero_point_probe: q.name for q in m.quantisers.values() if q.zero_point_probe}
    layer_taps = [p for p in m.probes if p.index == ("step", "layer") and not p.history
                  and p is not lp and (p.cls == "quantiser" or p.name in zpr
                                       or p.role == "values")] if taps else []
    head_taps = [p for p in m.probes if p.index == ("step",) and p is not hp]
    if not taps:
        head_taps = [p for p in head_taps if not p.optional]
    arr = {p.name: np.zeros(m.array_shape(p, steps), dtype=p.dtype)
           for p in [lp, hp, *hps, *layer_taps, *head_taps]}
    pick = getattr(emu, "pick", lambda lg: int(np.argmax(lg)))

    def tap_value(p, taps_):
        if p.role == "values":
            return taps_[p.quantiser].value
        if p.name in zpr:
            return taps_[zpr[p.name]].z().reshape(-1)[0]
        return taps_[p.quantiser].codes

    for s in range(steps):
        h = emu.run_embed(tok)
        arr[lp.name][s, 0] = h
        for ly in range(L):
            fed = hist[ly] if len(hps) > 1 else hist[ly][hps[0].name]
            o = emu.run_layer(ly, h, fed, pos0 + s)
            for p in hps:
                new = o.taps[p.quantiser].codes.astype(p.dtype)
                arr[p.name][s, ly] = new
                hist[ly][p.name] = np.concatenate([hist[ly][p.name], new[None]])
            for p in layer_taps:
                arr[p.name][s, ly] = np.asarray(tap_value(p, o.taps)).reshape(m.shape_of(p))
            h = o.value
            arr[lp.name][s, ly + 1] = h
        oh = emu.run_head(h)
        logits = np.asarray(oh.value)
        t = pick(logits)
        for p in head_taps:
            if p.role == "token_fed":
                arr[p.name][s] = tok
            elif p.role == "top2_ids" or p.role == "top2_values":
                rest = np.delete(np.arange(len(logits)), t)
                second = int(rest[pick(logits[rest])])
                arr[p.name][s] = ([t, second] if p.role == "top2_ids"
                                  else logits[[t, second]])
            else:
                arr[p.name][s] = np.asarray(tap_value(p, oh.taps)).reshape(m.shape_of(p))
        arr[hp.name][s] = t
        tok = t
    kf = Path(kernel_file) if kernel_file else Path(sys.modules[type(emu).__module__].__file__)
    guards = {}
    for g in m.guards:
        hpg = next(p for p in hps if p.region == g.region)
        guards[g.region] = np.asarray(state[m.history_key(hpg)]).copy()
    return rundir.write(out, m, executor="emulator", steps=steps, probes=arr,
                        prompt_state=state_file, guards_after=guards,
                        kernel={"name": kernel, "sha256": rundir.sha256_file(kf)},
                        prompt_source="dk_emu prefill of a seeded prompt",
                        workload=f"{Path(out).parent.name}/{Path(out).name}")


__all__ = ["OUT", "STUDY", "emulator", "emulator_run", "fixture_dir", "fixture_k0_class",
           "fixture_k1_module", "manifest", "prompt_tokens", "write_state"]
