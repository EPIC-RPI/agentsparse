"""Configurations of the decode-kernel emulator (contract.md section 4).

One table per configuration name; everything else (row beats, port beats, the K/V word)
is derived here from it, so the emulator, the packer, the stand-in kernel and the tests
read one source. The hardware parameters of `model/config.py` (rendered into
`hw/*/gen/params.*`) stay the worked example's until the kernel's first HLS task exists:
the kernel's values move there then (the study's design log, 2026-11-26 R1 entry).

- ``toy-A``: the framework fixture tinydec's dimensions and arithmetic (int8 per-row
  weights, int8 per-token activations, fp-library norm and softmax); it exists to tie
  the emulator to the framework's reference K0.
- ``toy-B``: the same dimensions with the kernel's arithmetic (contract section 6.1).
- ``toy-D``: what toy-B cannot reach (a review): width 512 and MLP 1,024 (wide
  accumulators), ``HEAD_DIM = 64`` (the attention unit's), ``P = 3`` (rows the port count
  does not divide, so padding rows), and the K/V append as image bytes (two's-complement
  values, whole ``sv`` beats, the 4 KiB split; contract 3.5 as revised in K1), and with
  ``STRESS`` its export makes block accumulators wide (see `dk_emu.make_tensors`). toy-C of
  contract C20 keeps ``P = 2`` for the hardware toy; toy-D differs from it only in ``P``.
- ``l1b``: Llama-3.2-1B dimensions; weights only when given (``DkEmulator(tensors=)``, the
  export of `dk-export`; A2).

``HAD`` (A2, the published recipe's online Hadamard, `dk-export` recipe.md D1): the
down projection's input passes through the normalised Walsh-Hadamard transform of length
``D_FF`` (op ``had``, contract 6.1). On at ``toy-B``, ``toy-D`` and ``l1b``; off at
``toy-A``, which is the framework fixture's model. ``ROPE_SCALE`` (A2, recipe.md D3): Llama
3's rotary frequency scaling ``(factor, low, high, original context)``; ``l1b`` only.

``HADQ`` (2026-11-28, the project lead's decision; `dk-elem` d_hadq): the transform is computed
in fixed point and fused with the down projection's quantiser (op ``down_in_hadq``,
contract 6.1): the SwiGLU output scaled by ``2^F`` per layer (``F`` the tensors' ``hq_f``,
calibrated), rounded half away from zero to ``HQ_W``-bit two's complement, the butterflies
in integers with full growth, the codes from the integer reciprocal ``M`` with ``HQ_MQ``
fraction bits. ``HADQ = 0`` keeps the float ``had`` then ``down_in_quant`` (selectable until
the swap is proven in RTL).
"""

from __future__ import annotations

from dataclasses import dataclass, field

#: the model dimensions and build parameters per configuration (contract section 4)
TABLE: dict[str, dict[str, float | int]] = {
    "toy-A": {"L": 2, "D_MODEL": 64, "D_FF": 128, "N_HEADS": 4, "N_KV": 2, "HEAD_DIM": 16,
              "VOCAB": 512, "MAX_POS": 2048, "RMS_EPS": 1e-5, "ROPE_THETA": 10000.0},
    "toy-B": {"L": 2, "D_MODEL": 64, "D_FF": 128, "N_HEADS": 4, "N_KV": 2, "HEAD_DIM": 16,
              "VOCAB": 512, "GROUP": 32, "P": 2, "BEAT_W": 256, "M_W": 16, "E_W": 8,
              "ACC_W": 48, "W_E": 16, "T": 16, "MAX_POS": 2048, "RMS_EPS": 1e-5,
              "ROPE_THETA": 10000.0, "HAD": 1, "HADQ": 1, "HQ_W": 24, "HQ_MQ": 8},
    "toy-D": {"L": 2, "D_MODEL": 512, "D_FF": 1024, "N_HEADS": 8, "N_KV": 2, "HEAD_DIM": 64,
              "VOCAB": 512, "GROUP": 32, "P": 3, "BEAT_W": 256, "M_W": 16, "E_W": 8,
              "ACC_W": 48, "W_E": 16, "T": 16, "MAX_POS": 4096, "RMS_EPS": 1e-5,
              "ROPE_THETA": 10000.0, "HAD": 1, "HADQ": 1, "HQ_W": 24, "HQ_MQ": 8, "STRESS": 1, "SIGMA_LOG2": -16,
              # directed value-scale bases: layer 0 KV head 1 drives sv to its upper clamp
              # (65,535), layer 1 KV head 0 to its lower clamp (1); contract P10
              "SIGMA_LOG2_AT": ((0, 1, -23), (1, 0, -3))},
    # l1b: RMS_EPS, ROPE_THETA and the rotary scaling as the published export's
    # params.json gives them (dk-export recipe.md 2.6, 2.7; A2)
    "l1b": {"L": 16, "D_MODEL": 2048, "D_FF": 8192, "N_HEADS": 32, "N_KV": 8,
            "HEAD_DIM": 64, "VOCAB": 128256, "GROUP": 32, "P": 22, "BEAT_W": 256,
            "M_W": 16, "E_W": 8, "ACC_W": 48, "W_E": 16, "T": 16, "MAX_POS": 65536,
            "RMS_EPS": 1e-5, "ROPE_THETA": 500000.0, "HAD": 1, "HADQ": 1, "HQ_W": 24, "HQ_MQ": 8,
            "ROPE_SCALE": (32.0, 1.0, 4.0, 8192),
            # the HBM binding (dk_pack.hbm_map): m2 since 2026-11-28 (the floorplan work)
            "HBM_MAP": "m2"},
}

#: matrix ids of the weight row header (contract section 3.3, S1 `lin4 RUN` arg0)
MATRIX = {"qkv": 0, "o": 1, "gu": 2, "down": 3, "head": 4}


@dataclass(frozen=True)
class Config:
    """One configuration with its derived values."""

    name: str
    p: dict[str, float | int] = field(repr=False)

    def __getattr__(self, k: str):
        try:
            return self.p[k]
        except KeyError:
            raise AttributeError(k) from None

    # .. derived (contract sections 3.3, 3.6, 3.7, 4) ................................

    @property
    def G_Q(self) -> int:
        return self.N_HEADS // self.N_KV

    @property
    def QKV_ROWS(self) -> int:
        """Rows of the fused qkv matrix: per KV head its G_Q query heads, k, v (C4)."""
        return (self.G_Q + 2) * self.HEAD_DIM * self.N_KV

    @property
    def KV_WORD(self) -> int:
        """Elements of one appended K/V entry per KV head as the history probe holds it:
        ``[sv, k[0..HEAD_DIM), v[0..HEAD_DIM)]`` (the append word S17's fields)."""
        return 1 + 2 * self.HEAD_DIM

    @property
    def KVTAB_STRIDE(self) -> int:
        """Bytes per (layer, KV head) entry of `kvtab` (contract 3.7 and section 4 as
        revised in R1b): 96 + 8 HEAD_DIM + 32 (3.7's 32 free bytes); 256 at HEAD_DIM 16,
        640 at 64."""
        return 96 + 8 * self.HEAD_DIM + 32

    @property
    def RAW_PAGE(self) -> int:
        """Bytes of one raw K/V page: ``[sv: T x u16][keys: T x HD][values: T x HD]``."""
        return 2 * self.T + 2 * self.T * self.HEAD_DIM

    def row_beats(self, d_in: int, head: bool = False) -> int:
        """Words of one weight row (contract 3.3): header, mantissas, codes; head rows:
        header, hi words, lo words."""
        bw = self.BEAT_W
        if head:
            return 1 + 2 * d_in * 4 // bw
        groups = d_in // self.GROUP
        return 1 + -(-groups * self.M_W // bw) + d_in * 4 // bw

    def matrices(self) -> list[tuple[str, int, int, bool]]:
        """``(name, rows, d_in, head)`` of one layer's matrices in execution order."""
        return [("qkv", self.QKV_ROWS, self.D_MODEL, False),
                ("o", self.D_MODEL, self.N_HEADS * self.HEAD_DIM, False),
                ("gu", 2 * self.D_FF, self.D_MODEL, False),
                ("down", self.D_MODEL, self.D_FF, False)]

    def padded(self, rows: int) -> int:
        return -(-rows // self.P) * self.P

    def port_beats(self) -> dict[str, int]:
        """Beats a port reads per token per matrix kind (layer matrices per layer) and in
        total (contract 3.6)."""
        out: dict[str, int] = {}
        for name, rows, d_in, head in self.matrices():
            out[name] = self.padded(rows) // self.P * self.row_beats(d_in, head)
        out["head"] = self.padded(self.VOCAB) // self.P * self.row_beats(self.D_MODEL, True)
        out["layer"] = sum(out[n] for n, *_ in self.matrices())
        out["total"] = self.L * out["layer"] + out["head"]
        return out


def get(name: str) -> Config:
    if name not in TABLE:
        raise KeyError(f"configuration {name!r}: one of {', '.join(TABLE)}")
    return Config(name, dict(TABLE[name]))


def from_manifest_name(system_name: str) -> tuple[Config, int]:
    """``(config, activation bits)`` from a manifest's ``[system] name``:
    ``decode-kernel-<toyA|toyB|toyD|l1b>[-a4]`` (one manifest per activation mode, the kernel study's question log, F4)."""
    parts = system_name.split("-")
    if len(parts) < 3 or parts[:2] != ["decode", "kernel"]:
        raise ValueError(f"manifest name {system_name!r}: expected "
                         "decode-kernel-<toyA|toyB|toyD|l1b>[-a4]")
    key = {"toyA": "toy-A", "toyB": "toy-B", "toyD": "toy-D", "l1b": "l1b"}.get(parts[2])
    if key is None or parts[3:] not in ([], ["a4"]):
        raise ValueError(f"manifest name {system_name!r}: configuration {parts[2:]!r}")
    return get(key), (4 if parts[3:] == ["a4"] else 8)


def manifest_dims(cfg: Config) -> dict[str, int]:
    """The ``[system] dims`` a manifest of this configuration declares."""
    d = {"layers": cfg.L, "d_model": cfg.D_MODEL, "kv_heads": cfg.N_KV,
         "head_dim": cfg.HEAD_DIM, "d_ff": cfg.D_FF, "vocab": cfg.VOCAB}
    if cfg.name != "toy-A":
        d.update(n_heads=cfg.N_HEADS, g_q=cfg.G_Q)
    return d


__all__ = ["MATRIX", "TABLE", "Config", "from_manifest_name", "get", "manifest_dims"]
