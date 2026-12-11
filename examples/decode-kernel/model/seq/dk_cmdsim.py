"""The kernel at the command level: the reference sequencer's commands driving the
emulator's own ops through the contract's streams (part 3).

Each unit is a small Python object that executes its commands as generators: a command
asks for one frame of a named stream (``yield "stream"``), computes with the emulator's
op for that unit, and writes whole frames to its output streams. The streams are the
contract's (2.2: S3 ``emb_h``, S4 ``h``, ..., S37 ``rope_rd``); a frame is one value (a
vector, a codes frame with its zero point, a row block, a scale word). The dataflow
scheduler runs every unit whose next read has a frame waiting, so the order in which
`dk_seq` writes commands, the streams each unit reads and writes, and the barriers are
all exercised: a command whose input never comes is a deadlock, reported with the
waiting units; a frame left on a stream at a barrier (other than ``xs``, 2.2) is an error.

What it shows: driving the emulator's ops in the order of :func:`dk_seq.phase_cmds`
reproduces the emulator's own forward pass (`Emulator.run_layer` / `run_head`, the
framework's entry points) bit for bit on toy-A, toy-B and toy-D: every token, every block
input, every quantiser's codes and zero point, the appended K/V codes
(`model/test_cmdsim.py`). The ops are the emulator's methods, called inside the
emulator's own ``_enter``/``_leave`` so its quantisers round exactly as in a layer call;
where an emulator method spans two units (the ``*_proj`` ops: ``lin`` then ``row_scale``,
contract 6.1), the unit calls the emulator's module function for its half (``lin_acc``'s
product with the emulator's own weight matrices, ``row_scale``).

Not modelled: bit layouts of the stream words (the HLS bench and the C++ kernel check
those), timing, the memory tasks' bursts (``w_rd`` sends a frame naming its base and
beats, which ``lin4`` checks against the layout of 3.6), the attention unit's own
arithmetic (the emulator's dense ``attend``, P5, stands for it).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field, replace

import numpy as np

import dk_seq as S
import seq_table as T

f32 = np.float32


class Deadlock(RuntimeError):
    pass


@dataclass
class Frame:
    v: object
    meta: dict = field(default_factory=dict)


# .. ops adapters: one per emulator class ...........................................

class OpsB:
    """toy-B / toy-D (`DkEmulator`)."""

    def __init__(self, emu, cfg):
        self.e, self.cfg = emu, cfg
        self.t = emu.t

    def embed(self, tok):
        return self.e.embed_row(tok)

    def gain(self, row):
        return self.t["gain"][row]

    def norm(self, x, g):
        return self.e.rmsnorm(x, g)

    def quant(self, site, x):
        name = ["attn_in_quant", "o_in_quant", "mlp_in_quant", "down_in_quant",
                "head_in_quant"][site]
        c, z, s = getattr(self.e, name)(x)
        return c, int(z), s

    def lin(self, m, ly, c, z):
        """lin4's half of the projection ops (contract 6.1 ``lin``)."""
        xd = c.astype(np.int64) - z
        if m == "head":
            return self.t["m_head"].astype(np.int64) * (self.e.w_head @ xd), self.t["e_head"]
        return self.e.wm[f"{m}{ly}"] @ xd, self.t[f"e_{m}{ly}"]

    def rscale(self, acc, s):
        import dk_emu

        a, e = acc
        return dk_emu.row_scale(a, s, e)

    def rope_row(self, pos):
        return self.t["rope"][pos]

    def rope(self, y, row):
        import dk_emu

        cfg = self.cfg
        y = y.reshape(cfg.N_KV, cfg.G_Q + 2, cfg.HEAD_DIM).copy()
        y[:, :cfg.G_Q + 1] = dk_emu.rope_apply(y[:, :cfg.G_Q + 1], row)
        return y.reshape(-1)

    def qkv(self, y, ly):
        """d_qkv's quantisers: per KV head the append word and the frame."""
        cfg = self.cfg
        y = y.reshape(cfg.N_KV, cfg.G_Q + 2, cfg.HEAD_DIM)
        q, k, v = y[:, :cfg.G_Q], y[:, cfg.G_Q], y[:, cfg.G_Q + 1]
        kc = self.e.k_quant(k, ly)
        vc, svv = self.e.v_quant(v, ly)
        sv = self.e.sv_quant(svv)
        qc, kappa = self.e.q_quant(q, ly)
        appends = [{"k_new": kc[j], "v_new": vc[j], "sv_new": sv[j]} for j in range(cfg.N_KV)]
        frames = [(np.asarray(qc[j]), kappa[j]) for j in range(cfg.N_KV)]
        return appends, frames, [self.t["sigma"][ly, j] for j in range(cfg.N_KV)], qc

    def attend(self, frame, hist_j, ly, j):
        import dk_emu

        qc, kappa = frame
        if type(self.e).__name__ == "DkEmulatorUnit":
            # the attention unit's arithmetic (the emulator's own attend: attend_frame on the
            # tail-only image), on head j's history given to every head of its call
            KV = self.cfg.N_KV
            hist = {k: np.repeat(np.asarray(v)[:, None], KV, axis=1)
                    for k, v in hist_j.items()}
            acc, den = self.e.attend(np.repeat(np.asarray(qc)[None], KV, axis=0),
                                     np.repeat(np.asarray(kappa)[None], KV), hist)
            return acc[0], den[0]
        words = np.concatenate([np.asarray(hist_j["sv_new"])[:, None].astype(np.int64),
                                np.asarray(hist_j["k_new"]).astype(np.int64),
                                np.asarray(hist_j["v_new"]).astype(np.int64)], axis=1)
        return dk_emu.attend_dense(qc, kappa, words, self.cfg.HEAD_DIM)

    def anorm(self, outs, sigmas, ly):
        import dk_emu

        return np.concatenate([dk_emu.attn_norm(a, d, sg).reshape(-1)
                               for (a, d), sg in zip(outs, sigmas)])

    def swiglu(self, y):
        return self.e.swiglu(y[0::2], y[1::2])

    def hadq(self, x, ly):
        c, z, s = self.e.down_in_hadq(x, ly)
        return c, int(z), s

    def had(self, x):
        import dk_emu

        return self.e.had(x) if hasattr(self.e, "had") else dk_emu.had(x)

    def add(self, a, b):
        return self.e.add(a, b)

    def argmax(self, y):
        return self.e.argmax(y)


class OpsA(OpsB):
    """toy-A (`DkToyA`, the framework fixture's arithmetic): no zero point, the
    projections carry their scale (lin4 hands its codes on, d_rscale calls the fixture's
    ``*_proj`` op), interleaved rotary pairs, float queries, the fixture's whole-layer
    softmax attention (one engine frame takes its own heads' rows of it)."""

    def __init__(self, emu, cfg):
        self.e, self.cfg = emu, cfg
        w = emu.w
        g = []
        for ly in w["layers"]:
            g += [ly["attn_norm"], ly["mlp_norm"]]
        self.gains = g + [w["final_norm"]]

    def embed(self, tok):
        return self.e.embed_lookup(tok)

    def gain(self, row):
        return self.gains[row]

    def quant(self, site, x):
        name = ["attn_in_quant", "o_in_quant", "mlp_in_quant", "down_in_quant",
                "head_in_quant"][site]
        c, s = getattr(self.e, name)(x)
        return c, 0, s

    def lin(self, m, ly, c, z):
        return (m, ly, c)

    def rscale(self, acc, s):
        m, ly, c = acc
        e, cfg = self.e, self.cfg
        if m == "qkv":
            q = e.q_proj(c, s, ly).reshape(cfg.N_HEADS, cfg.HEAD_DIM)
            k = e.k_proj(c, s, ly).reshape(cfg.N_KV, cfg.HEAD_DIM)
            v = e.v_proj(c, s, ly).reshape(cfg.N_KV, cfg.HEAD_DIM)
            G = cfg.G_Q
            return np.concatenate([np.concatenate([q[G * j:G * j + G], k[j:j + 1], v[j:j + 1]])
                                   for j in range(cfg.N_KV)]).reshape(-1)
        if m == "o":
            return e.o_proj(c, s, ly)
        if m == "gu":
            out = np.empty(2 * cfg.D_FF, dtype=f32)
            out[0::2], out[1::2] = e.gate_proj(c, s, ly), e.up_proj(c, s, ly)
            return out
        if m == "down":
            return e.down_proj(c, s, ly)
        return e.lm_head(c, s)

    def rope_row(self, pos):
        return pos

    def rope(self, y, pos):
        cfg = self.cfg
        y = y.reshape(cfg.N_KV, cfg.G_Q + 2, cfg.HEAD_DIM).copy()
        for j in range(cfg.N_KV):
            y[j, :cfg.G_Q + 1] = self.e.rope(y[j, :cfg.G_Q + 1], pos)
        return y.reshape(-1)

    def qkv(self, y, ly):
        cfg = self.cfg
        y = y.reshape(cfg.N_KV, cfg.G_Q + 2, cfg.HEAD_DIM)
        kv = self.e.kv_quant(y[:, cfg.G_Q], y[:, cfg.G_Q + 1])        # [2, KV, HD]
        appends = [{"kv_new": kv[:, j]} for j in range(cfg.N_KV)]
        frames = [y[j, :cfg.G_Q].copy() for j in range(cfg.N_KV)]
        return appends, frames, [None] * cfg.N_KV, None

    def attend(self, q_j, hist_all, ly, j):
        cfg = self.cfg
        q = np.zeros((cfg.N_HEADS, cfg.HEAD_DIM), dtype=f32)
        G = cfg.G_Q
        q[G * j:G * j + G] = q_j
        return self.e.attention(q, hist_all).reshape(cfg.N_HEADS, cfg.HEAD_DIM)[G * j:G * j + G]

    def anorm(self, outs, sigmas, ly):
        return np.concatenate([o.reshape(-1) for o in outs]).astype(f32)

    def swiglu(self, y):
        return self.e.silu_mul(y[0::2], y[1::2])

    def add(self, a, b):
        return self.e.add(a, b)

    def argmax(self, y):
        return int(np.argmax(y))


# .. the kernel ...........................................................................

class Kernel:
    """The units, their streams, the scheduler and a sequencer driving them.

    ``state``: the prompt state of ``Emulator.prefill``; ``forced``: tokens fed in forced
    mode; ``refuse``: ``{(unit, k): code}`` makes the ``k``-th command of ``unit`` refuse
    by contract 3.9 (frames read and written, zeros out, that status); ``rule``: ``"run"``
    (this study's refusal rule) or ``"stop"`` (the contract's text: no phase after the
    refusing one; shows the hang)."""

    def __init__(self, emu, cfg, state, *, forced=None, refuse=None, rule="run",
                 table_defect=None):
        self.emu, self.cfg = emu, cfg
        self.ops = OpsA(emu, cfg) if cfg.name == "toy-A" else OpsB(emu, cfg)
        self.forced = list(forced or [])
        self.refuse = dict(refuse or {})
        self.rule = rule
        self.table_defect = table_defect
        self.st = {}                                   # stream -> deque of Frame
        self.L, self.KV = cfg.L, cfg.N_KV
        m = emu.manifest
        self.hist_keys = [p.name for p in m.histories()]
        # per layer, per KV head j, per history probe: the tokens' codes of head j (the
        # per-token arrays carry the KV-head axis first, toy-A's [2, KV, HD] second)
        self.hist = [[{p.name: [np.take(x, j, axis=1 if cfg.name == "toy-A" else 0)
                                for x in np.asarray(state[m.history_key(p)][ly])]
                       for p in m.histories()} for j in range(cfg.N_KV)]
                     for ly in range(cfg.L)]
        self.ram_h = None
        self.lin_x = None
        self.count = {}
        self.probes: dict = {"token": [], "token_fed": [], "top2": [], "block_in": {},
                             "taps": {}, "q_codes": {}}
        self.frames_seen = [0] * cfg.E
        self.engine_left = None
        self.end_tokens = {}

    # streams
    def put(self, name, v, **meta):
        self.st.setdefault(name, deque()).append(Frame(v, meta))

    def has(self, name):
        return bool(self.st.get(name))

    # .. units: each a generator per command; ``x = yield name`` reads one frame ......
    def _op(self, layer, fn, *a):
        self.emu._enter(layer, None, ())
        try:
            return fn(*a)
        finally:
            self.emu._leave(None)

    def unit_gen(self, unit, inst, f, s_now):
        """The generator executing one command word ``f`` (decoded) on ``unit``; returns
        ``(status, value)``."""
        op, ly, a0, a1 = f["op"], f["layer"], f["a0"], f["a1"]
        probe = bool(f["flags"] & T.FLAG_PROBE)
        k = self.count.get((unit, inst), 0)
        self.count[(unit, inst)] = k + 1
        refuse = self.refuse.get((unit, k), 0) if inst == 0 else 0
        o = self.ops
        if unit == "d_embed":
            tok = self.forced[f["step"]] if f["flags"] & T.FLAG_FORCED else a0
            self.put("emb_h", self._op(None, o.embed, tok))
            self.put("pr_tokin", tok)
        elif unit == "d_state":
            if op == 1:
                self.ram_h = (yield "emb_h").v
            elif op == 2:
                self.put("h", self.ram_h)
                if probe:
                    self.put("pr_h", self.ram_h)
            else:
                y = (yield "y_res").v
                self.ram_h = self._op(ly, o.add, self.ram_h, y)
        elif unit == "g_rd":
            self.put("gain_rd", o.gain(a0))
        elif unit == "d_norm":
            x = (yield "h").v
            g = (yield "gain_rd").v
            y = self._op(ly, o.norm, x, g)
            self.put("nq", np.zeros_like(y) if refuse else y)
        elif unit == "d_quant":
            hq = T.hadq(self.cfg)
            f_cmd = (a0 >> 8) & 0xFF                          # HADQ: site 3's F (C byte)
            a0 = a0 & 0xFF if hq else a0
            src = {1: "aq", 3: "mh" if self.cfg.p.get("HAD") and not hq else "mq"}.get(a0, "nq")
            x = (yield src).v
            if hq and a0 == 3:   # d_hadq: the emulator's down_in_hadq with the command's F
                f_emu = int(self.emu.t["hq_f"][ly]) & 0xFF
                if f_cmd != f_emu:
                    raise AssertionError(f"layer {ly}: QUANT site 3 carries F {f_cmd}, the "
                                         f"tensors' hq_f {f_emu}")
                c, z, s = self._op(ly, o.hadq, x, ly)
            else:
                c, z, s = self._op(ly, o.quant, a0, x)
            self.put("xq", c, z=z, site=a0)
            self.put("xs", s, z=z, site=a0)
            if probe:
                self.put("pr_tap", c, z=z, site=a0)
        elif unit == "lin4":
            if op == 1:
                fr = yield "xq"
                self.lin_x = fr
            else:
                m = ["qkv", "o", "gu", "down", "head"][a0]
                bad = self.lin_x.meta["site"] != a0
                for kk in range(self.cfg.P):
                    wb = (yield f"wb_{kk}").v
                    bad = bad or wb != self._wregion(m, ly)
                acc = o.lin(m, ly, self.lin_x.v, self.lin_x.meta["z"])
                if bad:          # 3.9: the frame is still written, its values zero
                    acc = (np.zeros_like(acc[0]), acc[1]) if isinstance(acc[0], np.ndarray) else acc
                self.put("acc", acc, matrix=a0)
                if bad:
                    return T.ST_LIN, 0
        elif unit == "w_rd":
            self.put(f"wb_{inst}", (a0, a1))
            return None
        elif unit == "d_rscale":
            xs = yield "xs"
            acc = yield "acc"
            dest = ["y_qkv", "y_res", "y_gu", "y_logit"][a0]
            ok_site = {0: (0,), 1: (1, 3), 2: (2,), 3: (4,)}[a0]
            y = self._op(ly, o.rscale, acc.v, xs.v)
            if xs.meta["site"] not in ok_site or acc.meta["matrix"] != xs.meta["site"]:
                self.put(dest, np.zeros_like(y))   # 3.9: written, zeros, status 2
                return T.ST_LIN, 0
            self.put(dest, y)
        elif unit == "r_rd":
            self.put("rope_rd", o.rope_row(a0))
        elif unit == "d_rope":
            y = (yield "y_qkv").v
            row = (yield "rope_rd").v
            self.put("qkv_r", self._op(ly, o.rope, y, row))
        elif unit == "d_qkv":
            y = (yield "qkv_r").v
            appends, frames, sig, qc = self._op(ly, o.qkv, y, ly)
            for j in range(self.KV):
                self.put(f"kv_tok_{j}", appends[j], layer=ly, step=f["step"])
            for j in range(self.KV):
                yield f"kv_ack_{j}"
            for j in range(self.KV):
                self.put(f"frame_{j % self.cfg.E}", frames[j], layer=ly, j=j)
                self.put("asig", sig[j])
            if probe:
                self.put("pr_q", qc)
        elif unit == "kv_app":
            fr = yield f"kv_tok_{inst}"
            if fr.meta["layer"] != ly or fr.meta["step"] != f["step"]:
                return T.ST_LIN, 0
            for key, v in fr.v.items():
                self.hist[ly][inst][key].append(np.asarray(v))
            self.put(f"kv_ack_{inst}", 0)
        elif unit == "d_anorm":
            outs, sig = [], []
            for j in range(a1):
                outs.append((yield f"aout_{j % self.cfg.E}").v)
                sig.append((yield "asig").v)
            self.put("aq", self._op(ly, o.anorm, outs, sig, ly))
        elif unit == "d_swiglu":
            y = (yield "y_gu").v
            self.put("mq", self._op(ly, o.swiglu, y))         # S7 (to d_had when HAD)
        elif unit == "d_had":
            x = (yield "mq").v
            self.put("mh", self._op(ly, o.had, x))            # S38 (A2)
        elif unit == "d_argmax":
            y = (yield "y_logit").v
            t = self._op(None, o.argmax, y)
            rest = np.delete(np.arange(len(y)), t)
            t2 = int(rest[self._op(None, o.argmax, y[rest])])
            self.put("pr_tok", (t, t2, y[t], y[t2]))
            return (refuse, t)
        elif unit == "d_probe":
            s = f["step"]
            P = self.probes
            if op == 1:
                P["token_fed"].append((yield "pr_tokin").v)
            elif op == 2:
                P["block_in"][(s, a0)] = (yield "pr_h").v
            elif op == 3:
                fr = yield "pr_tap"
                key = (s, ly) if a0 != 4 else (s, None)
                P["taps"][(a0,) + key] = (fr.v, fr.meta["z"])
            elif op == 4:
                P["q_codes"][(s, a0)] = (yield "pr_q").v
            else:
                t, t2, v1, v2 = (yield "pr_tok").v
                P["token"].append(t)
                P["top2"].append(((t, t2), (v1, v2)))
        return refuse, 0

    def _wregion(self, m, ly):
        pb = self.cfg.port_beats()
        if m == "head":
            return (self.cfg.L * pb["layer"], pb["head"])
        off = {"qkv": 0, "o": pb["qkv"], "gu": pb["qkv"] + pb["o"],
               "down": pb["qkv"] + pb["o"] + pb["gu"]}[m]
        return (ly * pb["layer"] + off, pb[m])

    def engine_gen(self, e):
        """attn[e]: one invocation for the call; ``cfg_frames = attn_frames`` frames, then
        the end-of-call word (C13), after which its rmux and memory tasks report END."""
        for _ in range(self.engine_left):
            fr = yield f"frame_{e}"
            ly, j = fr.meta["layer"], fr.meta["j"]
            hist = self.hist[ly]
            if self.cfg.name == "toy-A":
                n = len(hist[0]["kv_new"])
                h = np.stack([np.stack([hist[jj]["kv_new"][t] for jj in range(self.KV)],
                                       axis=1) for t in range(n)])
                out = self._op(ly, self.ops.attend, fr.v, h, ly, j)
            else:
                out = self._op(ly, self.ops.attend, fr.v, hist[j], ly, j)
            self.put(f"aout_{e}", out)
            self.frames_seen[e] += 1
        self.put(f"eoc_{e}", 1)

    # .. the scheduler ....................................................................
    def run_until_quiet(self, gens):
        """Run ``gens`` (a list of ``[name, generator, waiting_on, result]``) until none
        can move; returns those not finished."""
        moved = True
        while moved:
            moved = False
            for g in gens:
                if g[3] is not None:
                    continue
                while True:
                    try:
                        if g[2] is None:
                            want = next(g[1])
                        elif self.has(g[2]):
                            want = g[1].send(self.st[g[2]].popleft())
                        else:
                            break
                        g[2] = want
                        moved = True
                    except StopIteration as stop:
                        g[3] = ("done", stop.value)
                        moved = True
                        break
        return [g for g in gens if g[3] is None]

    # .. the sequencer ...............................................................
    def call(self, sc: S.Scalars):
        cfg = self.cfg
        sc = sc.filled(cfg)
        if T.hadq(cfg) and not any(sc.hq_f) and "hq_f" in self.emu.t:
            import dk_pack   # the host's scalars from the tensors' F (none given)
            sc = replace(sc, hq_f=tuple(dk_pack.hq_f_scalars(self.emu.t["hq_f"])))
        self.engine_left = sc.attn_frames
        engines = [[f"attn{e}", self.engine_gen(e), None, None] for e in range(cfg.E)]
        token, first, status = sc.tok0, None, 0
        for s in range(sc.n_steps):
            if first is not None and self.rule == "stop":
                break
            tok_in = token if s == 0 or first is None else 0
            if sc.mode & T.MODE_FORCED or tok_in >= cfg.VOCAB:
                tok_in = 0                        # as dk_seq.RefSeq
            for ph, ly in T.step_phases(cfg):
                if first is not None and self.rule == "stop":
                    break
                cmds = S.phase_cmds(cfg, sc, ph, ly, s, tok_in)
                if self.table_defect:
                    cmds = self.table_defect(ph, ly, s, cmds)
                queues: dict = {}
                for unit, op, w in cmds:
                    n = T.expr(cfg, {u.name: u for u in T.units(cfg)}[unit].inst)
                    for i in range(n):
                        queues.setdefault((unit, i), deque()).append(S.cmd_fields(w))
                gens = []
                for (unit, i), q in queues.items():
                    gens.append([f"{unit}[{i}]", self._unit_queue(unit, i, q, s), None, None])
                left = self.run_until_quiet(gens + engines)
                stuck = [g[0] for g in left if not g[0].startswith("attn")]
                if stuck:
                    raise Deadlock(f"step {s} {ph} layer {ly}: {stuck} wait on "
                                   f"{[g[2] for g in left]}")
                for g in gens:
                    for st, val, unit in g[3][1]:
                        if st and first is None:
                            first = (st, unit, ly, T.PH[ph], s)
                        if unit == 16:          # d_argmax: the token (C16)
                            token = val
                left_frames = {k: len(v) for k, v in self.st.items()
                               if v and k != "xs" and not k.startswith("eoc")}
                if left_frames:
                    raise Deadlock(f"step {s} {ph} layer {ly}: frames across the barrier "
                                   f"{left_frames}")
        # END: the count-terminated tasks must have ended
        left = self.run_until_quiet(engines)
        if left:
            raise Deadlock(f"END: engines {[g[0] for g in left]} still wait for frames "
                           f"({self.frames_seen} of {sc.attn_frames}); their end-of-call "
                           "word never comes, so attn_rmux and kv_mem send no END token")
        if any(v for v in self.st.values() if v):
            left_frames = {k: len(v) for k, v in self.st.items() if v and not k.startswith("eoc")}
            if left_frames:
                raise Deadlock(f"END: frames left {left_frames}")
        return first

    def _unit_queue(self, unit, inst, q, s):
        res = []
        while q:
            f = q.popleft()
            uid = {u.name: u.uid for u in T.units(self.cfg)}[unit]
            r = yield from self.unit_gen(unit, inst, f, s)
            if r is not None:
                res.append((r[0], r[1], uid))
        return res


# .. the emulator's own forward pass (the reference) ...................................

def reference(emu, state, sc: S.Scalars, forced=None):
    """Tokens and probes of the emulator decoding ``sc.n_steps`` steps from ``state`` by
    the framework's entry points (as `model/dk_run.py::emulator_run` does)."""
    m = emu.manifest
    cfg = emu.cfg
    hps = m.histories()
    hist = [{p.name: np.asarray(state[m.history_key(p)][ly]) for p in hps}
            for ly in range(m.layers)]
    tok = int(sc.tok0)
    out = {"token": [], "token_fed": [], "block_in": {}, "taps": {}, "top2": [],
           "q_codes": {}, "appends": []}
    names = ["attn_in_quant", "o_in_quant", "mlp_in_quant", "down_in_quant"]
    for s in range(sc.n_steps):
        fed = forced[s] if forced is not None else tok
        out["token_fed"].append(fed)
        h = emu.run_embed(fed)
        out["block_in"][(s, 0)] = h
        for ly in range(m.layers):
            hf = hist[ly] if len(hps) > 1 else hist[ly][hps[0].name]
            o = emu.run_layer(ly, h, hf, sc.pos0 + s)
            for p in hps:
                new = o.taps[p.quantiser].codes.astype(p.dtype)
                hist[ly][p.name] = np.concatenate([hist[ly][p.name], new[None]])
            for site, q in enumerate(names):
                tp = o.taps[q]
                out["taps"][(site, s, ly)] = (tp.codes, int(tp.z().reshape(-1)[0]))
            if "q_quant" in o.taps:
                out["q_codes"][(s, ly)] = o.taps["q_quant"].codes
            h = o.value
            out["block_in"][(s, ly + 1)] = h
        oh = emu.run_head(h)
        logits = np.asarray(oh.value)
        pick = getattr(emu, "pick", lambda lg: int(np.argmax(lg)))
        t = pick(logits)
        rest = np.delete(np.arange(len(logits)), t)
        t2 = int(rest[pick(logits[rest])])
        tp = oh.taps["head_in_quant"]
        out["taps"][(4, s, None)] = (tp.codes, int(tp.z().reshape(-1)[0]))
        out["token"].append(t)
        out["top2"].append(((t, t2), (logits[t], logits[t2])))
        tok = t
    out["hist"] = hist
    return out


__all__ = ["Deadlock", "Kernel", "OpsA", "OpsB", "reference"]
