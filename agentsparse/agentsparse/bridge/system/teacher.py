"""The teacher-forced driver: one verdict per checked step and layer (``docs/system-check.md``,
"The teacher-forced check").

At each checked step ``s`` and layer ``l`` the emulator's layer is fed the kernel's own
block input ``block_in[s, l]`` and the kernel's own K/V history (the loaded prompt part
plus the kernel's appends of the steps before ``s``). Its prediction is compared with
the kernel's ``block_in[s, l + 1]``, its K/V append and its taps when present. The head is
fed the kernel's final block input and its argmax compared with the kernel's token. Each
step's block input of layer 0 is compared with the emulator's embedding of the token
fed (when the emulator models it), and the guarded regions are compared with the loaded
image once at the end.

A **block** (one step, one layer) is ``exact`` (bit-equal), ``clean`` (within its class
rule), ``tie`` (explained by at most ``max_tie_flips`` tie codes) or ``fail``:

1. observed quantisers (the K/V append, taps): every differing code is classified; a
   defect fails the block; ties are forced into the emulator (``overrides``) and the layer
   recomputed, until no new difference appears;
2. the float probe is judged by its class rule; if it fails and quantisers are
   unobserved, the **explanation search** flips, greedily, the candidate code within
   ``eps_code`` of a boundary that most reduces the block error, at most
   ``max_tie_flips`` codes in all; a block still outside its rule fails with the best
   residual reached. A tie that does not explain the difference does not save the block.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..errors import BridgeError
from .emulator import Emulator
from .manifest import Manifest
from .rundir import RunDir
from .ties import Defect, Tie, binom_quantile, budget, candidates, classify, margin, tie_limit
from .tolerance import block_error, holds

#: candidates tried per round of the explanation search (nearest the boundary first)
SEARCH_WIDTH = 16


def parse_steps(spec: str | None, n: int) -> list[int]:
    """Checked steps: ``all`` (default), ``A-B``, ``A,B,C``, or
    ``first:K,sample:M,seed:S`` (the first ``K`` steps plus ``M`` drawn from the rest)."""
    if not spec or spec == "all":
        return list(range(n))
    if spec.startswith(("first:", "sample:", "seed:")):
        kv: dict[str, int] = {}
        for part in spec.split(","):
            k, _, v = part.partition(":")
            if k not in ("first", "sample", "seed") or not v.isdigit():
                raise BridgeError(f"--steps {spec!r}: parts are first:K, sample:M, seed:S")
            kv[k] = int(v)
        first = list(range(min(kv.get("first", 0), n)))
        rest = np.arange(len(first), n)
        m = min(kv.get("sample", 0), len(rest))
        pick = np.random.default_rng(kv.get("seed", 0)).choice(rest, size=m, replace=False)
        return sorted(set(first) | {int(x) for x in pick})
    out: set[int] = set()
    for part in spec.split(","):
        a, sep, b = part.partition("-")
        try:
            lo, hi = int(a), int(b) if sep else int(a)
        except ValueError:
            raise BridgeError(f"--steps {spec!r}: not a step list") from None
        out.update(range(lo, hi + 1))
    bad = [s for s in out if not 0 <= s < n]
    if bad:
        raise BridgeError(f"--steps {spec!r}: step {bad[0]} is outside the run's 0..{n - 1}")
    return sorted(out)


@dataclass
class Block:
    step: int
    layer: int
    verdict: str
    err: dict[str, Any]
    err_first: dict[str, Any]
    ties: list[Tie] = field(default_factory=list)
    defects: list[Defect] = field(default_factory=list)
    failed: str = ""
    why: str = ""
    sizes: dict[str, int] = field(default_factory=dict)  # codes per quantiser judged
    #: exact halves among the emulator's values per quantiser (where the two rounding
    #: rules differ, if on the right side), and how many of them the run observed
    halves: dict[str, list[int]] = field(default_factory=dict)
    #: the smallest and largest code the emulator made per quantiser (the clamp's reach)
    reach: dict[str, list[int]] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {"step": self.step, "layer": self.layer, "verdict": self.verdict,
                "err": self.err["inf_rel"], "l2_rel": self.err["l2_rel"],
                "ulp": self.err["ulp"], "err_before_ties": self.err_first["inf_rel"],
                "ties": len(self.ties), "failed": self.failed, "why": self.why}


@dataclass
class Step:
    step: int
    input: str           # "equal", "differs", "not modelled"
    token: str           # "equal", "logit_tie", "fail", "not checked"
    card_token: int | None = None
    emulator_token: int | None = None
    margin: float | None = None
    why: str = ""
    fed: int | None = None           # the token fed at this step
    forced: bool = False             # fed a declared forced token (not its own output)
    feed: str = "own"                # "own", "forced", "undeclared" (a feedback defect)
    head_ties: list[Tie] = field(default_factory=list)
    head_defects: list[Defect] = field(default_factory=list)
    head_sizes: dict[str, int] = field(default_factory=dict)
    top2: str = "not dumped"         # "equal", "within rule", "differs", "not dumped"
    head_halves: dict[str, list[int]] = field(default_factory=dict)
    head_reach: dict[str, list[int]] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        d = {k: v for k, v in vars(self).items() if k not in ("head_ties", "head_defects",
                                                               "head_reach")}
        d["head_ties"] = len(self.head_ties)
        d["head_defects"] = [x.as_dict() for x in self.head_defects]
        return d


@dataclass
class _H:
    halves: dict[str, list[int]]


@dataclass
class Result:
    steps_checked: list[int]
    blocks: list[Block]
    steps: list[Step]
    guards: dict[str, int]
    elements: dict[str, int]
    budgets: list[dict[str, Any]] = field(default_factory=list)
    logit_budget: dict[str, Any] = field(default_factory=dict)
    gaps: list[str] = field(default_factory=list)

    @property
    def ties(self) -> list[Tie]:
        """The ties of the blocks (and heads) they explain (a failed block's are not)."""
        return ([t for b in self.blocks if b.verdict != "fail" for t in b.ties]
                + [t for x in self.steps if x.token != "fail" for t in x.head_ties])

    @property
    def defects(self) -> list[Defect]:
        return ([d for b in self.blocks for d in b.defects]
                + [d for x in self.steps for d in x.head_defects])

    @property
    def forced_steps(self) -> int:
        return sum(1 for x in self.steps if x.forced)

    def halves(self) -> dict[str, dict[str, int]]:
        """Per quantiser, the exact halves among the emulator's values over the checked
        blocks, and those at an observed quantiser (where the run's codes were compared)."""
        out: dict[str, dict[str, int]] = {}
        for b in [*self.blocks, *[_H(x.head_halves) for x in self.steps]]:
            for q, (seen, obs) in b.halves.items():
                d = out.setdefault(q, {"seen": 0, "observed": 0})
                d["seen"] += seen
                d["observed"] += obs
        return out

    def reach(self) -> dict[str, list[int]]:
        """Per quantiser, the smallest and largest code the emulator made over the checked
        blocks and heads: whether the data reached the clamp's bounds."""
        out: dict[str, list[int]] = {}
        for r in [*(b.reach for b in self.blocks), *(x.head_reach for x in self.steps)]:
            for q, (lo, hi) in r.items():
                d = out.setdefault(q, [lo, hi])
                d[0], d[1] = min(d[0], lo), max(d[1], hi)
        return out

    def count(self, verdict: str) -> int:
        return sum(1 for b in self.blocks if b.verdict == verdict)

    @property
    def judged(self) -> int:
        """Judgments made: blocks, step inputs, tokens, guarded regions."""
        return (len(self.blocks) + sum(1 for s in self.steps if s.input != "not modelled")
                + sum(1 for s in self.steps if s.token != "not checked") + len(self.guards))

    def failures(self) -> list[str]:
        """Why the teacher-forced check fails (empty: it passes)."""
        out = []
        if self.judged == 0:
            out.append("nothing judged (no block, input, token or guard compared)")
        bad = [b for b in self.blocks if b.verdict == "fail"]
        if bad:
            out.append(f"{len(bad)} block(s) fail, first at step {bad[0].step} layer "
                       f"{bad[0].layer} ({bad[0].failed}: {bad[0].why})")
        und = [s for s in self.steps if s.feed == "undeclared"]
        if und:
            out.append(f"token fed at step {und[0].step} is not the token produced at step "
                       f"{und[0].step - 1} and the run does not declare forced tokens"
                       + (f" ({len(und)} such steps)" if len(und) > 1 else ""))
        inp = [s for s in self.steps if s.input == "differs"]
        if inp:
            out.append(f"{len(inp)} step input(s) differ from the embedding of the token "
                       f"fed, first at step {inp[0].step}")
        tok = [s for s in self.steps if s.token == "fail"]
        if tok:
            out.append(f"{len(tok)} token(s) are not the argmax of the kernel's own state, "
                       f"first at step {tok[0].step}"
                       + (f" ({tok[0].why})" if tok[0].why else ""))
        for region, n in self.guards.items():
            if n:
                out.append(f"guarded region {region}: {n} byte(s) changed")
        for b in self.budgets:
            if not b["within"]:
                out.append(f"tie rate at {b['quantiser']}: {b['observed']} ties where at "
                           f"most {b['bound']} are expected ({b['elements']} elements)")
            if b["one_sided"]:
                out.append(f"ties are one-sided at {b['quantiser']}: {b['up']} up, "
                           f"{b['down']} down (sign test p = {b['sign_p']:.2g})")
        lb = self.logit_budget
        if lb and not lb["within"]:
            out.append(f"logit ties: {lb['observed']} where at most {lb['bound']} are "
                       f"allowed ({lb['steps']} tokens judged)")
        return out


class Driver:
    """Teacher-forced checks of one run directory against one emulator."""

    def __init__(self, manifest: Manifest, emulator: Emulator, run: RunDir) -> None:
        self.m, self.emu, self.run = manifest, emulator, run
        self.tol = manifest.tolerance
        self.state = run.prompt_state()
        self.P = int(self.state["position"])
        lp, hp, kp = manifest.teacher("layer"), manifest.teacher("head"), manifest.history()
        self.lp = lp if lp is not None and run.has(lp.name) else None
        self.hp = hp if hp is not None and run.has(hp.name) else None
        self.kp = kp if kp is not None and run.has(kp.name) else None
        self.block = run.probe(self.lp.name) if self.lp else None
        self.kv = run.probe(self.kp.name) if self.kp else None
        self.kvs = {p.name: run.probe(p.name) for p in manifest.histories() if run.has(p.name)}
        self.tokens = run.probe(self.hp.name) if self.hp else None
        rp = {r: manifest.role(r) for r in ("token_fed", "head_codes", "top2_values",
                                            "top2_ids")}
        self.roles = {r: (p, run.probe(p.name)) for r, p in rp.items()
                      if p is not None and run.has(p.name)}
        #: zero-point probes of observed quantisers: quantiser -> the kernel's array
        self.zp = {q.name: run.probe(q.zero_point_probe) for q in manifest.quantisers.values()
                   if q.zero_point_probe and run.has(q.zero_point_probe)}
        #: the steps run.json declares fed forced tokens
        self.forced_decl = run.forced_declared()
        emu_q = set(emulator.layer_quantisers())
        self.observed = {p.name: p for p in manifest.probes
                         if p.cls == "quantiser" and run.has(p.name) and p.quantiser in emu_q
                         and p.index == ("step", "layer")}
        self.unobserved = [q for q in emu_q - {p.quantiser for p in self.observed.values()}
                           if q in manifest.quantisers]
        self.unobserved.sort()

    def _one_history(self, p: Any, s: int, ly: int) -> np.ndarray:
        prompt = self.state[self.m.history_key(p)][ly]
        kv = self.kvs.get(p.name)
        if kv is None or s == 0:
            return prompt
        return np.concatenate([prompt, kv[:s, ly].astype(prompt.dtype)], axis=0)

    def history(self, s: int, ly: int) -> Any:
        """The layer's history at step ``s``: the prompt part plus the kernel's own appends
        of the steps before; one array, or a dict by history probe when there are
        several."""
        hs = self.m.histories()
        if len(hs) == 1:
            return self._one_history(hs[0], s, ly)
        if not hs:
            return self.state["history"][ly]
        return {p.name: self._one_history(p, s, ly) for p in hs}

    def own_token(self, s: int) -> int:
        """The token step ``s`` is fed when the kernel feeds back its own output."""
        if s == 0:
            return int(self.state["token"])
        if self.tokens is None:
            raise BridgeError("no token probe: the token fed is unknown")
        return int(self.tokens[s - 1])

    def token_in(self, s: int) -> int:
        """The token fed at step ``s``: the run's ``token_fed`` probe where declared (a
        forced-token run), else the kernel's own previous output."""
        if "token_fed" in self.roles:
            return int(self.roles["token_fed"][1][s])
        return self.own_token(s)

    # .. one block ......................................................................

    def _observed_codes(self, s: int, ly: int) -> dict[str, np.ndarray]:
        return {name: self.run.probe(name)[s, ly] for name in self.observed}

    def _layer(self, ly: int, h: np.ndarray, hist: np.ndarray, pos: int,
               forced: dict[str, dict[int, int]], faults: list[Any]) -> Any:
        return self.emu.run_layer(ly, h, hist, pos, overrides=forced, faults=faults)

    def _first_differences(self, out: Any, cards: dict[str, np.ndarray], s: int,
                           ly: int) -> tuple[str, list[Tie], list[Defect]] | None:
        """The first observed quantiser, in the order the layer rounds them, whose codes
        differ from the kernel's: its ties and defects (``None``: all equal)."""
        for qn in out.taps:
            for name, p in self.observed.items():
                if p.quantiser != qn:
                    continue
                tap = out.taps[qn]
                q = self.m.quantisers[qn]
                tt, dd = classify(cards[name], tap.codes, tap.value, q,
                                  tie_limit(q, self.tol), step=s, layer=ly, probe=name,
                                  z=tap.z())
                if tt or dd:
                    return name, tt, dd
        return None

    def _mismatches(self, out: Any, cards: dict[str, np.ndarray]) -> int:
        n = 0
        for name, p in self.observed.items():
            tap = out.taps.get(p.quantiser)
            if tap is not None:
                n += int(np.count_nonzero(np.asarray(cards[name]).reshape(-1)
                                          != tap.codes.reshape(-1)))
        return n

    def judge(self, s: int, ly: int, faults: list[Any] = (), search: bool = True) -> Block:
        """One block's verdict (module docstring), with the codes per quantiser it
        judged (the tie budget's element counts)."""
        b = self._judge(s, ly, faults, search)
        b.sizes = dict(self._sizes)
        b.halves = dict(self._halves)
        b.reach = dict(self._reach)
        return b

    @staticmethod
    def _reach_of(out: Any) -> dict[str, list[int]]:
        return {qn: [int(t.codes.min()), int(t.codes.max())] for qn, t in out.taps.items()
                if t.codes.size and not t.injected}

    def _count_halves(self, out: Any) -> dict[str, list[int]]:
        obs = {p.quantiser for p in self.observed.values()}
        res = {}
        for qn, tap in out.taps.items():
            q = self.m.quantisers.get(qn)
            if q is None or tap.injected:
                continue
            n = int(np.count_nonzero(margin(tap.value, lo=q.lo, hi=q.hi,
                                            z=tap.z().astype(np.float64)) == 0))
            res[qn] = [n, n if qn in obs else 0]
        return res

    def _zero_points(self, out: Any, s: int, ly: int) -> list[Defect]:
        """The kernel's per-vector zero points against the emulator's, where dumped."""
        bad = []
        for qn, arr in self.zp.items():
            tap = out.taps.get(qn)
            p = self.m.probe(self.m.quantisers[qn].zero_point_probe)
            if tap is None or p.index != ("step", "layer"):
                continue
            from .emulator import broadcast_z

            card = broadcast_z(arr[s, ly], tap.codes.shape)
            diff = np.flatnonzero(card.reshape(-1) != tap.z().reshape(-1))
            if diff.size:
                i = int(diff[0])
                bad.append(Defect(s, ly, p.name, i, int(card.reshape(-1)[i]),
                                  int(tap.z().reshape(-1)[i]), None,
                                  f"zero point of {qn} differs (kernel "
                                  f"{int(card.reshape(-1)[i])}, emulator "
                                  f"{int(tap.z().reshape(-1)[i])})"))
        return bad

    def _judge(self, s: int, ly: int, faults: list[Any], search: bool) -> Block:
        h = self.block[s, ly]
        hist = self.history(s, ly)
        pos = self.P + s
        card_next = self.block[s, ly + 1]
        cards = self._observed_codes(s, ly)
        cls, tol = self.lp.cls, self.tol
        forced: dict[str, dict[int, int]] = {}
        ties: list[Tie] = []
        out = self._layer(ly, h, hist, pos, forced, faults)
        self._sizes = {k: int(t.codes.size) for k, t in out.taps.items()}
        self._halves = self._count_halves(out)
        self._reach = self._reach_of(out)
        first_err = block_error(card_next, out.value)
        zbad = self._zero_points(out, s, ly)
        if zbad:
            return Block(s, ly, "fail", first_err, first_err, [], zbad, zbad[0].probe,
                         zbad[0].why)
        missing = [p.quantiser for p in self.observed.values() if p.quantiser not in out.taps]
        if missing:
            return Block(s, ly, "fail", first_err, first_err, [], [], missing[0],
                         f"the emulator rounds no {missing[0]} in this layer")
        while True:
            diff = self._first_differences(out, cards, s, ly)
            err = block_error(card_next, out.value)
            if len(ties) > tol.max_tie_flips:
                return Block(s, ly, "fail", err, first_err, ties, [], self.lp.name,
                             f"{len(ties)} tie codes, more than max_tie_flips "
                             f"{tol.max_tie_flips}")
            if diff is not None and diff[1] and not diff[2]:
                for t in diff[1]:  # observed ties: forced, then the layer recomputed
                    forced.setdefault(t.quantiser, {})[t.index] = t.card
                    ties.append(t)
                out = self._layer(ly, h, hist, pos, forced, faults)
                continue
            if diff is None and holds(cls, err, tol):
                verdict = "tie" if ties else ("exact" if err["equal"] else "clean")
                return Block(s, ly, verdict, err, first_err, ties)
            if search and self.unobserved and len(ties) < tol.max_tie_flips:
                found = self._flip(s, ly, h, hist, pos, forced, out, err, cards, card_next,
                                   faults)
                if found is not None:
                    out, tie = found
                    ties.append(tie)
                    continue
            if diff is not None:
                name, _, dd = diff
                return Block(s, ly, "fail", err, first_err, ties, dd, name, dd[0].why)
            return Block(s, ly, "fail", err, first_err, ties, [], self.lp.name,
                         f"block error {err['inf_rel']:.3g} above the rule "
                         f"({cls}, block_rel {tol.block_rel:g})"
                         + (f" after {len(ties)} tie code(s)" if ties else ""))

    def _flip(self, s, ly, h, hist, pos, forced, out, err, cards, card_next, faults):
        """One step of the explanation search (module docstring, step 2): the candidate
        flip at an unobserved quantiser that most reduces (observed codes that differ,
        block error); ``None`` when no flip reduces it. ``forced`` is updated."""
        now = (self._mismatches(out, cards), err["inf_rel"])
        cand = []
        for qn in self.unobserved:
            tap = out.taps.get(qn)
            if tap is None:
                continue
            q = self.m.quantisers[qn]
            for mg, idx, code in candidates(tap.codes, tap.value, q, tie_limit(q, self.tol),
                                            set(forced.get(qn, {})), z=tap.z()):
                cand.append((mg, qn, idx, code, float(tap.value.reshape(-1)[idx]),
                             int(tap.codes.reshape(-1)[idx])))
        cand.sort()
        best = None
        for mg, qn, idx, code, v, emu_code in cand[:SEARCH_WIDTH]:
            trial = {k: dict(x) for k, x in forced.items()}
            trial.setdefault(qn, {})[idx] = code
            o = self._layer(ly, h, hist, pos, trial, faults)
            e = block_error(card_next, o.value)
            score = (self._mismatches(o, cards), e["inf_rel"])
            if best is None or score < best[0]:
                best = (score, o, trial, Tie(s, ly, qn, idx, v, mg, code, emu_code, "search",
                                             err["inf_rel"], e["inf_rel"]))
        if best is None or not best[0] < now:
            return None
        _, o, trial, tie = best
        forced.clear()
        forced.update(trial)
        return o, tie

    # .. a step's input and token .........................................................

    def judge_step(self, s: int, faults: list[Any] = ()) -> Step:
        """Step ``s``'s input (the embedding of the token fed), and its token against the
        emulator's head on the kernel's final block input; where the run dumps them, the
        head's input codes (ties forced, as in a block) and the kernel's top-2 logits."""
        inp = "not modelled"
        fed = forced = None
        feed = "own"
        try:
            fed = self.token_in(s)
            if "token_fed" in self.roles and fed != self.own_token(s):
                forced = s in self.forced_decl
                feed = "forced" if forced else "undeclared"
        except BridgeError:
            fed = None
        if self.block is not None and fed is not None:
            e0 = self.emu.run_embed(fed)
            if e0 is not None:
                inp = "equal" if np.asarray(e0, dtype=self.block.dtype).tobytes() == \
                    self.block[s, 0].tobytes() else "differs"
        if self.tokens is None or self.block is None:
            return Step(s, inp, "not checked", fed=fed, forced=bool(forced), feed=feed)
        h = self.block[s, self.m.layers]
        out = self.emu.run_head(h, faults=faults)
        card = int(self.tokens[s])
        st = Step(s, inp, "equal", card, fed=fed, forced=bool(forced), feed=feed)
        st.head_sizes = {k: int(t.codes.size) for k, t in out.taps.items()}
        hh = self._count_halves(out)
        hq = self.roles["head_codes"][0].quantiser if "head_codes" in self.roles else None
        st.head_halves = {q: [n[0], n[0] if q == hq else 0] for q, n in hh.items()}
        st.head_reach = self._reach_of(out)
        if "head_codes" in self.roles:
            p, arr = self.roles["head_codes"]
            tap = out.taps.get(p.quantiser)
            if tap is None:
                st.token, st.why = "fail", f"the emulator's head rounds no {p.quantiser}"
                return st
            q = self.m.quantisers[p.quantiser]
            if q.name in self.zp and self.m.probe(q.zero_point_probe).index == ("step",):
                from .emulator import broadcast_z

                kz = broadcast_z(self.zp[q.name][s], tap.codes.shape)
                if not np.array_equal(kz, tap.z()):
                    st.token = "fail"
                    st.why = (f"zero point of {q.name} differs (kernel "
                              f"{int(kz.reshape(-1)[0])}, emulator "
                              f"{int(tap.z().reshape(-1)[0])})")
                    return st
            tt, dd = classify(arr[s], tap.codes, tap.value, q, tie_limit(q, self.tol),
                              step=s, layer=None, probe=p.name, z=tap.z())
            if dd:
                st.token, st.why, st.head_defects = "fail", f"head codes: {dd[0].why}", dd
                return st
            if tt:
                st.head_ties = tt
                out = self.emu.run_head(h, faults=faults,
                                        overrides={q.name: {t.index: t.card for t in tt}})
        logits = np.asarray(out.value, dtype=np.float64)
        top = int(np.argmax(logits))
        others = np.delete(logits, top)
        margin_ = float(logits[top] - others.max()) if others.size else float("inf")
        st.emulator_token, st.margin = top, margin_
        if "top2_ids" in self.roles and "top2_values" in self.roles:
            ids = [int(x) for x in self.roles["top2_ids"][1][s]]
            vp, vals = self.roles["top2_values"]
            if card != ids[0]:
                st.token, st.top2 = "fail", "differs"
                st.why = f"the kernel's token {card} is not its own top-1 id {ids[0]}"
                return st
            if not all(0 <= i < logits.size for i in ids):
                st.token, st.top2, st.why = "fail", "differs", "top-2 ids out of range"
                return st
            if len(set(ids)) != len(ids):
                st.token, st.top2 = "fail", "differs"
                st.why = f"the kernel's top-2 ids {ids} repeat an id"
                return st
            err = block_error(np.asarray(vals[s], dtype=np.float32),
                              logits[ids].astype(np.float32))
            if not holds(vp.cls, err, self.tol):
                st.token, st.top2 = "fail", "differs"
                st.why = (f"the kernel's top-2 logits differ from the emulator's at those "
                          f"ids beyond the {vp.cls} rule (error {err['inf_rel']:.3g}, "
                          f"{err['ulp']} ulp)")
                return st
            st.top2 = "equal" if err["equal"] else "within rule"
        if card == top:
            st.token = "equal"
        elif 0 <= card < logits.size and logits[top] - logits[card] <= self.tol.head_tie:
            st.token, st.margin = "logit_tie", float(logits[top] - logits[card])
        else:
            st.token = "fail"
        return st

    # .. the run ..........................................................................

    def check(self, steps: list[int], faults: list[Any] = (), *, search: bool = True,
              stop_after: Result | None = None) -> Result:
        """The teacher-forced check of ``steps``, the emulator carrying ``faults``.
        ``stop_after``: a clean run's result; stop at the first judgment that fails here
        and held there (a control run, :mod:`.controls`)."""
        blocks: list[Block] = []
        out_steps: list[Step] = []
        elements: dict[str, int] = {}
        gaps = []
        if self.block is None:
            gaps.append("no block-input probe: no block judged (tokens only)")
        held_b = held_s = None
        if stop_after is not None:
            held_b = {(b.step, b.layer) for b in stop_after.blocks if b.verdict != "fail"}
            held_s = {(x.step, k) for x in stop_after.steps
                      for k, bad in (("input", x.input == "differs"),
                                     ("token", x.token == "fail")) if not bad}
        for s in steps:
            st = self.judge_step(s, faults)
            out_steps.append(st)
            new_fail = held_s is not None and (
                (st.input == "differs" and (s, "input") in held_s)
                or (st.token == "fail" and (s, "token") in held_s))
            if self.block is not None and not new_fail:
                for ly in range(self.m.layers):
                    b = self.judge(s, ly, faults, search)
                    blocks.append(b)
                    if b.verdict == "fail" and held_b is not None and (s, ly) in held_b:
                        new_fail = True
                        break
            if new_fail:
                break
        for b in blocks:
            for qn, n in b.sizes.items():
                if qn in self.m.quantisers:
                    elements[qn] = elements.get(qn, 0) + n
        if "head_codes" in self.roles:  # the head's quantiser, compared where dumped
            hq = self.roles["head_codes"][0].quantiser
            for x in out_steps:
                elements[hq] = elements.get(hq, 0) + x.head_sizes.get(hq, 0)
        guards = self._guards()
        gaps += [f"guarded region {g.region}: the run holds no read-back of it"
                 for g in self.m.guards if g.region not in guards]
        res = Result(steps, blocks, out_steps, guards, elements, gaps=gaps)
        by_q: dict[str, list[Tie]] = {}
        for t in res.ties:
            by_q.setdefault(t.quantiser, []).append(t)
        res.budgets = [budget(n, by_q.get(q, []), self.m.quantisers[q], self.tol)
                       for q, n in sorted(elements.items())]
        res.logit_budget = self._logit_budget(out_steps)
        return res

    def _logit_budget(self, steps: list[Step]) -> dict[str, Any]:
        """Teacher-forced logit ties against the most the run may show: the binomial
        quantile over the tokens judged at the declared ``head_tie_rate``, else at the
        share of judged steps whose top-2 margin lies within ``head_tie`` (only there can
        the head's float error move the argmax: an upper bound)."""
        judged = [s for s in steps if s.token != "not checked"]
        n = len(judged)
        observed = sum(1 for s in judged if s.token == "logit_tie")
        if self.tol.head_tie_rate is not None:
            p, src = self.tol.head_tie_rate, "head_tie_rate"
        else:
            near = sum(1 for s in judged if s.margin is not None
                       and s.margin <= self.tol.head_tie)
            p, src = (near / n if n else 0.0), "share of steps within head_tie"
        bound = binom_quantile(n, p, self.tol.confidence)
        return {"steps": n, "observed": observed, "rate": p, "rate_source": src,
                "expected": n * p, "bound": bound, "within": observed <= bound,
                "head_tie": self.tol.head_tie}

    def _guards(self) -> dict[str, int]:
        out = {}
        for g in self.m.guards:
            after = self.run.guard_after(g.region)
            if after is None:
                continue
            hp = next(p for p in self.m.histories() if p.region == g.region)
            before = np.ascontiguousarray(self.state[self.m.history_key(hp)])
            a = np.frombuffer(np.ascontiguousarray(after).tobytes(), dtype=np.uint8)
            b = np.frombuffer(before.tobytes(), dtype=np.uint8)
            out[g.region] = int(np.count_nonzero(a != b)) if a.size == b.size else max(
                a.size, b.size)
        return out


__all__ = ["Block", "Driver", "Result", "Step", "parse_steps"]
