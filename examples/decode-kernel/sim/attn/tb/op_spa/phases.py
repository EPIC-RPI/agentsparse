"""Where a frame's cycles go: a per-cycle probe of op_spa's internal state for the unit
testbench (the second revision, 2026-11-23). It only reads signals; it drives nothing.

Every cycle of a call is given one *stage*, in this order of precedence:

- ``front``: no job of the frame is running (spa_front loads the descriptor and the
  queries, forms q_sum, checks the frame; between job_done and the next job_start);
- ``r1``: spa_rank collects the centroid scores (state COLLECT: the centroid fetch and
  spa_cent's scoring);
- ``select``: spa_rank waits for spa_bounds (the radix selects of the tier boundaries);
- ``out``: spa_vseq has started the read-out (state READ) until the frame's job_done;
- ``r2``: anything else in the job (the classification scan, the page and tail fetches,
  dequantize/MAC in spa_dot, the softmax, the accumulation).

and one *port state*: ``beat`` (a response beat taken), ``eng`` (a response beat offered
and not taken: the engine holds the memory back), ``mem`` (requests outstanding, no beat
offered: the engine waits for the memory), ``idle`` (nothing outstanding). In ``eng`` the
side that holds the response stream is noted (the route's head beat for the key side, the
value side or the centroid scorer). In ``r2`` the probe also counts the cycles the key
side (a token in spa_dot's MAC lanes) and the value side (spa_vseq in SHIFT or ADD) are
busy, alone or together, and the cycles spa_sched waits in PAGE for spa_rank's next page.

The counts are plain per-cycle tallies; ``metrics`` turns them into ``ph_*`` behaviour
metrics per frame (means over the frames run)."""

from collections import Counter

STAGES = ("front", "r1", "select", "r2", "out")
PORT = ("beat", "eng", "mem", "idle")
# state encodings (the typed enums of the RTL, in declaration order)
RANK_COLLECT, RANK_BOUND = 1, 2  # spa_rank: IDLE COLLECT BOUND READ CLASS FLAT FINISH
SCHED_PAGE = 3  # spa_sched: IDLE CENT SINK PAGE HDR KEY VAL TAIL
VSEQ_SHIFT, VSEQ_ADD, VSEQ_READ = 1, 2, 3  # spa_vseq: IDLE SHIFT ADD READ


def _b(sig):
    return int(sig.value)


class Phases:
    """A hook of OperatorUnitEnv (``hooks=[Phases()]``): ``sample`` once per cycle at
    the settled point."""

    def __init__(self):
        self.c = Counter()
        self.in_job = False
        self.reading = False
        self.out_beats = 0  # beats requested and not yet returned
        self.frames = 0

    def drive(self, env):
        pass

    def sample(self, env):
        d = env.dut
        if not env._in_call:
            return
        if _b(d.job_start):
            self.in_job, self.reading = True, False
        vseq = _b(d.u_vacc.u_seq.state_q)
        rank = _b(d.u_rank.state_q)
        if not self.in_job:
            st = "front"
        elif rank == RANK_COLLECT:
            st = "r1"
        elif rank == RANK_BOUND:
            st = "select"
        else:
            self.reading = self.reading or vseq == VSEQ_READ
            st = "out" if self.reading else "r2"
        rv, rr = _b(d.rsp_valid), _b(d.rsp_ready)
        if rv and rr:
            ps = "beat"
        elif rv:
            ps = "eng"
            if _b(d.k_valid) and not _b(d.k_ready):
                self.c[f"{st}:eng_key"] += 1
            elif _b(d.v_valid) and not _b(d.v_ready):
                self.c[f"{st}:eng_val"] += 1
            elif _b(d.c_valid) and not _b(d.c_ready):
                self.c[f"{st}:eng_cent"] += 1
            else:
                self.c[f"{st}:eng_route"] += 1
        elif self.out_beats > 0:
            ps = "mem"
        else:
            ps = "idle"
        self.c[st] += 1
        self.c[f"{st}:{ps}"] += 1
        if st == "r2":
            kb = _b(d.u_dot.tv_q)
            vb = vseq in (VSEQ_SHIFT, VSEQ_ADD)
            self.c["r2:" + ("both" if kb and vb else "key" if kb else "val" if vb
                            else "neither")] += 1
            if _b(d.u_sched.state_q) == SCHED_PAGE and not _b(d.p_valid):
                self.c["r2:sched_waits_rank"] += 1
        # outstanding beats after this cycle's transfers
        if _b(d.req_valid) and _b(d.req_ready):
            self.out_beats += _b(d.req_beats)
        if rv and rr:
            self.out_beats -= 1
        if _b(d.job_done):
            self.in_job = False
            self.frames += 1

    def metrics(self):
        """``ph_*`` metrics, per frame (cycles)."""
        n = max(self.frames, 1)
        m = {"ph_frames": (self.frames, "count")}
        total = sum(self.c[s] for s in STAGES)
        m["ph_cycles"] = (round(total / n, 1), "cycles")
        for s in STAGES:
            m[f"ph_{s}"] = (round(self.c[s] / n, 1), "cycles")
            for p in PORT:
                m[f"ph_{s}_{p}"] = (round(self.c[f"{s}:{p}"] / n, 1), "cycles")
        for side in ("key", "val", "cent", "route"):
            m[f"ph_eng_{side}"] = (round(sum(self.c[f"{s}:eng_{side}"] for s in STAGES) / n,
                                         1), "cycles")
        for k in ("both", "key", "val", "neither", "sched_waits_rank"):
            m[f"ph_r2_{k}"] = (round(self.c[f"r2:{k}"] / n, 1), "cycles")
        return m
