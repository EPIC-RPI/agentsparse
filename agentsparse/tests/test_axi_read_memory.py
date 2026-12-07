"""AxiReadMemory: the behavioural AXI read slave driven by a plain-Python master."""

import pytest

from agentsparse.hwtools.sim import AxiReadMemory


def _image(n_beats: int, base: int = 0, beat_bytes: int = 32) -> dict[int, bytes]:
    return {base + beat_bytes * i: bytes([i & 0xFF] * beat_bytes) for i in range(n_beats)}


def _run(model, requests, max_cycles=20000, rready=True):
    """A master that issues `requests` [(id, addr, beats)] as fast as AR-ready allows and
    always accepts R; returns the beats seen as [(id, first byte)]."""
    seen = []
    pending = list(requests)
    for _ in range(max_cycles):
        out = model.begin_cycle()
        arvalid = bool(pending)
        arid, araddr, beats = pending[0] if pending else (0, 0, 1)
        if out["rvalid"] and rready:
            seen.append((out["rid"], out["rdata"] & 0xFF, out["rlast"]))
        model.end_cycle(arvalid, arid, araddr, beats - 1, rready)
        if arvalid and out["arready"]:
            pending.pop(0)
        if not pending and model.occupancy == 0 and model.cycle > 5:
            break
    return seen


def test_in_order_per_id_and_ground_truth():
    mem = _image(64)
    m = AxiReadMemory(mem, n_ids=2, latency=10, seed=1)
    seen = _run(m, [(0, 0, 4), (1, 32 * 8, 2), (0, 32 * 4, 4)])
    assert len(seen) == 10
    id0 = [b for i, b, _ in seen if i == 0]
    assert id0 == list(range(8))  # same ID strictly in order
    assert sorted(i for i, b, last in seen if last) == [0, 0, 1]  # across IDs the order is random
    assert m.ar_log == [(0, 0, 4), (1, 256, 2), (0, 128, 4)]
    s = m.stats()
    assert s["beats"] == 10 and s["requests"] == 3 and s["occ_max"] <= 3
    assert s["tier"] == "T1-memory-model" and 0 < s["window_efficiency"] <= 1.0
    assert min(m.r_beat_cycles) >= 10  # nothing returns before the latency


def test_outstanding_cap_holds_ar_ready():
    mem = _image(256)
    m = AxiReadMemory(mem, latency=50, max_outstanding=4, seed=2)
    _run(m, [(0, 32 * i, 1) for i in range(40)])
    assert max(m.occ_history) == 4 and m.stats()["beats"] == 40


def test_hbm_preset_reproduces_runlength_1_efficiency():
    """17 outstanding over an 86-cycle round trip with 2.76 beats per request -> ~54 %."""
    from agentsparse.estimators.hbm_pricing import engine_runlength_mix

    mix = engine_runlength_mix(2048, 1, seed=3)
    reqs = []
    addr = 0
    for beats, count in mix:
        for _ in range(count):
            if (addr % 4096) + beats * 32 > 4096:
                addr = (addr // 4096 + 1) * 4096
            reqs.append((0, addr, beats))
            addr += beats * 32
    mem = {a: bytes(32) for a in range(0, addr + 4096, 32)}
    m = AxiReadMemory.hbm_u280(mem, jitter=0, seed=3)
    _run(m, reqs, max_cycles=200000)
    eff = m.window_efficiency()
    assert abs(eff - 0.545) < 0.06, eff
    assert m.stats()["calibration"]["runlength_efficiency"][1] == 0.545


def test_checks():
    mem = _image(16)
    m = AxiReadMemory(mem)
    with pytest.raises(AssertionError):
        m.accept_ar(0, 1, 1)  # unaligned
    with pytest.raises(AssertionError):
        m.accept_ar(0, 0, 17)  # over the AXI3 burst
    with pytest.raises(AssertionError):
        m.accept_ar(0, 4096 - 32, 2)  # page crossing
    with pytest.raises(AssertionError):
        m.accept_ar(0, 32 * 40, 1)  # unmapped
    with pytest.raises(AssertionError):
        m.accept_ar(3, 0, 1)  # unknown ID


def test_locality_and_banks_are_off_in_the_default_preset():
    """hbm_u280 reproduces the earlier results: no locality, no banks."""
    mem = _image(128)
    assert "row_bytes" not in AxiReadMemory.HBM_U280
    m = AxiReadMemory.hbm_u280(mem, jitter=0)
    _run(m, [(0, 0, 1), (0, 32, 1), (0, 32 * 64, 1)])
    st = m.stats()
    assert m.row_hits == 0 and st["activations"] == 0 and st["settings"]["row_bytes"] is None
    with pytest.raises(KeyError):
        AxiReadMemory.preset("nope", mem)


def test_locality_term_follows_its_row():
    mem = _image(128)
    m = AxiReadMemory(mem, latency=50, row_bytes=1024, row_hit_saving=20)
    m.accept_ar(0, 0, 1)          # opens row 0
    m.accept_ar(0, 32 * 4, 1)     # same 1 KiB row: hit
    m.accept_ar(0, 1024, 1)       # next row: miss
    m.accept_ar(0, 1024 + 64, 1)  # hit
    ready = [b["ready_time"] for b in m.queues[0]]
    assert ready == [50, 30, 50, 30] and m.row_hits == 2
    assert m.stats()["row_hits"] == 2


def test_bank_serializes_row_changes_of_one_bank():
    """Row | bank | column with 1 KiB pages and 4 banks: a 4 KiB stride stays on one bank
    and changes its row each time, so the bursts open one bank_cycle apart; a 1 KiB stride
    rotates over the banks and waits for nothing."""
    mem = {a: bytes(32) for a in range(0, 64 * 1024, 32)}
    m = AxiReadMemory(mem, latency=50, bank_page_bytes=1024, banks=4, bank_cycle=16)
    for k in range(4):
        m.accept_ar(0, k * 4096, 1)
    assert [b["ready_time"] for b in m.queues[0]] == [50, 66, 82, 98]
    assert m.activations == 4 and m.bank_wait_cycles == 16 + 32 + 48
    m = AxiReadMemory(mem, latency=50, bank_page_bytes=1024, banks=4, bank_cycle=16)
    for k in range(4):
        m.accept_ar(0, k * 1024, 1)
    m.accept_ar(0, 64, 1)  # bank 0, row 0 again: open, no activation
    assert [b["ready_time"] for b in m.queues[0]] == [50] * 5 and m.activations == 4


def test_bank_preset_reproduces_the_bank_bound_on_the_card():
    """hbm_u280_banks: a 16 KiB stride of 4-beat bursts is one bank re-opened every 16
    cycles, 4 beats / 16 cycles = 0.25 (card 0.251); a 2 KiB stride is not bank-bound."""
    reqs = [(0, k * 16384, 4) for k in range(200)]
    mem = {a + 32 * i: bytes(32) for _, a, _ in reqs for i in range(4)}
    m = AxiReadMemory.preset("hbm_u280_banks", mem, jitter=0)
    _run(m, reqs, max_cycles=100000)
    assert abs(m.window_efficiency() - 0.25) < 0.01
    reqs = [(0, k * 2048, 4) for k in range(400)]
    mem = {a + 32 * i: bytes(32) for _, a, _ in reqs for i in range(4)}
    m = AxiReadMemory.preset("hbm_u280_banks", mem, jitter=0)
    _run(m, reqs, max_cycles=100000)
    assert m.window_efficiency() > 0.7


def test_locality_fit_master_reproduces_the_harness_simulation():
    """The fit script's plain-Python master stands in for the cocotb run: under hbm_u280
    it gives the recorded sim_rtl port efficiency of the scattered 4-beat point (0.7080)."""
    from agentsparse.harness.memory_path.example import locality_fit
    from agentsparse.harness.memory_path.model import config

    p = config.params()
    pt = {"unit": "mp_index_gather", "role": "candidate",
          "knobs": {"pattern": "scattered", "n": 4096, "block_beats": 4, "coalesce": True,
                    "seed": 1}}
    pe = locality_fit.predict(locality_fit.requests_of(pt, p), p, "hbm_u280")
    assert abs(pe - 0.7080) < 0.005


def test_locality_fit_default_run_takes_only_the_locality_sweep(capsys):
    """With its default arguments the script read every card sink point of the records file,
    the later bank sweep's too, and stopped on an ``interleave`` point it has no job builder
    for ("unknown index pattern 'interleave'", 2026-12-02); only ``--fidelity`` worked. It
    takes the 42 points of the locality sweep (the bank sweep's carry ``OUT_BEATS`` and are
    ``bank_fit``'s), and the preset reproduces its calibration: 40 points held out, mean
    |model/card - 1| 0.019, worst 0.864 (``HBM_U280_BANKS["calibration"]``)."""
    from agentsparse.harness.memory_path.example import locality_fit

    assert locality_fit.main(["--preset", "hbm_u280_banks"]) == 0
    out = capsys.readouterr().out
    assert "held out: n=40, mean |error| 0.019, worst 0.864" in out, out
