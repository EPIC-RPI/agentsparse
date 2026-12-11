# Weight lanes against attention engines at l1b (derived, 2026-11-28)

For the project lead's choice of a 1B configuration: tokens a second and the token's time split for
`P` = 22, 20, 18, 16 weight lanes crossed with `E` = 2, 1 attention engines, sparse (B70,
`u4lv`) and dense, at 4k, 16k and 64k tokens of context. Regenerate with
`python model/dk_lanes.py` (environment `agentsparse`).

**Every figure here is derived; none is a card measurement.**

What the inputs are:
- **Simulated frame costs** (`dk-attn` at 5e5c982; the D = 64 engine, two frames in
  flight, RTL simulation):
  - sparse `u4lv`: 3,621 cycles a frame at 4k (`509a98`), 8,343 at 16k (`34a80c`);
  - dense: 28,290 (`09d935`) and 113,543 (`26ad19`).
- **Measured port rate:** 9.30 GB/s a weight port (one master; `docs/memplan.md`).
- **Derived:** the weight bytes a port, `ceil(rows / P) P` per matrix (contract 3.6).
- **`asp memplan`** places the plan `hw/layout/memplan_l1b.toml` for each `P` and sums its
  phases one after another:
  - weights: the busiest port's bytes at 9.30 GB/s;
  - attention: the larger of the engine cycles, `L ceil(N_KV / E)` frames a token, and the
    K/V port's read bytes;
  - embed: the `sba` reads.
- **Added here (estimates):** the serial element-wise work and the 66 phase barriers of
  contract 3.6's cycle budget (78,936 cycles), with `d_had`'s tail as `dk-elem`
  measured it at `HAD_SHARE` 2 (1,131 cycles a layer for the budget's 512). That is 88,840
  cycles, 0.296 ms a token, the same at every `P`.
- **`HAD_SHARE` 4 and 8** (`dk-elem` the study's design log, the tail at n = 8,192): 2,160 and
  about 4,200 cycles a layer. That adds 16,464 and 49,104 cycles a token over the default 2.
  They are dk-elem's +2.2 % and about +5.2 % against `HAD_SHARE` 1.

Assumptions:
- The 64k figures extend the line through 4k and 16k.
- The raw tail does not grow during the decode.
- Masters on different channels do not slow each other (never measured with several of
  ours at once).
- Phases and the element work do not overlap (batch 1; conservative).
- Not in the time: K/V appends (writes, a few beats a layer and port, behind the C7
  acknowledgement) and host dispatch.
- Lanes not used for weights stay unplaced. Every point fits 32 masters (`P + 10`).

What it says:
- **The weight stream is `P`'s cost.** It goes 4.05, 4.45, 4.94, 5.55 ms a token at
  22, 20, 18, 16 lanes.
- **The attention phase is `E`'s cost.** It goes 0.77 / 1.55 ms (E = 2 / 1) sparse at 4k,
  1.78 / 3.56 ms at 16k and 5.81 / 11.6 ms at 64k. It is the engine's cycles everywhere;
  the K/V read is never the longer term.
- **Dropping one engine against dropping lanes, sparse** (P 22, E 1 against fewer lanes at
  E 2):
  - at 4k, 168.7 tok/s: between 20 lanes (180.0) and 18 (165.4);
  - at 16k, 125.9: below even 16 lanes (130.5);
  - at 64k, 62.5 against 85.5 at 16 lanes: the engine matters far more than any lane count.
- **Dense** is set by the engines at every length.

element tasks and barriers (estimate, HAD_SHARE 2): 88,840 cycles, 0.296 ms a token; HAD_SHARE 4: +16,464 cycles, 8: +49,104

| P | E | attn | ctx | weights ms | attention ms (engine; K/V read) | embed ms | element ms | token ms | tok/s | tok/s plan only | tok/s HAD 4 | tok/s HAD 8 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 22 | 2 | sparse | 4k | 4.047 | 0.772 (0.772; 0.160) | 0.038 | 0.296 | 5.154 | 194.0 | 205.8 | 192.0 | 188.0 |
| 22 | 2 | sparse | 16k | 4.047 | 1.780 (1.780; 0.366) | 0.038 | 0.296 | 6.162 | 162.3 | 170.5 | 160.9 | 158.1 |
| 22 | 2 | sparse | 64k | 4.047 | 5.809 (5.809; 1.194) | 0.038 | 0.296 | 10.191 | 98.1 | 101.1 | 97.6 | 96.6 |
| 22 | 2 | dense | 4k | 4.047 | 6.035 (6.035; 0.964) | 0.038 | 0.296 | 10.417 | 96.0 | 98.8 | 95.5 | 94.5 |
| 22 | 2 | dense | 16k | 4.047 | 24.223 (24.223; 3.854) | 0.038 | 0.296 | 28.604 | 35.0 | 35.3 | 34.9 | 34.8 |
| 22 | 2 | dense | 64k | 4.047 | 96.972 (96.972; 15.417) | 0.038 | 0.296 | 101.353 | 9.9 | 9.9 | 9.9 | 9.9 |
| 22 | 1 | sparse | 4k | 4.047 | 1.545 (1.545; 0.160) | 0.038 | 0.296 | 5.927 | 168.7 | 177.6 | 167.2 | 164.2 |
| 22 | 1 | sparse | 16k | 4.047 | 3.560 (3.560; 0.366) | 0.038 | 0.296 | 7.941 | 125.9 | 130.8 | 125.1 | 123.4 |
| 22 | 1 | sparse | 64k | 4.047 | 11.619 (11.619; 1.194) | 0.038 | 0.296 | 16.000 | 62.5 | 63.7 | 62.3 | 61.9 |
| 22 | 1 | dense | 4k | 4.047 | 12.070 (12.070; 0.964) | 0.038 | 0.296 | 16.452 | 60.8 | 61.9 | 60.6 | 60.2 |
| 22 | 1 | dense | 16k | 4.047 | 48.445 (48.445; 3.854) | 0.038 | 0.296 | 52.827 | 18.9 | 19.0 | 18.9 | 18.9 |
| 22 | 1 | dense | 64k | 4.047 | 193.943 (193.943; 15.417) | 0.038 | 0.296 | 198.325 | 5.0 | 5.0 | 5.0 | 5.0 |
| 20 | 2 | sparse | 4k | 4.449 | 0.772 (0.772; 0.160) | 0.038 | 0.296 | 5.556 | 180.0 | 190.1 | 178.2 | 174.8 |
| 20 | 2 | sparse | 16k | 4.449 | 1.780 (1.780; 0.366) | 0.038 | 0.296 | 6.563 | 152.4 | 159.6 | 151.1 | 148.7 |
| 20 | 2 | sparse | 64k | 4.449 | 5.809 (5.809; 1.194) | 0.038 | 0.296 | 10.593 | 94.4 | 97.1 | 93.9 | 93.0 |
| 20 | 2 | dense | 4k | 4.449 | 6.035 (6.035; 0.964) | 0.038 | 0.296 | 10.819 | 92.4 | 95.0 | 92.0 | 91.1 |
| 20 | 2 | dense | 16k | 4.449 | 24.223 (24.223; 3.854) | 0.038 | 0.296 | 29.006 | 34.5 | 34.8 | 34.4 | 34.3 |
| 20 | 2 | dense | 64k | 4.449 | 96.972 (96.972; 15.417) | 0.038 | 0.296 | 101.755 | 9.8 | 9.9 | 9.8 | 9.8 |
| 20 | 1 | sparse | 4k | 4.449 | 1.545 (1.545; 0.160) | 0.038 | 0.296 | 6.328 | 158.0 | 165.8 | 156.7 | 154.0 |
| 20 | 1 | sparse | 16k | 4.449 | 3.560 (3.560; 0.366) | 0.038 | 0.296 | 8.343 | 119.9 | 124.3 | 119.1 | 117.6 |
| 20 | 1 | sparse | 64k | 4.449 | 11.619 (11.619; 1.194) | 0.038 | 0.296 | 16.402 | 61.0 | 62.1 | 60.8 | 60.4 |
| 20 | 1 | dense | 4k | 4.449 | 12.070 (12.070; 0.964) | 0.038 | 0.296 | 16.854 | 59.3 | 60.4 | 59.1 | 58.8 |
| 20 | 1 | dense | 16k | 4.449 | 48.445 (48.445; 3.854) | 0.038 | 0.296 | 53.228 | 18.8 | 18.9 | 18.8 | 18.7 |
| 20 | 1 | dense | 64k | 4.449 | 193.943 (193.943; 15.417) | 0.038 | 0.296 | 198.727 | 5.0 | 5.0 | 5.0 | 5.0 |
| 18 | 2 | sparse | 4k | 4.939 | 0.772 (0.772; 0.160) | 0.038 | 0.296 | 6.045 | 165.4 | 173.9 | 163.9 | 161.1 |
| 18 | 2 | sparse | 16k | 4.939 | 1.780 (1.780; 0.366) | 0.038 | 0.296 | 7.053 | 141.8 | 148.0 | 140.7 | 138.6 |
| 18 | 2 | sparse | 64k | 4.939 | 5.809 (5.809; 1.194) | 0.038 | 0.296 | 11.082 | 90.2 | 92.7 | 89.8 | 88.9 |
| 18 | 2 | dense | 4k | 4.939 | 6.035 (6.035; 0.964) | 0.038 | 0.296 | 11.308 | 88.4 | 90.8 | 88.0 | 87.2 |
| 18 | 2 | dense | 16k | 4.939 | 24.223 (24.223; 3.854) | 0.038 | 0.296 | 29.496 | 33.9 | 34.2 | 33.8 | 33.7 |
| 18 | 2 | dense | 64k | 4.939 | 96.972 (96.972; 15.417) | 0.038 | 0.296 | 102.245 | 9.8 | 9.8 | 9.8 | 9.8 |
| 18 | 1 | sparse | 4k | 4.939 | 1.545 (1.545; 0.160) | 0.038 | 0.296 | 6.818 | 146.7 | 153.3 | 145.5 | 143.2 |
| 18 | 1 | sparse | 16k | 4.939 | 3.560 (3.560; 0.366) | 0.038 | 0.296 | 8.833 | 113.2 | 117.1 | 112.5 | 111.2 |
| 18 | 1 | sparse | 64k | 4.939 | 11.619 (11.619; 1.194) | 0.038 | 0.296 | 16.892 | 59.2 | 60.3 | 59.0 | 58.6 |
| 18 | 1 | dense | 4k | 4.939 | 12.070 (12.070; 0.964) | 0.038 | 0.296 | 17.343 | 57.7 | 58.7 | 57.5 | 57.1 |
| 18 | 1 | dense | 16k | 4.939 | 48.445 (48.445; 3.854) | 0.038 | 0.296 | 53.718 | 18.6 | 18.7 | 18.6 | 18.6 |
| 18 | 1 | dense | 64k | 4.939 | 193.943 (193.943; 15.417) | 0.038 | 0.296 | 199.216 | 5.0 | 5.0 | 5.0 | 5.0 |
| 16 | 2 | sparse | 4k | 5.551 | 0.772 (0.772; 0.160) | 0.038 | 0.296 | 6.658 | 150.2 | 157.2 | 149.0 | 146.6 |
| 16 | 2 | sparse | 16k | 5.551 | 1.780 (1.780; 0.366) | 0.038 | 0.296 | 7.665 | 130.5 | 135.7 | 129.5 | 127.7 |
| 16 | 2 | sparse | 64k | 5.551 | 5.809 (5.809; 1.194) | 0.038 | 0.296 | 11.694 | 85.5 | 87.7 | 85.1 | 84.3 |
| 16 | 2 | dense | 4k | 5.551 | 6.035 (6.035; 0.964) | 0.038 | 0.296 | 11.920 | 83.9 | 86.0 | 83.5 | 82.8 |
| 16 | 2 | dense | 16k | 5.551 | 24.223 (24.223; 3.854) | 0.038 | 0.296 | 30.108 | 33.2 | 33.5 | 33.2 | 33.0 |
| 16 | 2 | dense | 64k | 5.551 | 96.972 (96.972; 15.417) | 0.038 | 0.296 | 102.857 | 9.7 | 9.8 | 9.7 | 9.7 |
| 16 | 1 | sparse | 4k | 5.551 | 1.545 (1.545; 0.160) | 0.038 | 0.296 | 7.430 | 134.6 | 140.2 | 133.6 | 131.7 |
| 16 | 1 | sparse | 16k | 5.551 | 3.560 (3.560; 0.366) | 0.038 | 0.296 | 9.445 | 105.9 | 109.3 | 105.3 | 104.1 |
| 16 | 1 | sparse | 64k | 5.551 | 11.619 (11.619; 1.194) | 0.038 | 0.296 | 17.504 | 57.1 | 58.1 | 57.0 | 56.6 |
| 16 | 1 | dense | 4k | 5.551 | 12.070 (12.070; 0.964) | 0.038 | 0.296 | 17.956 | 55.7 | 56.6 | 55.5 | 55.2 |
| 16 | 1 | dense | 16k | 5.551 | 48.445 (48.445; 3.854) | 0.038 | 0.296 | 54.330 | 18.4 | 18.5 | 18.4 | 18.4 |
| 16 | 1 | dense | 64k | 5.551 | 193.943 (193.943; 15.417) | 0.038 | 0.296 | 199.829 | 5.0 | 5.0 | 5.0 | 5.0 |
