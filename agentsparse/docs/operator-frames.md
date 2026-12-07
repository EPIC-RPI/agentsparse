# Operator-frame captures (format `operator-frames` 1.1)

An operator-frame capture is a sequence of **frames** of one operator unit (one frame:
for an attention unit, one decode step of one KV head), with what each frame reads and
what it must return. It is the testbench input of a study's operator unit taken from a
real model run, or written from synthetic data. The reader and the reference writer are
`agentsparse.bridge.opframes` (NumPy only: no injector, no torch). The harness reads a
capture as a point of `harness_points.json` (`{"unit": U, "capture": "<stem>"}`), on the
`sim` and `fastsim` backends, in `asp harness sim` and in the `harness` step of
`asp regress`.

This format is not the tensor capture of `bridge.md` (an `nn.Linear`'s input, weight and
output); it is its operator-level counterpart, keyed by the unit's operand signature.

## Files

A capture is a pair beside each other, named by a common stem:

| File | Holds |
|---|---|
| `<stem>.frames.json` | the manifest (plain JSON, below) |
| `<stem>.npz` | the arrays (`numpy.savez`, no pickles) |

### Arrays

| Name | Shape | Holds |
|---|---|---|
| `stream` | `[F, ...]`, the stream operand's row shape | every frame's input row, in frame order (for the flagship engine: `64 + G*D` uint8, a 64-byte descriptor then `G` int8 queries) |
| `expected` | `[F, ...]`, the output's row shape | every frame's expected output row, in the signature's `out` dtype (int64 values, or the unit's output words as uint8: per query `D` int64 `acc` and one int64 `den`, zero-padded to 33 beats) |
| `resident.<operand>.<k>` | the operand's shape | a resident operand (a KV image of a layer and KV head); stored **once** however many groups name it (the writer compares contents) |
| `reads.index` | `[F + 1]` int64 | frame `i`'s reads are entries `index[i] .. index[i+1]-1` of the arrays below |
| `reads.operand`, `reads.purpose` | `[R]` int16 | codes into the manifest's `reads.operands` (resident operand names) and `reads.purposes` (free names: `cent`, `hdr`, `key`, ...) |
| `reads.offset`, `reads.bytes` | `[R]` int64 | each read's byte range, relative to its operand's start, in trace order |
| `frame.<key>` | `[F]` | a per-frame number (`sigma`, `scale` for the host's divide; `requests`), named in the manifest's `frame_values` |

`F` is the number of frames, `R` the reads of all frames (130 to 430 per frame for the
flagship engine: a trace belongs in arrays, not in JSON). Dtypes are those of the
signature (one of them where the signature allows a choice).

### Manifest

| Key | Meaning |
|---|---|
| `format` | `"operator-frames"` |
| `version` | `"1.1"` (`"1.0"` when no `frame_params`); a reader reads every 1.x and refuses another major version |
| `unit` | the unit's name (a framework unit, or a study's unit run from that study) |
| `signature` | the unit's operand signature (`harness.md`, *Operand signature*) as written |
| `params` | the unit build parameters the frames were made for (the flagship: `T`, `D`, `EXP_W`, `EXP_F`, `PAD`, `PAD_PCT`); they must equal the unit's (the harness refuses a capture made at another build point). In a 1.0 capture also the per-frame fields and per-call values |
| `frame_params` | 1.1, optional: what the frames' data is (the flagship: `REPR`, `LEVELS`, carried in every descriptor's flags); never compared with a unit parameter, so a study parameter of the same name cannot collide; no name in both `params` and `frame_params` |
| `calls` | the **groups**: list of `{"frames": [first, end), "resident": {operand: array name}, "params"?}` (`params`: the call's per-call values, the flagship's `G`), consecutive frames that share resident operands, each run as one call of the unit; together they cover `0..F` in order |
| `frames` | list of `F` entries, below |
| `reads` | `{"operands": [...], "purposes": [...]}` when the frames carry read traces |
| `frame_values` | the keys of the `frame.<key>` arrays |
| `provenance` | free object: at least `writer`, plus anything that traces the frames to their source (`source`, `seed`, `model`, a run id); the writer adds `created` (UTC) |

Each frame entry has the identity keys `model`, `layer`, `head` (the KV head), `step` (the
query position) and `call` (the model's call: a window or a decode forward, since steps
repeat across calls; any may be `null`), `group` (its entry of `calls`) and `index`
(added by the writer), and any non-numeric key the writer keeps (the selected pages). The
harness sums a group's read bytes into the call's `useful_bytes`; a frame's identity goes
into its per-frame records as `params.frame_<key>`.

## Checks

- `opframes.read` validates the pair (every key, the format and version, array names,
  row counts, dtypes against the signature, calls covering every frame in order, `reads`
  naming resident operands) and names every problem.
- `opframes.check(capture, golden)` runs the golden function on each call and compares
  frame by frame with `expected`; `asp bridge frames check <stem>` does it with the unit of
  the study at `-C` (exit 1 on any difference, naming the frame and its identity).
  `asp bridge frames info <stem>` summarizes a capture.
- In the harness, a capture point's call is bit-exact only when the simulated output
  equals both the golden model's and the capture's `expected`, row by row (per-frame
  `bit_exact` in the per-frame records).

## Writing one

```python
from agentsparse.bridge import opframes

opframes.write("captures/l03_kvh1", unit="attn", signature=SIGNATURE, params=PARAMS,
               calls=[{"stream": x,                  # [frames, FRAME_BYTES]
                       "resident": {"kv_image": image},
                       "expected": y,                # [frames, ...] in the out dtype
                       "frames": [{"model": "Llama-3.2-3B", "layer": 3, "head": 1,
                                   "step": t, "call": 0, "sigma": s, "scale": c,
                                   "reads": [{"operand": "kv_image", "offset": o,
                                              "bytes": n, "purpose": "key"}, ...]}
                                  for t in steps]}],
               provenance={"writer": "tmi capture", "source": "wikitext window 0"})
```

This is the shape the injector's export seam produces (`torch_model_injector.frames.
opframes_calls`): the writer turns each frame's `reads` list
into the `reads.*` arrays and its numbers into `frame.<key>` arrays.

The frame starter (`asp harness init UNIT --starter frame`) writes
`model/make_capture.py`, which writes two captures this way: seeded random frames, and a
tiny attention computation in NumPy (int8 keys in 16-token pages, queries, the pages
chosen by their int8 centroid scores, the expected outputs computed from the int8 tensors
independently of the unit's golden model).

## Raw frame logs (format `asp-frame-log` 1)

A capture is written by our tools from a model run. A
**frame log** is written by somebody else's simulation that runs the unit inside its own
dataflow (a C++ or HLS C simulation with the Verilated unit, `asp export cmodel`,
`docs/export.md`): per frame, the input row the unit received and the output row it
returned, plus the resident image the frames read. It needs no NumPy and no JSON library
on the writing side: one `fwrite` of each row per frame, and a manifest written once.
`agentsparse.bridge.framelog` reads, checks and (for tests) writes one.

| File | Holds |
|---|---|
| `<stem>.framelog.json` | the manifest, below |
| the records file (`records`) | the frames back to back: per frame `in_row_bytes` of its input (the stream bytes as the unit received them, whole beats: for op_spa the 64-byte descriptor and the queries, 576 bytes at `G = 4`, `D = 128`) then `out_row_bytes` of its output (op_spa: 33 beats per query, 4,224 bytes), in output order; or an `.npz` with arrays `stream` `[F, in_row_bytes]` and `out` `[F, out_row_bytes]` (uint8) |
| each resident file | a raw file: the operand's bytes as the unit addresses them (op_spa: the KV image, base 0 at the image's first byte), read as the signature's dtype; `{"path", "dtype", "shape"}` gives another dtype or a shape (C order); an `.npy` is the operand as the golden model takes it (use one for a `column`-layout operand) |

| Manifest key | Meaning |
|---|---|
| `format`, `version` | `"asp-frame-log"`, `"1"` |
| `unit` | the unit the frames ran on (`--unit` overrides; a study's unit is resolved in the study at `-C`) |
| `records` | the records file (`.bin` or `.npz`), relative to the manifest or absolute |
| `in_row_bytes`, `out_row_bytes` | the two row sizes of a record |
| `resident` | operand name -> file (above), every non-optional resident operand of the unit |
| `params` | optional: the call's parameters (per-call ones such as `DENSE`) |
| `calls` | optional: `[{"frames": [first, end), "params"?}, ...]`, consecutive, covering every frame; default one call over all frames |
| `frames` | optional: the frame count, checked against the records |
| `beat_bytes` | optional: the beat the output rows are padded to (default the slot's, 32) |
| `writer` | optional, free text |

`asp bridge frames check <stem>.framelog.json` (or the stem; `-C` the study) runs the
unit's golden model once per call on the logged input rows (cut to the stream row's bytes
when the signature fixes them) and the named image, pads each golden output row to whole
beats as the shell writes it, and compares it byte for byte with the logged output row:
`<k> of <n> logged frames equal <unit>'s golden model`, exit 1 naming the first differing
frames and bytes. A later write to the image (an appender adding tokens) is fine when no
logged frame reads what it changed; the check uses the image as the file holds it. The
package's tests write logs of golden frames and check them (`tests/test_framelog.py`):
every frame equal, and one changed output byte found with its frame and byte named.
