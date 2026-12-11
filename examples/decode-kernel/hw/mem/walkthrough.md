# Walkthrough: the decode kernel's memory tasks

Every AXI master of the kernel lives in a small HLS memory task (kernel contract C8: a
TAPA custom-RTL task cannot own one). Each task here is one C++ core, a template over its
stream types (`hw/hls/<task>.h`), compiled two ways: as a TAPA task (`tapa/dk_mem_tasks.h`),
whose memory is a `tapa::async_mmap` (five FIFO channels: read address, read data, write
address, write data, write response), and as a Vitis HLS top on `ap_fifo` ports
(`hw/hls/<task>.cpp`) for the framework's flow. A memory channel carries beat indices;
TAPA adds the buffer base, multiplies by 32 bytes and merges consecutive indices into AXI
bursts of up to 32 beats cut at 4 KiB (`detect_burst.v`, TAPA 0.1.20250815), with no limit
of its own on bursts outstanding. Responses return in request order.

The loop forms (measured under Vitis HLS 2023.2, the study's design log): an address goes out with a
non-blocking write; a word moves from an input into a two-entry output buffer (`skid2_s`)
and leaves it to the output in a later cycle, so no path runs from an input FIFO through
the task to an output FIFO in one cycle. The order queues of `kv_mem` and `attn_rmux` are
registers, and their counts change once a cycle; every decision of a cycle is taken on
the state at its start.

## skid_init
An empty two-entry buffer. 0 cycles.

## skid_pop
Offers the buffer's oldest word to the output with a non-blocking write when the buffer
held one at the start of the cycle. Combinational, 0 cycles (inside one loop trip).

## skid_push
Stores a word into the buffer's next entry; the caller checked that the buffer had room
at the start of the cycle (fill below 2). With one word in and one out a cycle the buffer
keeps the stream's full rate and adds one cycle of latency. Combinational, 0 cycles.

## cmd_fields
Cuts a 128-bit S1 command into opcode, phase, layer, flags, step, arg0, arg1 (contract 3.2).
Pure wiring, combinational.

## done_word
Builds a 128-bit S2 done token: value, unit, status, phase, layer (the counter index at
END). Combinational.

## w_rd_ok
Accepts a `w_rd STREAM` with at least one beat whose range stays below 2^32 beats.
Combinational; a refused STREAM still writes one zero beat with `last` (contract 3.9), so
the lane group never waits.

## w_rd_stream
One STREAM: beat indices `arg0 .. arg0 + arg1 - 1` go to the read-address channel one a
cycle, as far ahead of the data as the channel takes them; each returned beat goes to
`wb_k` with `last` on the command's final beat. Why this shape: the weight stream is the
token's time (contract 3.6), so the reader must keep one beat a cycle with requests
outstanding; issuing one index a cycle lets TAPA form the bursts. Timing: `arg1` cycles
plus the memory's round trip.

## w_rd_task
Commands in order until END; one invocation a kernel call (C13). No done token (lin4's
RUN covers it).

## kv_req_shape
The shape a K/V port serves: 1 to 16 beats, beat aligned, inside one 4 KiB page.
Combinational, 0 cycles. `attn_rmux` refuses on it (`rmux_port`), so that every refusal a
routed request can meet is the router's and carries its early status-9 token (review
a review). `kv_mem` applies it again (`kv_req_ok`) as a backstop that no request through
the router reaches.

## kv_req_ok
A read request is served when its shape is one the port serves (`kv_req_shape`); else it
is refused and answered with its count of zero-valued beats (one for a count of 0), with
the request's tag and `last` on the final beat. Combinational, 0 cycles (inside one trip
of `kv_mem_loop`). The per-port image bound for reads is `attn_rmux`'s (C10 as revised in
K1); `KV_BOUND = 1` builds it here too.

## kv_wr_ok
A write burst is written when it is beat aligned, inside one 4 KiB page and inside the
port's buffer (`addr + 32 beats <= kv_bytes`); else its beats are dropped and it is
answered SLVERR, which `kv_app` turns into status 5 with its ack. The buffer bound is
always on (a review): `tail_base` is host data, and the appends are the one writer
whose mistakes persist. A token's bursts all lie in its own page, so when `kv_bytes` is a
whole number of pages a token is written whole or not at all. Combinational, 0 cycles.

## kv_rd_issue
The read side's front: a request word is taken raw into a one-deep hold (`nxt`), checked
from that register the next cycle and queued (beats, tag, refused), then its beat indices
go to the read-address channel one a cycle. Every decision uses the state at the start of
the cycle. A request of 16 beats keeps one index a cycle; one of a single beat takes two.

## kv_rd_respond
The queue head's beats in request order, from the read-data channel or zeros for a
refused request, with its tag and `last`. One beat a cycle.

## kv_wr_issue
The write side: one burst word, then its beats read to the beat with `last` (contract 3.9:
a frame ends at `last`), the first `count` written whole (no strobes under TAPA, C27 as
revised in K1). A short or long frame, or a beat with a strobe cleared, fails the burst.
A failed burst is counted (`errs`, END counter 4) the cycle after its last beat, from a
register (`e_pend`; two last beats are at least three cycles apart, and the loop does not
end with one pending): revision n1, the path from the beat FIFO's word through the strobe
check into the 64-bit counter's carry chain missed 300 MHz in the 1B kernel (a project note).

## kv_wr_respond
TAPA's write responses come per AXI burst it formed, carrying `beats - 1`, which need not
match the appender's bursts (an `sv` beat and the keys after it are contiguous and merge).
The task adds up acknowledged beats and answers each appender burst once all its written
beats are acknowledged. `async_mmap` drops BRESP, so a memory-side error is never seen.

## kv_mem_counters
Five END tokens on S35: read beats, read requests, refused requests (status 7 when any),
write bursts, failed bursts (status 5 when any).

## kv_mem_task
One loop, one trip a cycle, serving both sides of the port until both ended (eoc from the
router, the end word from the appender) and everything is answered.

## kv_tok_read
Reads one S17 append frame to `last`, keeping six words and the header's fields.

## kv_tok_status
The append's status, in the contract's order:
- 8 when the frame is not six words or its `sv` is 0;
- 2 when the header disagrees with the command (layer, step), the slot is not below T, the
  page address is not beat aligned, or the held `sv` beat's slot does not hold the
  header's `sv`;
- 5 when the token's page passes the port's buffer (`page_addr + RAW_PAGE > kv_bytes`;
  the kernel's `dk_kv.token_fits`, contract 3.9 at edc092d).

The page bound is what makes an append whole or nothing. `kv_bytes` is a whole number of
4 KiB blocks, not of 2,080-byte pages, so a bound per burst (`kv_mem`'s, kept as the
backstop) would let a token's `sv` beat land and its values not.

A nonzero status issues no burst: the image's other tokens are never touched by a bad
frame. Combinational, 0 cycles.

## kv_burst
One write as one burst, or two cut at the 4 KiB boundary inside it (lower part first,
contract 3.5): a burst word before each part, the beats with every strobe set and `last`
on each part's final beat. Address arithmetic as the `write_token` of an earlier K/V-writer study of this project.

## kv_append
One APPEND: the frame, its check, three writes (the held `sv` beat whole at the page
address, the keys at `page + 2T + D slot`, the values at `page + 2T + TD + D slot`), the
responses of every burst, then the ack (S18) and the done token. The ack follows the write
responses (C7).

## kv_app_task
APPEND commands until END; END sends the end word to the memory task and one token with
the bursts written and the call's first nonzero status.

## row_rd_row
One row of `len` float32 (`len / 8` beats), two beats to a 512-bit word (the first beat in
lanes 0 to 7), `last` on the final word; a refused row writes zero words of the same
count (a refused count: one word).

## row_rd_task
`g_rd` (row = arg0, the gain row, bound `2L + 1`) and `r_rd` (row = the command's step:
the rope buffer's row s holds position `pos0 + s`, contract 3.4) on one core; count must be
the row length (`D_MODEL`, `HEAD_DIM`), else status 7.

## e_rd_token
The step's token: `forced[step]` from `tokin` (one 32-bit read) with the FORCED flag, else
arg0.

## e_rd_row
The token's embedding row (header word and `D_MODEL / 32` code words) as one frame on
`emb_row` (a stream this study proposes by name; the kernel study assigns its number), zeros for a token not below VOCAB.

## e_rd_task
EMBED commands until END: token, row, the token on `pr_tokin`, a done token whose value is
the token.

## t_rd_task
`t_rd`, the kvtab reader (the read master of `kvtab` had no owner, a review): per
ROW command (arg0 the layer, arg1 the beats `N_KV KVTAB_STRIDE / 32`) layer l's entries
through `w_rd_stream` (the same beat core), last on the final beat; a wrong count, a layer
past L or a void command reads nothing and sends a one-beat stub. `N_KV KVTAB_STRIDE / 32`
beats a command (40 at toy-D, 160 at l1b) plus the memory's round trip.

## rmux_port
The engine-local port of a request (global port `addr[30:28]`, local port `j / E`) and
whether it is served: `j < N_KV`, this engine's, no address bit above 30, `addr[27:0] + 32
beats <= kv_bytes` (C10 as revised in K1), and a shape the port serves (`kv_req_shape`:
1 to 16 beats, aligned, inside 4 KiB; a review). Every refusal is therefore this
unit's: answered with the request's count of zero-valued beats, after the call's early
status-9 token. Combinational, 0 cycles.

## rmux_issue
Forwards the held request to its port with bits 30:28 cleared (or drops it, refused) and
queues it. A request word is taken raw into `r1` and checked (`rmux_port`) from that
register into the hold a cycle later (revision n1, 2026-11-29: in the 1B kernel's routed
design the check on the word as it left its FIFO, eleven levels from the FIFO's pointer to
`h_ok`, missed 300 MHz; a project note). Each register is refilled only when it was empty at
the start of the cycle, and a word is taken only when the queue has room for it and a
held one (at most `KV_RQ - 2` queued, as before): one request every two cycles, one cycle
more from `areq` to the port. The eoc word passes `r1` and is forwarded to every port once
the hold is empty.

## rmux_respond
The queue head's beats in request order from its port's two-entry buffer, unchanged, or
zeros with its tag and `last` for a refused request, through a two-entry output buffer.
Each port's buffer refills from its response stream on its own fill, and the head's fields
are registers refreshed at the end of each cycle, so no FIFO access depends on which port
the head names (a dynamically selected FIFO read pipelined at II = 2). The head's beat is
read from its buffer before this cycle's refills (a refill writes the entry not read next,
so the word is the same; revision n1: Vitis HLS forwarded the refill's word to the head's
`last`, a path from the response FIFO to the queue count that missed 300 MHz in the 1B
kernel). One beat a cycle.

## rmux_task
One loop until the eoc is forwarded and every request answered; END tokens on S34: cycles
with a request outstanding, requests, refused requests (status 9 when any).

## p_site_bytes
The code count of an activation site (contract 3.8, S8): `D_MODEL`, `N_HEADS HEAD_DIM`,
`D_MODEL`, `D_FF`, `D_MODEL` for sites 0 to 4. Combinational, 0 cycles.

## p_layer_bytes
One layer's level-2 probe bytes: four taps (a header word and their codes) and the
`N_KV` frames' query codes. A constant, 0 cycles.

## p_rec_bytes
REC_BYTES(probe): 32 at level 0, plus `(L + 1)` block inputs at level 1, plus every layer's
level-2 bytes and the head tap at level 2. Combinational, 0 cycles.

## p_offset
The byte offset of a command's frame inside its step's record, in the order contract 3.8
lists the parts. Combinational, 0 cycles.

## p_write
One beat to the write channels, taking any write response that is waiting. One cycle.

## p_frame
One beat-wide probe frame (S30 tap, S31 query codes) read to `last`, its words written as
consecutive beats, at most the count's. One word a cycle.

## p_vec_frame
One S29 block-input frame read to `last`, each 512-bit word written as two beats. Two
cycles a word: block inputs are probed only at level 1 or 2, and a record made with
probes on carries no time metric (N61 §3.9).

## p_word0
A record's word 0 from the S32 token word, the held S33 token fed and the step, with the
magic. Combinational, 0 cycles.

## p_wr_task
Commands until END; each reads its frame to `last` whatever its status, writes its part of
step s's record, waits for the write responses of its beats, then answers its done token.
END answers one token: the bytes written, with the call's first nonzero status.

# The small-buffer masters and their clients (kernel 2026-11-28, contract 3.10)

At l1b, 23 weight readers and 8 K/V ports leave two of the platform's 33 HBM master
ports. So every small table sits in one of two buffers, each served by one master:
- `sba`, read only: the embedding rows, forced tokens, gain rows and kvtab;
- `sbb`, read and write: the RoPE rows, the status block and the dump.

Each master has three clients, each on its own request/response stream pair. A client keeps
its command and output streams. It loses its memory port and gains the pair.

The per-task-master forms of the clients stay, as separate TAPA tasks
(`tapa/dk_mem_tasks.h`), for the toys.

## sb_req_word
A request header: `[31:0]` the byte offset in the buffer, `[47:32]` beats, `[48]` write,
`[49]` end of call. `last` is set unless the request is a write, whose data words follow
on the same stream with `last` on the final one. Combinational.

## sb_hdr
The header's fields. Combinational.

## sbx_last
Whether a tagged request word ends its request. On sbb it is bit 256 of the 257-bit word;
on sba every request is one 52-bit word. Combinational.

## sbx_hdr
A tagged request word's fields: the header's, plus the client at `[51:50]`. Combinational.

## sbx_tag
The arbiter's tagged word for a client's header. It copies `[49:0]` and puts the client at
`[51:50]`; on sbb it also sets `last`, 0 when a write's data follow on the link.
Combinational.

## sb_status_word
The response's final word: `[7:0]` status (0, 8 or 9), `[23:16]` the client, `last`.
Combinational.

## sb_in
Whether a byte range lies wholly inside one region. Combinational.

## sb_region_ok
The one place a small-buffer request is checked. The request must:
- lie wholly inside one of the requesting client's regions (the configuration's
  constants, `model/config.py` `small_regions`, the kernel's `dk_pack.small_regions`);
- be beat aligned;
- ask at least one beat.

A request across two regions of one client (emb into tokin) is refused.
Combinational.

## sb_serve_read
One read. The beat addresses go out ahead of the data, one a cycle, through the same
non-blocking loop as the readers'. The data beats, then the status word naming the tag's
client, go to the link's answer stream (`xrsp`) through a two-entry skid buffer. A refused read sends exactly
`beats` zero beats and status 9, and issues no address. II = 1. The request's beats take
one a cycle plus the memory's round trip.

## sb_serve_write
One write. Each data word is read from the link's request stream (`xreq`, sbb only). A word within `beats`
of an accepted request goes to the write channels: address and data are tried in the same
cycle, with a pending pair kept when either is full. Once the frame's last word is in and
every written beat is acknowledged, the status word goes out:
- 9 when refused (its data dropped);
- 8 when the frame is not `beats` words long;
- else 0.

The server cannot know a frame's length before its last word arrives. So a short status-8
frame has its words written.

## sb_pick
Round-robin from the client after the last one served, over the clients that have not
ended and have a request word waiting. It tests only `empty()` on streams the arbiter alone
reads, so the read that follows never blocks. Combinational.

## sb_srv_task
The server, `sb_rd` or `sb_rw`: the task that owns the AXI master. It serves one tagged
request at a time from the link until the end-of-call word. The request loop is `pipeline
off` (a project note).
- **Read or write:** served by the loops above for the client in the tag.
- **Refusal, status 9:** the request is outside that client's regions, a write to `sba`, or
  a write by sbb's reader.
- **Planted faults:** `TB_DEFECT` 9 adds one beat to every address; 10 refuses every read.

## sb_arb_frame
A granted write's data words, to their last. On sbb they are forwarded to the link as
sent; on sba they are read and dropped, since the server refuses the write. One word a
cycle through a two-entry skid buffer. The client holds its frame before its header
(contract 3.10), so the words come at once.

## sb_arb_route
One answer from the link to the granted client, up to the word with `last`. One word a
cycle through a two-entry skid buffer; every read is guarded.

## sb_arb_task
The arbiter, `sb_arb_rd` or `sb_arb_rw`, placed with the clients. It does one whole request
at a time:
1. pick a client (`sb_pick`) and read its header;
2. an end of call marks the client ended; otherwise write the tagged header on the link,
   forward the write's data words (`sb_arb_frame`), and route the answer back
   (`sb_arb_route`);
3. only then pick again.

After all three clients have ended it writes one end-of-call word and returns. The request
loop is `pipeline off`.

So at most one request is on the link, and a client sees only its own answers.
Planted faults, for the negative controls:
- `TB_DEFECT` 8 routes the second read's answer to the next client;
- `TB_DEFECT` 12 tags every request with the next client.

Neither task holds memory of its own, only registers.

## sb_beats
A client's read of `n` beats into a 257-bit output stream (`e_rd`'s row, `t_rd`'s
entries): the request, then the data beats with `last` on the final one, then the status
word. A refused command (the client's own check) sends no request and writes the
per-task forms' one-beat stub. II = 1.

## sb_vec_row
The same for a vector row (`g_rd`, `r_rd`): pairs of beats become 512-bit words. A refused
command writes the per-task form's zero words, with no request. II = 1.

## e_rd_token_sb
The forced token: one read of the beat that holds `forced[step]`, at `SBA_TOK_BASE + 32
(step / 8)`, lane `step % 8`. The read is tried only after the request has gone out (the
form `e_rd_token` needed). A refused token read gives the row no read and stubs its
outputs, status 9.

## e_rd_task_sb
`e_rd_task` over `sba`: token, row, `tokin`, done token. The status is:
- 7 for a token not below VOCAB;
- else the mux's (9: the row's beats are zeros, a full-length frame);
- 0 for a void command.

At END: the done token, then the end-of-call request.

## row_rd_task_sb
`row_rd_task` over a small buffer. `g_rd` reads row arg0 at `SBA_GAIN_BASE`; `r_rd`
reads row step at `SBB_ROPE_BASE`. Checks and statuses are as before, with the mux's
status relayed. At END: the end-of-call request after the done token.

## t_rd_task_sb
`t_rd_task` over `sba`: layer arg0's `TAB_BEATS` beats at `SBA_TAB_BASE`.

## sb_status
The status word of the request just sent, read in a polling loop of its own. A blocking
read written after a write in straight-line code may be scheduled in the same state as
the write, or before it, because the two streams have no dependence. The read then holds
back the request it waits on.

This was found in the generated RTL: `p_frame_sb`'s stub path had the frame's final word
and the status read in one state (ST_5), and the co-simulation of `sbb_join` (pwr_p2's
one-word stub tap) hung at 900 s. With the loop, the read is a region of its own, entered
after the final write. It costs one poll a cycle until the word comes, about two cycles a
request.

## p_frame_sb
One probe frame as one write request of `want` beats. The words written are the
per-task form's: at most `want`, and not a word whose `last` comes early. Each is sent
one word late so that the frame's final data beat carries `last`. A one-word stub frame
still sends one zero word, so that the write has a frame (status 8). II = 1.

## p_vec_frame_sb
The same for an S29 vector frame: two beats a word, lanes 0 to 7 first.

## p_wr_task_sb
`p_wr_task` over `sbb`. Each record part is one write request at `SBB_DUMP_BASE + step
REC_BYTES + offset`; word 0 is a one-beat request. Each request waits for its status
word, which the client relays when its own status is 0. A QCODES command is `N_KV`
requests, one a frame. At END: the done token, then the end-of-call request.

