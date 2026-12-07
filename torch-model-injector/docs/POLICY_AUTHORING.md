# Writing a policy

Two kinds, one contract. Both are constructed from a JSON-serializable config
(recorded verbatim in `self.config`), attach to exactly one target, report
their achieved efficiency through `stats()`, and are fully undone by
`uninject`. `tmi new-policy NAME --kind module|attention` writes a working
skeleton and a test stub.

## Module policies (`Policy`)

Wrap a submodule's forward. Targets default to `nn.Linear`; selection is by
qualified-name globs (`include`/`exclude`) and an optional predicate.

```python
class MyPrune(Policy):
    name = "my_prune"                       # registry key; snake_case
    def __init__(self, sparsity: float = 0.5) -> None:
        if not 0 <= sparsity < 1: raise ValueError(...)   # validate here: tmi validate relies on it
        super().__init__(sparsity=sparsity)                # config for provenance
        ...
    def prepare(self, module): ...          # static transform at injection (keep what restore needs)
    def forward(self, module, x): return module(x)   # dynamic behaviour; default runs it unchanged
    def restore(self, module): ...          # undo prepare(); must be bit-exact
    def stats(self): return {"achieved_weight_sparsity": ..., "calls": ...}
```

`collect_stats` adds the wrapped module's parameter count, which `summarize`
uses to weight module-policy stats.

Declare which stats add up and which matter, so results summarize and compare
without your class being importable later:

```python
    summable_stats = ("weight_bytes_read",)          # summary gets total_weight_bytes_read
    headline_stats = ("achieved_activation_density", "columns_read")   # tmi compare columns
    def extras(self, module, x):                     # arrays tmi capture records per sample
        return {"selected": x.abs().topk(self.k, dim=-1).indices}
```

Only declared stats get `total_` sums (a sum of per-layer rates means
nothing). The other declarations:

- `max_stats`: worst cases per target (an accumulator high-water mark, a resident
  block count). The summary gets `max_<stat>` and no mean; a stat named `*_max` or
  `*_absmax` is treated as one even undeclared, unless it is listed in `rate_stats`.
- `record_stats`: `{stat: unit}` copied into the result document's evidence record
  (from `total_`, `max_` or `mean_`), so an accuracy record carries its traffic.
- `weight_stat`: the per-target stat that weights the summary's means (default:
  parameters for module policies, `kv_bytes_dense` for attention policies). If no
  target carries it the means are unweighted and `summary.weighting` says so. Use the hardware's vocabulary for efficiency (columns, bytes,
requests at a stated element width) and say in the docstring what the bytes
model assumes. On the fixed-point path (`--spec spec.json`) `module` is the
integer twin of the Linear: compute through `module(x)`; a policy that reads
`module.weight` itself is refused, because it would evaluate float.

## Attention policies (`AttentionPolicy`)

Replace the attention math of a transformers model. Integration goes through
transformers' registerable `AttentionInterface`: `inject` registers one
dispatch function under the key `tmi_attention` (and the eager mask builder
under the same key, so you receive the additive float mask eager attention
gets), stores your policy instance on each targeted attention module, and
switches `attn_implementation`; `uninject` reverses all of it. Untargeted
layers run the eager reference.

```python
class MyAttention(AttentionPolicy):
    name = "my_attention"
    def attention(self, module, query, key, value, attention_mask, *, scaling, dropout=0.0, **kw):
        # query (B, H, Lq, D); key/value (B, H_kv, Lkv, D); mask (B, 1, Lq, Lkv) additive or None
        # module.num_key_value_groups gives the GQA factor; repeat_kv() expands K/V
        # return (output (B, Lq, H, D), weights) — eager_attention() shows the exact reference
        ...
```

Rules that keep A/B comparisons fair:

- **Eager-equivalent exact path.** Whatever you compute exactly must match
  `eager_attention` op for op (float32 softmax, same order). Test the dense
  limit of your policy with `torch.equal` against `eager_attention`.
- **Prefill vs decode.** A full-sequence forward calls you with `Lq > 1`; a
  cached decode step with `Lq == 1` and `Lkv` = cache length. If your policy
  is a decode-time mechanism, implement a `prefill="dense"` mode as SparQ
  does, and state the mode in results.
- **Memory.** `(B, H, Lq, Lkv)` float32 tensors are the budget at long
  contexts; process query rows in chunks (SparQ's `q_chunk`).
- **Stats.** Report what you estimated and what you realized: for cache-read
  policies, bytes transferred vs dense (whole run and, when prefill is dense,
  sparse rows only), realized budgets, retained mass. Use `mean_kv_length`
  for the cache length per call and name attended-position counts
  `mean_attended_positions` so `tmi compare` columns line up.
- **Traffic self-check.** A policy that reports traffic overrides
  `dense_config(config, tokens)` (the config that reads everything a dense design
  reads) and `traffic_invariants(stats, dense)` (problems in its own `stats()`:
  per-operand bytes that do not sum to the total; at the dense setting, a ratio
  against the dense reference other than its dense value). `tmi validate SPEC
  --run` runs them on seeded synthetic operands (`selfcheck.check_traffic`), and a
  policy's tests call `check_traffic` at a few settings
  (`tests/test_traffic_check.py`). The two attention policies' rules are in their
  `traffic_invariants` docstrings. "The dense point reads exactly the dense
  reference" caught both accounting bugs of the scaled-page study by hand.

## Registering

- In this repo: add the class to `BUILTIN_POLICIES` in
  `policies/__init__.py` (`tmi new-policy` does it).
- Out of tree, no install: `tmi new-policy NAME --dir mypolicies/` writes the
  file and a test stub that loads it; pass `--policy-path mypolicies/` (a
  directory or one `.py` file, repeatable) to any `tmi` command, or set
  `TMI_POLICY_PATH`. From Python: `load_policy_path("mypolicies/")`.
- In your own package: an entry point, no edit here:

  ```toml
  [project.entry-points."torch_model_injector.policies"]
  my_attention = "mypkg.my_attention:MyAttention"
  ```

  After `pip install -e .`, `tmi policies` lists it and specs can name it.
- In a notebook: `register_policy(MyAttention)`.

## Testing a policy

Copy the shape of `tests/test_sparq.py`: a reference implementation of the
paper's algorithm for one query; exact equality in the dense limit; a
prefill-vs-decode consistency check; stats against the closed form; a
tiny-config Llama end to end (inject → forward → generate → uninject →
bit-exact restore).
