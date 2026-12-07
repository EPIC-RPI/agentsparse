"""``Evaluator``: load a model once, evaluate a baseline and any number of specs on it.

Each ``run`` validates the spec and resolves the tasks *before* touching the
model (a typo should never cost a model load), injects, runs lm-eval
in-process, collects the policy stats, and always restores the model in a
``finally`` so the next run starts clean. The output is a result document
(``schema_version`` 1); see ``docs/schemas/result.schema.json``.

With a shared specification (``fixed_point.SharedSpec``) its ``params`` fill the
policy configs and, when it has ``quant``, every module-policy ``nn.Linear`` target
computes in fixed point (``fixed_point.py``). Every document carries a ``record``
block in the evidence-record vocabulary (``link``, ``tier``, ``metrics`` …) so the
hardware side can append it as a record without re-entering numbers.
"""

from __future__ import annotations

import contextlib
import copy
import json
import re
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .. import provenance as _provenance
from ..attention import ATTN_IMPL_KEY
from ..docpaths import beside, portable_document
from ..fixed_point import SharedSpec, apply_params, attach_fixed_point, detach_fixed_point
from ..inject import collect_stats, uninject
from ..metrics import summarize
from ..opbackend import summarize_links
from ..provenance import checkout_state, provenance
from ..sharedspec import LEGACY_LAW
from ..spec import Spec, SpecError, inject_spec, parse_spec
from ..targets import load_skeleton, match_spec
from .tasks import check_tasks, task_manager

SCHEMA_VERSION = 1
# lm-eval's HFLM computes log_softmax in the model dtype by default and sums each window's
# token log-probabilities in that dtype too (`float(logits.sum())` on a bf16 tensor rounds
# the window total to bf16: steps of 16-32 nats for a 2048-token window). On TinyLlama
# wikitext that put every word perplexity on a grid of ~0.0074. Scoring always runs in
# float32 (log_softmax from float32 logits, float32 per-window sums, Python-float total).
SOFTMAX_DTYPES = ("float32", "float64", "model")
DEFAULT_SOFTMAX_DTYPE = "float32"
SEEDS = {
    "random_seed": 0,
    "numpy_random_seed": 1234,
    "torch_random_seed": 1234,
    "fewshot_random_seed": 1234,
}


@contextlib.contextmanager
def quiet_git_probe():
    """lm-eval's ``get_git_commit_hash`` (``git describe --always`` in the current
    directory, whose error goes to the terminal: "fatal: not a git repository" on every
    run outside a checkout) replaced, for the ``with`` block, by the same question asked
    silently: the description, or None outside git. The document does not keep lm-eval's
    answer (the injector's own provenance is in ``_run_meta``)."""
    try:
        import lm_eval.evaluator as lev
    except ImportError:
        yield
        return
    before = getattr(lev, "get_git_commit_hash", None)
    if before is None:
        yield
        return

    def quiet() -> str | None:
        return (_provenance._git(Path.cwd(), "describe", "--always") or "").strip() or None

    lev.get_git_commit_hash = quiet
    try:
        yield
    finally:
        lev.get_git_commit_hash = before


def native_context(model) -> int | None:
    """The model's trained context length (``max_position_embeddings``), if declared."""
    cfg = getattr(model, "config", None)
    value = getattr(cfg, "max_position_embeddings", None)
    return int(value) if isinstance(value, int) else None


def context_warning(model, max_length: int | None) -> str | None:
    """A warning when the context cap exceeds the trained context: results are then
    out-of-distribution for the *baseline too* (e.g. TinyLlama at 4096 scores ~30× worse
    perplexity than at its native 2048)."""
    native = native_context(model)
    if native is not None and max_length is not None and max_length > native:
        return (
            f"--max-length {max_length} exceeds the model's trained context ({native}); the "
            "dense baseline itself will be out of distribution. Comparisons stay valid within "
            "the regime, but absolute numbers are not representative."
        )
    return None


def label_for(spec: Spec | None, shared: SharedSpec | None = None) -> str:
    """A filesystem-safe label: 'baseline' or policy + config, e.g. 'sparq-r32-k128';
    a fixed-point run appends ``-fxp-<shared spec file stem>``."""
    if spec is None:
        return "baseline"
    if shared is not None and shared.fixed_point:
        return label_for(spec) + re.sub(r"[^A-Za-z0-9._+-]+", "_", f"-fxp-{shared.stem}")
    return _policy_label([(c.policy.name, _label_config(c.config)) for c in spec.clauses])


#: ``unit_model`` config keys that say where the unit ran (or how its frames were
#: checked), not what it is
BACKEND_CONFIG = frozenset(
    ("backend", "backend_options", "backend_cfg", "frames_per_call", "sample_frames",
     "counters_every", "check", "check_seed")
)
#: config keys the record writer treats as where a policy's frames ran, never as a design
#: alternative: ``BACKEND_CONFIG`` and a policy's ``engine`` table (``scaled_page_attention``
#: computing its frames on a study unit through the operator runtime). They are left out of
#: the record's ``variant`` and ``params`` (a card run of one design on two bitstreams is one
#: design point with two runs) and named in its ``tools`` (``engine``, ``engine_backend``).
#: Documents written before 2026-11-24 carry the ``engine`` table in both; they are not
#: rewritten.
RECORD_BACKEND = BACKEND_CONFIG | {"engine"}
#: longest label kept verbatim (file names are limited to 255 bytes)
MAX_LABEL = 160


def _label_config(config: dict[str, Any] | None) -> dict[str, Any]:
    """A clause's config for its label: where a unit ran is shortened to the backend's
    name (``backend_options`` hold paths and notes that do not fit in a file name)."""
    config = dict(config or {})
    backend = config.get("backend")
    out = {k: v for k, v in config.items() if k not in BACKEND_CONFIG}
    if backend:
        out["on"] = backend
    return out


def _label_list(value: list | tuple) -> str:
    """A list config value in a label: its items joined by ``,`` (shown as ``_`` once the
    label is made filesystem-safe); a nested item as compact JSON."""
    return ",".join(
        str(v) if isinstance(v, (int, float, str)) and not isinstance(v, bool)
        else json.dumps(v, separators=(",", ":"), sort_keys=True)
        for v in value
    )


def _policy_label(clauses: list[tuple[str, dict[str, Any]]]) -> str:
    """``name-key value...`` per clause, clauses joined by ``+`` (filesystem-safe).

    A boolean reads ``key`` when true and ``no<key>`` when false, a list its items joined
    (``_label_list``). Labels written before 2026-11-21 dropped true booleans and lists, so
    a document's label from then cannot tell ``sink_block: true`` from its absence."""
    parts = []
    for name, config in clauses:
        bits = [name]
        for key, value in (config or {}).items():
            if isinstance(value, dict):  # nested parameters (unit_model's params)
                bits.extend(f"{k}{v}" for k, v in sorted(value.items()))
            elif key == "model" and isinstance(value, str) and ":" in value:
                mod, _, fn = value.partition(":")  # the unit's module tail and function
                bits.append(f"{mod.rsplit('.', 1)[-1]}.{fn}")
            elif isinstance(value, bool):
                bits.append(key if value else f"no{key}")
            elif isinstance(value, (list, tuple)):
                bits.append(f"{key}{_label_list(value)}")
            elif isinstance(value, (int, float, str)):
                bits.append(f"{key}{value}")
        parts.append("-".join(bits))
    label = re.sub(r"[^A-Za-z0-9._+-]+", "_", "+".join(parts))
    if len(label) > MAX_LABEL:  # keep it unique and short enough for a file name
        import hashlib

        label = label[: MAX_LABEL - 9] + "-" + hashlib.sha1(label.encode()).hexdigest()[:8]
    return label


def reference_block(reference: SharedSpec | None) -> dict[str, Any] | None:
    """What a result document keeps of ``--reference-spec`` (``injector.reference_spec``):
    enough for ``record_fields`` to decide the role from the document alone."""
    if reference is None:
        return None
    if reference.cell != "exact":
        raise SpecError(
            f"reference spec {reference.path}: its cell is {reference.cell_label}; the "
            "reference design (role baseline) has exact arithmetic"
        )
    return {"path": reference.path, "sha256": reference.sha256, "quant": reference.quant_json(),
            "law": reference.law if reference.fixed_point else None}


class Evaluator:
    """Holds one loaded lm-eval ``HFLM``; ``run`` evaluates specs against it."""

    def __init__(
        self,
        model_id: str,
        *,
        device: str = "cuda:0",
        dtype: str = "bfloat16",
        batch_size: int | str = "auto",
        max_length: int | None = None,
        softmax_dtype: str = DEFAULT_SOFTMAX_DTYPE,
        include_path: list[str] | None = None,
        chat_template: bool = False,
        log_samples: bool = False,
    ) -> None:
        """``include_path``: directories of out-of-tree lm-eval task YAML files;
        ``chat_template``: prompts through the model's chat template (lm-eval's
        ``apply_chat_template``; off by default: lm-eval's plain prompt);
        ``log_samples``: every example's output and scores written beside each result
        document as ``<stem>.samples.jsonl`` (``write_samples``)."""
        if softmax_dtype not in SOFTMAX_DTYPES:
            raise ValueError(f"softmax_dtype {softmax_dtype!r}: one of {list(SOFTMAX_DTYPES)}")
        self.model_id = model_id
        self.softmax_dtype = softmax_dtype
        self.device = device
        self.dtype = dtype
        self.batch_size = batch_size
        self.max_length = max_length
        self.include_path = [str(p) for p in include_path] if include_path else None
        self.chat_template = bool(chat_template)
        self.log_samples = bool(log_samples)
        self._lm = None
        self._skeleton = None
        self._task_cache: dict[str, dict[str, Any]] = {}
        self._context_warned = False

    # ------------------------------------------------------------------ model
    @property
    def loaded(self) -> bool:
        return self._lm is not None

    @property
    def lm(self):
        if self._lm is None:
            from lm_eval.models.huggingface import HFLM

            from .. import compressed_checkpoint as ckpt

            pretrained, extra = self.model_id, {}
            if ckpt.compressed_config(self.model_id) is not None:  # stored int8 codes kept
                pretrained = ckpt.load_model(self.model_id, device=self.device, dtype=self.dtype,
                                             float_weights=False)  # integer path only
                extra = {"tokenizer": str(ckpt.resolve_dir(self.model_id))}
                self.checkpoint = pretrained.tmi_checkpoint
            lm = HFLM(
                pretrained=pretrained,
                **extra,
                device=self.device,
                dtype=self.dtype,
                batch_size=self.batch_size,
                attn_implementation="eager",  # baselines stay eager: fair A/B
                max_length=self.max_length,
                **self.hflm_scoring_kwargs(),
            )
            if self.softmax_dtype != "model":
                import torch

                want = getattr(torch, self.softmax_dtype)
                if getattr(lm, "softmax_dtype", None) != want:
                    raise RuntimeError(
                        f"this lm-eval HFLM did not take softmax_dtype={self.softmax_dtype} "
                        "(it would score in the model dtype: bf16 window sums, perplexities "
                        "on a coarse grid); use an lm-eval whose HFLM takes it (0.4.13 does)"
                    )
            self._lm = lm
        return self._lm

    def hflm_scoring_kwargs(self) -> dict[str, Any]:
        """``HFLM`` keyword arguments for the log-likelihood precision (``softmax_dtype``).

        ``"model"`` keeps lm-eval's default (log_softmax and per-window sums in the model
        dtype; only for reproducing documents written before this option existed)."""
        if self.softmax_dtype == "model":
            return {}
        return {"softmax_dtype": self.softmax_dtype}

    @property
    def model(self):
        return self.lm.model

    def close(self) -> None:
        """Drop the model and free GPU memory."""
        if self._lm is not None:
            uninject(self._lm.model)
            self._lm = None
            import gc

            import torch

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def task_metadata(self, metadata: dict[str, Any] | None) -> dict[str, Any]:
        return {"pretrained": self.model_id, "tokenizer": self.model_id, **(metadata or {})}

    # ------------------------------------------------------------------ runs
    def _structure(self):
        """The loaded model if there is one, else a meta-device skeleton (cached)."""
        if self._lm is not None:
            return self._lm.model
        if self._skeleton is None:
            self._skeleton = load_skeleton(self.model_id)
        return self._skeleton

    def prepare(
        self,
        tasks: list[str],
        spec: Any = None,
        metadata: dict[str, Any] | None = None,
        shared: SharedSpec | None = None,
    ) -> tuple[Spec | None, dict[str, Any]]:
        """Validate spec and tasks without loading weights. Returns (spec, task versions).

        The spec is parsed (bad policy names/configs), then matched against the
        model structure on the meta device (a clause matching nothing is a
        ``SpecError`` naming the clause); tasks are resolved through lm-eval so
        missing task dependencies surface here. Task resolution is cached per
        (tasks, metadata). A shared spec's ``params`` are applied to the raw spec first.
        """
        if shared is not None and spec is not None and not isinstance(spec, Spec):
            spec, _ = apply_params(spec, shared.params)
        parsed = None if spec is None else (spec if isinstance(spec, Spec) else parse_spec(spec))
        warning = context_warning(self._structure(), self.max_length)
        if warning and not self._context_warned:
            self._context_warned = True
            print(f"warning: {warning}", file=sys.stderr)
        fixed_point = shared is not None and shared.fixed_point
        if parsed is not None and fixed_point and "module" not in parsed.kinds:
            raise SpecError(
                "the fixed-point path covers module-policy (nn.Linear) targets; this spec "
                "has only attention clauses"
            )
        if parsed is not None:
            for i, m in enumerate(match_spec(self._structure(), parsed)):
                if not m["matches"]:
                    raise SpecError(
                        f"spec clause {i} ({m['clause']}) matches nothing in {self.model_id}; "
                        f"run `tmi targets {self.model_id}` to see candidate names"
                    )
        key = json.dumps([list(tasks), self.task_metadata(metadata), self.include_path],
                         sort_keys=True, default=str)
        if key not in self._task_cache:
            self._task_cache[key] = check_tasks(list(tasks), self.task_metadata(metadata),
                                                self.include_path)
        return parsed, self._task_cache[key]

    def run(
        self,
        tasks: list[str],
        spec: Any = None,
        *,
        limit: int | float | None = None,
        metadata: dict[str, Any] | None = None,
        label: str | None = None,
        output_path: str | Path | None = None,
        dry_run: bool = False,
        shared: SharedSpec | None = None,
        cell_targets: list[str] | None = None,
        cell_mode: str = "auto",
        reference: SharedSpec | None = None,
        check_rows: int = 2,
        stream_stats: bool = False,
        cell_netlist: str | Path | None = None,
        cell_emu: str = "auto",
    ) -> dict[str, Any]:
        """Evaluate one spec (``None`` = baseline) and return the result document.

        ``shared`` is a shared specification: its ``params`` fill policy config fields and,
        when it has ``quant``, injected ``nn.Linear`` targets compute in fixed point; a
        non-exact cell applies to ``cell_targets`` (globs; default all) only.
        ``reference`` is the study's reference specification (exact cell): only a run with
        its quantization can carry ``record.role = "baseline"`` (``record_fields``).
        ``check_rows``: input vectors per call recomputed with the NumPy twin (fixed point).
        ``stream_stats``: per-target operand and accumulator statistics, written beside
        the document as ``<label>.stream.json`` (``stream_stats.py``).
        """
        import lm_eval

        ref_block = reference_block(reference)

        raw_spec = spec
        taken: dict[str, Any] = {}
        if shared is not None and spec is not None and not isinstance(spec, Spec):
            raw_spec, taken = apply_params(spec, shared.params)
        if spec is None:
            shared = None  # the float baseline: no targets to quantize
        parsed, versions = self.prepare(tasks, raw_spec, metadata)
        if shared is not None and shared.fixed_point and "module" not in parsed.kinds:
            raise SpecError("the fixed-point path covers module-policy (nn.Linear) targets")
        label = label or label_for(parsed, shared)
        if dry_run:
            return {
                "schema_version": SCHEMA_VERSION,
                "label": label,
                "dry_run": True,
                "tasks": versions,
                "spec": None if parsed is None else parsed.to_json(),
                "matches": None if parsed is None else match_spec(self._structure(), parsed),
                "shared_spec": None
                if shared is None
                else {"path": shared.path, "params_taken": taken, "numerics": shared.describe()},
            }

        lm = self.lm  # loads on first use
        started = time.time()
        # the code that runs: the checkout as the process imported it, not as it is when
        # the document is written (provenance.STARTUP_STATE)
        state = _provenance.STARTUP_STATE
        framework = _provenance.framework_version()  # agentsparse, if the run can use it
        # the study the run evaluates (the shared spec's, else the working directory's), as
        # the run begins: _run_meta.study_commit / study_dirty for the framework's import
        study = _provenance.study_start(
            Path(shared.path).parent if shared is not None and shared.path else None,
            Path.cwd())
        injection = None
        fixed: dict[str, Any] | None = None
        timing: dict[str, Any] = {}
        layer_stats: dict[str, Any] = {}
        try:
            if parsed is not None:
                injection = inject_spec(lm.model, parsed)
            if shared is not None and shared.fixed_point:
                fixed = attach_fixed_point(
                    lm.model,
                    shared,
                    cell_targets=cell_targets,
                    cell_mode=cell_mode,
                    check_rows=check_rows,
                    stream_stats=stream_stats,
                    cell_netlist=cell_netlist,
                    cell_emu=cell_emu,
                )
            attn = lm.model.config._attn_implementation
            if attn not in ("eager", ATTN_IMPL_KEY):
                raise RuntimeError(
                    f"model runs attn_implementation={attn!r}; baselines must stay eager"
                )
            # the protocol options only when set: a default run calls lm-eval as before
            protocol: dict[str, Any] = {}
            if self.chat_template:
                protocol["apply_chat_template"] = True
            if self.log_samples:
                protocol["log_samples"] = True
            with quiet_git_probe():
                raw = lm_eval.simple_evaluate(
                    model=lm,
                    tasks=list(tasks),
                    limit=limit,
                    task_manager=task_manager(self.task_metadata(metadata), self.include_path),
                    **SEEDS,
                    **protocol,
                )
            per_target = collect_stats(lm.model)
        finally:
            timing = detach_fixed_point(lm.model, layer_stats)
            uninject(lm.model)
        bad = engine_count_errors(per_target)
        if bad:  # never write a document whose engine counts are not this run's
            raise RuntimeError("the engine's counts are not this run's frames: "
                               + "; ".join(bad))

        doc = {
            "schema_version": SCHEMA_VERSION,
            "label": label,
            "results": raw.get("results", {}),
            "task_info": {
                t: {
                    "version": raw.get("versions", {}).get(t),
                    "n_samples": raw.get("n-samples", {}).get(t),
                }
                for t in raw.get("results", {})
            },
            "injector": {
                "spec": None if parsed is None else parsed.to_json(),
                "injected_targets": sorted(injection.targets) if injection else [],
                "summary": summarize(per_target),
                "per_target": per_target,
                "shared_spec": None
                if shared is None
                else {
                    "path": shared.path,
                    "sha256": shared.sha256,
                    "content": shared.raw,
                    "params_taken": taken,
                    "fixed_point": shared.fixed_point,
                    "numerics": shared.describe(),
                    "law": shared.law if shared.fixed_point else None,
                    "targets": fixed["targets"] if fixed else [],
                    "cell_targets": fixed["cell_targets"] if fixed else [],
                    "cell_mode": cell_mode if fixed and fixed["cell_targets"] else None,
                    "unit_targets": fixed["unit_targets"] if fixed else [],
                    "check_rows": check_rows if fixed else None,
                    "cell_netlist": (fixed or {}).get("cell_netlist"),
                    "cell_emu": cell_emu if (fixed or {}).get("cell_netlist") else None,
                    "per_target": timing,
                    "stream_stats": None,
                },
                "reference_spec": ref_block,
            },
            "_run_meta": {
                "model": self.model_id,
                "tasks": list(tasks),
                "limit": limit,
                "device": self.device,
                "dtype": self.dtype,
                "softmax_dtype": self.softmax_dtype,
                "batch_size": self.batch_size,
                "attn_implementation": attn,
                "max_length": lm.max_length,
                "native_context": native_context(lm.model),
                "max_gen_toks": lm.max_gen_toks,
                "task_metadata": self.task_metadata(metadata),
                "seeds": SEEDS,
                **self._protocol_meta(),
                "elapsed_s": round(time.time() - started, 1),
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                **provenance(self.device, state),
            },
        }
        paths = policy_paths_meta()
        if paths:  # the policy code loaded with --policy-path / TMI_POLICY_PATH
            doc["_run_meta"]["policy_paths"] = paths
        if framework is not None:  # agentsparse.bridge.evidence: tools.framework_ran
            doc["_run_meta"]["agentsparse"] = framework
            doc["_run_meta"]["agentsparse_at_end"] = _provenance.framework_version()
        doc["_run_meta"].update(_provenance.study_meta(study))
        end_state = checkout_state()
        if end_state != state:  # the checkout moved while the run was going
            doc["_run_meta"]["torch_model_injector_commit_at_end"] = end_state[0]
            doc["_run_meta"]["torch_model_injector_dirty_at_end"] = end_state[1]
        print(result_line(doc, timing), flush=True)  # the log alone shows the result
        if output_path is not None:
            resolved = writable_path(output_path, label)
            if resolved != Path(output_path):
                doc["_run_meta"]["output_fallback"] = str(resolved.resolve())
            output_path = resolved
        if layer_stats:
            from ..stream_stats import stats_path, write

            meta = {
                "label": label,
                "model": self.model_id,
                "workload": f"{','.join(tasks)}:limit={limit}:max_length={lm.max_length}",
                "shared_spec": shared.path if shared is not None else None,
                "numerics": shared.describe() if shared is not None else None,
            }
            if output_path is not None:
                if shared is not None and shared.path:  # docpaths: beside the stats file
                    meta["shared_spec"] = beside(shared.path, Path(output_path).parent)
                sp = write(stats_path(output_path), layer_stats, meta)
                doc["injector"]["shared_spec"]["stream_stats"] = str(sp.resolve())
            else:
                doc["injector"]["shared_spec"]["stream_stats"] = {**meta, "targets": layer_stats}
        backend = summarize_links(timing)
        backend_path = None
        if backend is not None and backend.get("mixed"):
            print(f"warning: {mixed_note(backend)}", file=sys.stderr, flush=True)
        if backend is not None:
            doc["injector"]["shared_spec"]["backend"] = backend
            if output_path is not None:
                backend_path = backend_artifact_path(output_path)
                backend_path.parent.mkdir(parents=True, exist_ok=True)
                backend_path.write_text(
                    json.dumps({"format": 1, "kind": "operator-backend", "label": label,
                                "honesty": WALL_CLOCK_NOTE, **backend}, indent=2, default=str)
                )
                doc["injector"]["shared_spec"]["backend_artifact"] = str(backend_path.resolve())
        doc["record"] = record_fields(doc, output_path)
        fn_rec = function_record(doc, output_path, backend_path)
        if fn_rec is not None:
            doc["records"] = [doc["record"], fn_rec]
        samples = raw.get("samples") if self.log_samples else None
        if samples and output_path is not None:
            doc["_run_meta"]["samples"] = samples_path(output_path).name
        if output_path is not None:
            # the paths it names: relative to the document or its study (docpaths), from
            # the directory it is actually written to (write_document may fall back)
            named, planned = doc, str(Path(output_path).resolve())

            def landed(at: Path, d: dict[str, Any]) -> dict[str, Any]:
                for block in (d.get("record"), *(d.get("records") or [])):
                    if isinstance(block, dict):  # the record cites the file written
                        block["artifacts"] = [str(at) if a == planned else a
                                              for a in block.get("artifacts") or []]
                return portable_document(d, at.parent)

            def text_for(at: Path) -> str:
                return json.dumps(landed(at, copy.deepcopy(named)), indent=2, default=str)

            out = write_document(Path(output_path), text_for, label)
            doc = landed(out.resolve(), doc)
            if samples:
                write_samples(samples_path(out), samples)
        return doc

    def _protocol_meta(self) -> dict[str, Any]:
        """The prompt protocol in ``_run_meta``, only where it is not the default (older
        documents have none of these keys)."""
        meta: dict[str, Any] = {}
        if getattr(self, "checkpoint", None):  # a compressed-tensors checkpoint's stored codes
            meta["compressed_checkpoint"] = self.checkpoint
        if self.chat_template:
            meta["chat_template"] = True
        if self.include_path:
            meta["include_path"] = list(self.include_path)
        return meta

    def sweep(
        self,
        tasks: list[str],
        specs: list[Any],
        *,
        baseline: bool = True,
        limit: int | float | None = None,
        metadata: dict[str, Any] | None = None,
        output_dir: str | Path | None = None,
        labels: list[str] | None = None,
        dry_run: bool = False,
        shared: SharedSpec | None = None,
        cell_targets: list[str] | None = None,
        cell_mode: str = "auto",
        reference: SharedSpec | None = None,
        check_rows: int = 2,
        stream_stats: bool = False,
        cell_netlist: str | Path | None = None,
        cell_emu: str = "auto",
    ) -> list[dict[str, Any]]:
        """Baseline (optional) then every spec, on the one loaded model. Validates all first.

        ``shared`` applies to every spec (not to the float baseline)."""
        points: list[Any] = ([None] if baseline else []) + list(specs)
        if labels is not None and len(labels) != len(specs):
            raise ValueError("labels must match specs one-to-one")
        reference_block(reference)  # a bad reference fails before the first model load
        for s in specs:  # fail on the last bad spec before the first model load
            self.prepare(tasks, s, metadata, shared)
        docs = []
        for i, s in enumerate(points):
            label = None
            if labels is not None and s is not None:
                label = labels[i - (1 if baseline else 0)]
            if s is not None and shared is not None:
                s_label = label or label_for(parse_spec(apply_params(s, shared.params)[0]), shared)
            else:
                s_label = label or label_for(None if s is None else parse_spec(s))
            out = None if output_dir is None else Path(output_dir) / f"{s_label}.json"
            docs.append(
                self.run(
                    tasks,
                    s,
                    limit=limit,
                    metadata=metadata,
                    label=label,
                    output_path=out,
                    dry_run=dry_run,
                    shared=shared,
                    cell_targets=cell_targets,
                    cell_mode=cell_mode,
                    reference=reference,
                    check_rows=check_rows,
                    stream_stats=stream_stats,
                    cell_netlist=cell_netlist,
                    cell_emu=cell_emu,
                )
            )
        return docs


def mixed_note(backend: dict[str, Any]) -> str:
    """Why a run whose targets ran on different backends has no function record."""
    where = sorted({f"{b.get('backend')} ({b.get('tier')})"
                    for b in (backend.get("per_target") or {}).values()})
    return (f"no function record written: the targets ran on different "
            f"{', '.join(backend.get('mixed') or [])} ({', '.join(where)}), and one function "
            f"record names one backend and tier; run them as separate evaluations")


def policy_paths_meta() -> list[dict[str, Any]]:
    """``_run_meta.policy_paths``: each loaded policy path with the code imported from it
    (``policies.loaded_policy_paths``: sha256, commit, dirty when it was loaded), and
    ``sha256_at_end`` when its files differ now (changed while the run went)."""
    from ..policies import loaded_policy_paths
    from ..provenance import code_state

    out = []
    for st in loaded_policy_paths():
        now = code_state(str(st["path"]))["sha256"]
        out.append({**st, **({"sha256_at_end": now} if now != st["sha256"] else {})})
    return out


def engine_count_errors(per_target: dict[str, dict[str, Any]]) -> list[str]:
    """Why the engine counts of a run's targets are not the frames the run sent (empty:
    they are). A policy whose frames ran on an engine (``scaled_page_attention`` with
    ``engine=``) reports the engine's totals (``engine_frames``, the same on every layer
    that shares it, ``engine_run_id``) and its own layer's frames (``engine_frames_sent``):
    per engine, the totals must be the sum over the layers, or the engine counted frames of
    another run (an engine object kept from an earlier run of the process). More than one
    engine in a run is an error too: a document has one engine table, the one the bridge
    reads, until the bridge reads several."""
    runs: dict[str, list[tuple[str, dict[str, Any]]]] = {}
    for name, entry in per_target.items():
        st = entry.get("stats") or {}
        if "engine_frames" in st and "engine_frames_sent" in st:
            runs.setdefault(str(st.get("engine_run_id")), []).append((name, st))
    bad = []
    if len(runs) > 1:  # until the bridge reads several engines a document has one
        bad.append(f"{len(runs)} engines in one run ({', '.join(sorted(runs))}): one engine "
                   "per document; the bridge reads one (engine_run.counters)")
    for rid, members in runs.items():
        totals = {int(st["engine_frames"]) for _, st in members}
        sent = sum(int(st["engine_frames_sent"]) for _, st in members)
        if totals != {sent}:
            bad.append(f"engine {rid}: {sorted(totals)} frames counted, {sent} sent by the "
                       f"{len(members)} target(s) of this run")
    return bad


# --------------------------------------------------------------------------- records
def _snake(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


_SCALE_SHORT = {"per_row_absmax": "row", "per_tensor_absmax": "tensor"}


def _shared_numerics(shared: dict[str, Any]) -> SharedSpec | None:
    """The document's shared spec re-parsed (defaults filled), or None if it does not
    parse (a document written by another version: fall back to its raw content)."""
    content = shared.get("content")
    if not isinstance(content, dict):
        return None
    import warnings

    from ..fixed_point import load_shared_spec

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return load_shared_spec(content)
    except SpecError:
        return None


def _quant_text(quant: dict[str, Any]) -> str:
    """``int8row`` when input and weight agree, else ``int8row-int4row`` (input, weight)."""
    parts = [
        f"{q.get('dtype')}{_SCALE_SHORT.get(q.get('scale'), q.get('scale'))}"
        for q in (quant["input"], quant["weight"])
    ]
    return parts[0] if parts[0] == parts[1] else "-".join(parts)


def document_law(shared: dict[str, Any]) -> str:
    """The linear law a fixed-point run computed with (``sharedspec.LAWS``), as the
    document recorded it (``injector.shared_spec.law``). A document without the key was
    written before laws were named, when ``div`` was the only one: never the spec content
    re-parsed today, whose default has changed since."""
    return str(shared.get("law") or LEGACY_LAW)


def law_text(law: str) -> str:
    """The law in words, for a record's note."""
    if law == "vllm":
        return ("linear law vllm (input codes round_half_even(x * fl32(qmax/absmax)), output "
                "s_x * fl32(s_w * fl32(acc)))")
    if law == LEGACY_LAW:
        return ("linear law div (input codes round_half_even(x / s_x), output fl32(acc) * "
                "fl32(s_x * s_w))")
    return f"linear law {law}"


def run_numerics(doc: dict[str, Any]) -> dict[str, Any]:
    """How the document's run computed: ``quant`` (None = float), ``law`` (the linear law,
    :func:`document_law`; None = float), ``cell`` (``exact`` or ``module:function``),
    ``cell_params``, ``cell_label``, ``cell_targets`` (where the cell ran; all targets when
    equal to ``targets``) and ``targets``."""
    inj = doc.get("injector", {})
    shared = inj.get("shared_spec") or {}
    out: dict[str, Any] = {
        "quant": None,
        "law": None,
        "cell": "exact",
        "cell_params": {},
        "cell_label": "exact",
        "cell_targets": [],
        "targets": [],
    }
    if not shared.get("fixed_point"):
        return out
    out["law"] = document_law(shared)
    parsed = _shared_numerics(shared)
    content = shared.get("content") or {}
    arith = content.get("arithmetic") or {}
    if parsed is not None:
        out["quant"] = parsed.quant_json()
        out["cell"], out["cell_params"] = parsed.cell, dict(parsed.cell_params)
    else:
        out["quant"] = content.get("quant")
        out["cell"] = arith.get("cell", "exact")
        out["cell_params"] = dict(arith.get("params") or {})
    out["targets"] = list(shared.get("targets") or [])
    out["cell_targets"] = list(shared.get("cell_targets") or [])
    if out["cell"] != "exact" and not out["cell_targets"]:
        out["cell"], out["cell_params"] = "exact", {}  # the cell ran nowhere
    from ..fixed_point import cell_label

    out["cell_label"] = cell_label(out["cell"], out["cell_params"])
    return out


def record_variant(doc: dict[str, Any]) -> str:
    """The record's ``variant``: policy, then (fixed point) operands and cell.

    ``<policy>[+fxp-<quant>+<cell>[@<cell targets>]]`` with ``<policy>`` the policy label
    (``identity``, ``topk_activation-k704-tielow_index``; ``dense`` without a policy),
    ``<quant>`` ``int8row`` (input and weight alike, ``row``/``tensor`` scale) or
    ``int8row-int4row`` (input, weight) followed by ``.<law>`` for any linear law but
    ``div`` (``identity+fxp-int8row.vllm+exact``: the ``div`` law's variants are the ones
    written before laws were named, so its old and new records are the same points and the
    ``vllm`` law's are different ones), ``<cell>`` ``exact`` or
    ``module:function[CORR=0,K=4]`` (``fixed_point.cell_label``) and ``@`` the targets the
    cell ran on, comma-separated, when it did not run on all of them. Examples:
    ``identity+fxp-int8row.vllm+exact`` (the default law), ``identity+fxp-int8row+exact``
    (law ``div``),
    ``identity+fxp-int8row+or_cells:mul_or_sm[CORR=0,K=4]@model.layers.10.mlp.down_proj``.
    A unit run that sent only ``sample_frames`` rows per call to its backend ends in
    ``+backend-sample<N>`` (``_sampled``): most of its rows are the in-process golden
    model's, so it is not the full run's point.
    """
    spec = doc.get("injector", {}).get("spec")
    clauses = [] if spec is None else (spec if isinstance(spec, list) else [spec])
    # Where a unit ran (its backend options, an engine table) is not a design alternative:
    # the tier and the tools say it.
    variant = _policy_label(
        [
            (c.get("policy", "?"),
             {k: v for k, v in (c.get("config") or {}).items() if k not in RECORD_BACKEND})
            for c in clauses
        ]
    )
    variant = variant or "dense"
    num = run_numerics(doc)
    if num["quant"] is None:
        return variant + _sampled(clauses)
    law = "" if num["law"] == LEGACY_LAW else f".{num['law']}"
    variant += f"+fxp-{_quant_text(num['quant'])}{law}+{num['cell_label']}"
    cells, targets = num["cell_targets"], num["targets"]
    if num["cell"] != "exact" and set(cells) != set(targets):
        variant += "@" + ",".join(cells)
    if doc.get("_run_meta", {}).get("compressed_checkpoint"):
        variant += "+stored-codes"  # a checkpoint's own weight codes, not re-quantized
    return variant + _sampled(clauses)


def _sampled(clauses: list[dict[str, Any]]) -> str:
    """``+backend-sample<N>`` for a run whose unit computed only ``N`` rows per call: the
    policy's ``sample_frames`` (the other rows from the in-process golden model) or, on
    ``sim``/``fastsim``, the runtime's ``backend_options.sample_frames`` (the runtime's golden
    bytes for the others): not the full run's point. Empty when no clause samples (or the
    unit ran in process)."""
    ns: set[int] = set()
    for c in clauses:
        cfg = c.get("config") if isinstance(c.get("config"), dict) else {}
        if cfg.get("backend") in (None, "golden"):
            continue
        if cfg.get("sample_frames") is not None:
            ns.add(int(cfg["sample_frames"]))
        opts = cfg.get("backend_options") if isinstance(cfg.get("backend_options"), dict) else {}
        if cfg.get("backend") in ("sim", "fastsim") and opts.get("sample_frames") is not None:
            ns.add(int(opts["sample_frames"]))  # the runtime simulates only that many
    return "".join(f"+backend-sample{n}" for n in sorted(ns))


def record_role(doc: dict[str, Any]) -> str:
    """``baseline`` only for the reference design: no policy or only identity policies,
    exact arithmetic, and, when the document names a reference spec
    (``injector.reference_spec``, ``tmi eval --reference-spec``), that spec's
    quantization (float when the reference has none). Without a reference spec any
    quantization with the exact cell counts. Everything else is a ``candidate``."""
    inj = doc.get("injector", {})
    spec = inj.get("spec")
    clauses = [] if spec is None else (spec if isinstance(spec, list) else [spec])
    identity = all(c.get("policy") in ("identity", "identity_attention") for c in clauses)
    num = run_numerics(doc)
    if not identity or num["cell"] != "exact":
        return "candidate"
    ref = inj.get("reference_spec")
    if ref is not None and num["quant"] != ref.get("quant"):
        return "candidate"
    if ref is not None and ref.get("quant") is not None and num["law"] != document_law(ref):
        return "candidate"  # the same operands under another linear law
    return "baseline"


def _unit_runs(inj: dict[str, Any]) -> list[tuple[str, str, dict[str, Any], str]]:
    """``(target, model, effective params, path)`` of every ``unit_model`` target."""
    out = []
    for name, entry in (inj.get("per_target") or {}).items():
        if entry.get("policy") == "unit_model":
            st = entry.get("stats") or {}
            out.append(
                (name, st.get("unit", "?"), st.get("unit_params") or {}, st.get("path", "?"))
            )
    return out


def _record_stats(inj: dict[str, Any]) -> dict[str, str]:
    """``Policy.record_stats`` of the policies of the document's spec (unknown policies
    contribute nothing)."""
    spec = inj.get("spec")
    clauses = [] if spec is None else (spec if isinstance(spec, list) else [spec])
    out: dict[str, str] = {}
    from ..policies import get_policy

    for c in clauses:
        try:
            out.update(getattr(get_policy(c.get("policy", "")), "record_stats", {}) or {})
        except KeyError:
            continue
    return out


def record_fields(doc: dict[str, Any], output_path: str | Path | None = None) -> dict[str, Any]:
    """The evidence-record fields of one result document (``link: accuracy``, ``tier:
    eval``), in the shape the hardware side's record builder takes. Metric names follow
    the record vocabulary where one applies (``ppl``, ``accuracy``, ``density``,
    ``bytes_read``); every task metric is also present as ``<task>_<metric>``.

    ``role`` is ``record_role``, ``variant`` is ``record_variant``; ``params`` are the
    policy config (one clause), the shared spec's ``params`` and the cell's
    ``arithmetic.params`` (a cell parameter whose name is already taken with another
    value is recorded as ``cell_<name>``)."""
    inj = doc.get("injector", {})
    shared = inj.get("shared_spec") or {}
    summary = inj.get("summary", {})
    from .compare import metrics_of

    metrics: dict[str, dict[str, Any]] = {}
    flat = metrics_of(doc)
    single = len({name.split("/", 1)[0] for name in flat}) == 1
    for name, value in flat.items():
        metric = name.split("/", 1)[1]
        metrics[_snake(name)] = {"value": value, "unit": "1"}
        if single and metric in ("word_perplexity", "perplexity"):
            metrics.setdefault("ppl", {"value": value, "unit": "ppl"})
        if single and metric == "acc":
            metrics["accuracy"] = {"value": value, "unit": "fraction"}
    if summary.get("mean_achieved_activation_density") is not None:
        metrics["density"] = {
            "value": summary["mean_achieved_activation_density"],
            "unit": "fraction",
        }
    if summary.get("total_weight_bytes_read") is not None:
        metrics["bytes_read"] = {"value": summary["total_weight_bytes_read"], "unit": "bytes"}
    for stat, unit in _record_stats(inj).items():
        # a count summed over targets, a worst case maximised, anything else the mean
        name = stat if stat.startswith("mean_") else f"mean_{stat}"
        value = summary.get(f"total_{stat}", summary.get(f"max_{stat}",
                                                         summary.get(name, summary.get(stat))))
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            metrics.setdefault(_snake(stat.removeprefix("mean_")), {"value": value, "unit": unit})
    spec = inj.get("spec")
    clauses = [] if spec is None else (spec if isinstance(spec, list) else [spec])
    params: dict[str, Any] = {}
    units = _unit_runs(inj)
    if len(clauses) == 1 and clauses[0].get("policy") == "unit_model":
        # The golden model's effective parameters (policy params + shared-spec params).
        params.update(units[0][2] if units else clauses[0].get("config", {}).get("params") or {})
    elif len(clauses) == 1:
        params.update({k: v for k, v in (clauses[0].get("config") or {}).items()
                       if k not in RECORD_BACKEND})
    params.update(shared.get("content", {}).get("params") or {})
    num = run_numerics(doc)
    for key, value in num["cell_params"].items():
        params[key if params.get(key, value) == value else f"cell_{key}"] = value
    meta = doc.get("_run_meta", {})
    if shared.get("fixed_point"):
        n_all = len(inj.get("injected_targets", []))
        cells = shared.get("cell_targets") or []
        cell = num["cell_label"]
        note = f"fixed point ({shared.get('numerics')}) on {len(shared.get('targets', []))} of "
        note += f"{n_all} targets; {law_text(num['law'])}"
        if "law" not in shared:
            note += " (written before laws were named)"
        if num["cell"] != "exact" and len(cells) == n_all:
            note += f"; cell {cell} on all of them"
        elif num["cell"] != "exact":
            shown = ", ".join(cells[:4]) + (", ..." if len(cells) > 4 else "")
            note += f"; cell {cell} on {len(cells)} of them ({shown}), exact products elsewhere"
    elif clauses:
        note = "floating-point policy evaluation (not the integer design)"
    else:
        note = "floating-point dense model"
    if units:
        models = sorted({u[1] for u in units})
        note += f"; unit golden model {', '.join(models)} on {len(units)} target(s) "
        note += f"({', '.join(sorted({u[3] for u in units}))} path)"
    ref = inj.get("reference_spec")
    if ref is not None:
        note += f"; reference spec {ref.get('path')}"
    ckpt = meta.get("compressed_checkpoint")
    if ckpt:
        note += f"; weights: the stored int8 codes and scales of {ckpt.get('path')}"
    artifacts = [shared.get("path")] if shared.get("path") else []
    if output_path is not None:
        artifacts.append(str(Path(output_path).resolve()))
    tools = {
        k: meta.get(k)
        for k in ("torch_model_injector", "torch", "transformers", "lm_eval")
        if meta.get(k)
    }
    if meta.get("torch_model_injector_dirty") is not None:
        # the producing code (read when the run started); older documents carry
        # "<commit>+dirty" in _run_meta.torch_model_injector_commit and no dirty flag
        tools["torch_model_injector_commit"] = meta.get("torch_model_injector_commit")
        tools["torch_model_injector_dirty"] = str(bool(meta["torch_model_injector_dirty"])).lower()
    paths = [p for p in meta.get("policy_paths") or [] if isinstance(p, dict)]
    if paths:  # the policy code the run loaded (plugin trees), ";" between paths
        for key in ("sha256", "commit", "dirty", "git"):
            tools[f"policy_path_{key}"] = ";".join(
                "" if p.get(key) is None else str(p[key]).lower() if key == "dirty"
                else str(p[key]) for p in paths)
    run_backend = shared.get("backend") or {}
    if run_backend.get("mixed"):  # say why the document has no function record
        tools["no_function_record"] = mixed_note(run_backend)
    engines = [c["config"]["engine"] for c in clauses
               if isinstance((c.get("config") or {}).get("engine"), dict)]
    if engines:
        # where the policy's frames ran (RECORD_BACKEND): named here, not in params/variant
        eng = engines[0]
        tools["engine"] = json.dumps(eng, sort_keys=True, separators=(",", ":"), default=str)
        tools["engine_backend"] = str(eng.get("backend", "fastsim"))
        note += (f"; frames computed by unit {eng.get('unit', 'op_spa')} on the "
                 f"{tools['engine_backend']} backend (engine), the model continued with its "
                 f"integers")
    emu = shared.get("cell_netlist")
    if emu:
        # The netlist path: the mode each cell target ran in, the netlist and its check.
        modes = sorted({str(t.get("mode")) for t in (shared.get("per_target") or {}).values()
                        if "netlist" in t})
        tools["cell_mode"] = ",".join(modes)
        tools["cell_netlist"] = str(emu.get("netlist_sha256"))
        artifacts.append(str(emu.get("manifest")))
        if emu.get("equivalence_record"):
            artifacts.append(f"record:{emu['equivalence_record']}")
        note += (f"; cell from its gate netlist ({emu.get('gates')} gates, sha256 "
                 f"{str(emu.get('netlist_sha256'))[:12]}, mode {tools['cell_mode']}), "
                 f"equivalence record {emu.get('equivalence_record')}")
    workload = (
        f"{meta.get('model')}:{','.join(meta.get('tasks', []))}:limit="
        f"{meta.get('limit')}:max_length={meta.get('max_length')}"
    )
    if meta.get("softmax_dtype") not in (None, "model"):
        # Scored in float (not in the model dtype): not comparable with older documents.
        workload += f":logprob={meta['softmax_dtype']}"
    if meta.get("chat_template"):
        # Prompted through the chat template: another protocol than the plain prompt.
        workload += ":chat"
    return {
        "link": "accuracy",
        "tier": "eval",
        "estimated": False,
        "ok": True,
        "role": record_role(doc),
        "variant": record_variant(doc),
        "params": params,
        "workload": workload,
        "metrics": metrics,
        "tools": tools,
        "artifacts": [str(a) for a in artifacts],
        "note": note,
    }


# --------------------------------------------------------------------------- backends
WALL_CLOCK_NOTE = (
    "wall-clock split of this evaluation run (host preparation, backend call, transfer, "
    "kernel, checks), measured to show where the time of a bit-exact function run went; "
    "it is not a speed measurement of the unit and never a speed-up claim: the in-process "
    "GPU path computes the same integers faster"
)


def backend_artifact_path(output_path: str | Path) -> Path:
    """``<label>.backend.json`` beside the result document."""
    p = Path(output_path)
    stem = p.name[: -len(".json")] if p.name.endswith(".json") else p.name
    return p.with_name(stem + ".backend.json")


def function_record(
    doc: dict[str, Any],
    output_path: str | Path | None = None,
    artifact: str | Path | None = None,
) -> dict[str, Any] | None:
    """The second record block of a run whose unit ran on the ``sim``, ``fastsim`` or
    ``card`` backend
    (operator interface spec, section 3): ``link: function`` at the backend's tier
    (``fpga`` for the card, ``sim_rtl`` for simulation, unless the session states another:
    the loopback fake says ``model``), with frames run, frames checked and mismatches,
    and the wall-clock split, which is never a speed claim. ``None`` for the in-process
    golden path and for the ``fake`` backend (a fake proves nothing about hardware), and
    for a run whose targets ran on different backends (``summarize_links``: ``mixed``):
    one record names one backend and tier."""
    inj = doc.get("injector", {})
    shared = inj.get("shared_spec") or {}
    b = shared.get("backend")
    if not b or b.get("backend") not in ("sim", "fastsim", "card"):
        return None
    acc = doc.get("record") or record_fields(doc, output_path)
    t = b["totals"]
    chk = b.get("check") or {}
    # frames the unit computed: on sim/fastsim the frames the runtime simulated (with its own
    # backend_options sample_frames it writes its golden model's bytes for the others)
    through = int(t.get("frames_simulated", t["frames_sent"]))
    runtime_golden = t["frames_sent"] - through
    metrics: dict[str, dict[str, Any]] = {
        "vectors": {"value": through, "unit": "count"},
        "frames_checked": {"value": t["frames_checked"], "unit": "count"},
        "mismatches": {"value": t["mismatches"], "unit": "count"},
        "backend_calls": {"value": t["backend_calls"], "unit": "count"},
        "resident_bytes": {"value": t["resident_bytes"], "unit": "bytes"},
        "targets": {"value": b["targets"], "unit": "count"},
    }
    if t["frames_checked"]:
        metrics["bit_exact"] = {"value": t["mismatches"] == 0, "unit": "bool"}
    rows = t.get("rows_total")  # documents written before 2026-11-25 have no row count
    golden_rows = rows - through if rows is not None else runtime_golden
    if runtime_golden:
        metrics["frames_runtime_golden"] = {"value": runtime_golden, "unit": "count"}
    if rows is not None:
        metrics["rows_total"] = {"value": rows, "unit": "count"}
        metrics["rows_from_golden"] = {"value": golden_rows, "unit": "count"}
        if rows:
            metrics["backend_coverage"] = {"value": through / rows, "unit": "fraction"}
    if "words_checked" in t:  # documents written before the full check have no words
        every = bool(chk.get("every_frame")) and not golden_rows
        metrics["words_checked"] = {"value": t["words_checked"], "unit": "count"}
        metrics["words_mismatched"] = {"value": t["words_mismatched"], "unit": "count"}
        metrics["check_every_frame"] = {"value": every, "unit": "bool"}
        if rows or t["frames_sent"]:  # checked through the backend, of the model's rows
            metrics["check_coverage"] = {
                "value": t["frames_checked"] / (rows or t["frames_sent"]), "unit": "fraction"}
        if not every and isinstance(chk.get("seed"), int):
            metrics["check_seed"] = {"value": chk["seed"], "unit": "1"}
    for key, value in t["wall_s"].items():
        metrics[f"wall_{key}_us"] = {"value": round(value * 1e6, 1), "unit": "us"}
    ppl = (acc.get("metrics") or {}).get("ppl")
    if ppl is not None:
        metrics["ppl"] = dict(ppl)
    note = (
        f"unit {b['unit']} on the {b['backend']} backend ({b['runtime']}) in the forward pass "
        f"of {b['targets']} target(s); {t['frames_sent']} frames through the backend, "
        f"{t['frames_checked']} compared exactly with the golden model, {t['mismatches']} "
        + ("mismatches; the model metric is that of the integers the backend returned. "
           if not golden_rows else
           f"mismatches; the model metric is computed on {golden_rows} of {rows} rows from "
           + ("the in-process golden model's output" if not runtime_golden else
              f"a golden model's output (the {b['backend']} runtime's for {runtime_golden})")
           + f" (sample_frames: only {through} rows were computed by the unit"
           + (f"; the {b['backend']} runtime simulated {through} of the {t['frames_sent']} "
              f"frames sent and returned its golden model's bytes for the others"
              if runtime_golden else "")
           + "), not on the backend's integers alone. ")
        + f"Wall-clock metrics (wall_*_us): {WALL_CLOCK_NOTE}"
    )
    if "words_checked" in t:
        if chk.get("every_frame") and not golden_rows:
            note += (f". Check: every frame, {t['words_checked']} output words compared with "
                     f"the in-process golden model before any rounding, "
                     f"{t['words_mismatched']} mismatching words in {t['mismatches']} frames")
        else:
            seed = chk.get("seed")
            given = "given" if chk.get("seed_given") else "drawn for this run"
            note += (f". Check: a sample, {t['frames_checked']} of {t['frames_sent']} frames "
                     f"({t['words_checked']} words), positions from seed {seed} ({given}); "
                     f"bit_exact is about those frames only")
        for e in (chk.get("first_mismatches") or [])[:4]:
            note += (f"; mismatch at {e['layer']} forward call {e['forward_call']} backend call "
                     f"{e['backend_call']} frame {e['frame']} output {e['output']}: backend "
                     f"{e['backend']}, golden {e['golden']}")
    if b.get("runtime_params") is not None:
        note += f". Runtime unit parameters {b['runtime_params']}"
        if b.get("dropped_params"):
            note += (f"; injector golden-model parameters not taken by the unit (dropped): "
                     f"{b['dropped_params']}")
    if b.get("record_note"):
        note += f". {b['record_note']}"
    if b.get("fake"):
        note = "LOOPBACK FAKE runtime, not hardware evidence; " + note
    artifacts = list(acc.get("artifacts") or [])
    if artifact is not None:
        artifacts.append(str(Path(artifact).resolve()))
    return {
        "link": "function",
        "tier": b["tier"],
        "estimated": False,
        "ok": t["mismatches"] == 0,
        "role": acc.get("role", "candidate"),
        "variant": acc.get("variant"),
        "params": dict(acc.get("params") or {}),
        "workload": acc.get("workload"),
        "metrics": metrics,
        "tools": dict(acc.get("tools") or {}),
        "artifacts": artifacts,
        "note": note,
    }


# --------------------------------------------------------------------------- writing
#: bytes a file name may have on the file systems in use, minus the longest suffix added
#: next to a result document (``.backend.json``, ``.stream.json``)
NAME_BYTES = 255 - len(".backend.json") + len(".json")


def _fallback(path: Path, label: str) -> Path:
    import hashlib

    stamp = time.strftime("%Y%m%dT%H%M%S")
    return path.with_name(f"run-{stamp}-{hashlib.sha1(label.encode()).hexdigest()[:8]}.json")


def writable_path(output_path: str | Path, label: str) -> Path:
    """``output_path``, or a short fallback name in the same directory when its name (with
    the longest sidecar suffix) would not fit in a file name; says so on stderr."""
    path = Path(output_path)
    if len(path.name.encode()) <= NAME_BYTES:
        return path
    alt = _fallback(path, label)
    print(f"warning: result file name for label {label[:60]!r}... is too long; writing "
          f"{alt} instead", file=sys.stderr)
    return alt


#: fields of a sample's ``doc`` kept in the samples file: no long text (the context)
SAMPLE_TEXT_MAX = 400
#: per-sample keys of lm-eval that are not written (the prompt, hashes, raw responses)
_SAMPLE_DROP = ("doc", "arguments", "resps", "filtered_resps", "target", "doc_hash",
                "prompt_hash", "target_hash")


def samples_path(output_path: str | Path) -> Path:
    """``<stem>.samples.jsonl`` beside the result document."""
    return Path(output_path).with_suffix(".samples.jsonl")


def sample_rows(samples: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """lm-eval's ``samples`` as one row per example: task, ``doc_id``, the document's
    short fields (strings of at most ``SAMPLE_TEXT_MAX`` characters, no ``context``),
    target, filtered responses and the example's metric values."""
    rows = []
    for task, rs in samples.items():
        for r in rs:
            doc = {k: v for k, v in (r.get("doc") or {}).items()
                   if k != "context" and not (isinstance(v, str) and len(v) > SAMPLE_TEXT_MAX)}
            rows.append({"task": task, "doc_id": r.get("doc_id"), "doc": doc,
                         "target": r.get("target"), "filtered_resps": r.get("filtered_resps"),
                         **{m: r[m] for m in r if m not in _SAMPLE_DROP}})
    return rows


def write_samples(path: Path, samples: dict[str, list[dict[str, Any]]]) -> Path:
    """Write ``sample_rows`` as JSON lines (``--log-samples``)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for row in sample_rows(samples):
            f.write(json.dumps(row, default=str) + "\n")
    return path


def write_document(path: Path, text: str | Callable[[Path], str], label: str) -> Path:
    """Write a finished run's document; a failure to write never discards it: the
    document goes to a fallback name in the same directory, then in the working
    directory, and the path is printed. Raises only when every attempt failed. ``text``
    may be a function of the file written (the document's relative paths are computed
    from where it lands)."""
    tried = []
    for p in (path, _fallback(path, label), Path.cwd() / _fallback(path, label).name):
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(text(p.resolve()) if callable(text) else text)
        except OSError as e:
            tried.append(f"{p}: {e}")
            print(f"warning: could not write the result document to {p}: {e}", file=sys.stderr)
            continue
        if tried:
            print(f"warning: the result document was written to {p}", file=sys.stderr)
        return p
    raise OSError("could not write the result document anywhere: " + "; ".join(tried))


def result_line(doc: dict[str, Any], timing: dict[str, Any] | None = None) -> str:
    """One line with the run's metrics and, for a unit on a runtime backend, its frames
    sent, checked and mismatching (printed before any file is written)."""
    from .compare import metrics_of

    parts = [f"result {doc.get('label')}:"]
    flat = metrics_of(doc)
    for name in sorted(flat):
        if name.rsplit("/", 1)[-1] in ("word_perplexity", "perplexity", "acc"):
            parts.append(f"{name} {flat[name]!r}")
    b = summarize_links(timing or {})
    if b is not None:
        t = b["totals"]
        parts.append(
            f"backend {b['backend']} ({b['runtime']}, unit {b['unit']}): {b['targets']} targets, "
            f"{t['backend_calls']} calls, {t['frames_sent']} frames sent, "
            f"{t['frames_checked']} checked, {t['mismatches']} mismatches"
        )
        if "words_checked" in t:
            parts.append(f"(check {(b.get('check') or {}).get('mode', 'sample')}: "
                         f"{t['words_checked']} words compared, {t['words_mismatched']} "
                         "mismatching)")
    return " ".join(parts)
