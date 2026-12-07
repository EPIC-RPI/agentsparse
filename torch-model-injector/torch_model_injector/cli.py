"""``tmi``: the command line for torch-model-injector.

    tmi policies                      what can be injected, with config fields
    tmi targets MODEL [--spec S]      what a spec would hit in a model (no weights loaded)
    tmi tasks                         curated tasks and their regime knobs, per policy kind
    tmi validate SPEC [--model M] [--run]  check a spec offline (skeleton; traffic self-check)
    tmi eval -m M -t T [--spec S]...  baseline + specs on one loaded model, then compare
    tmi capture -m M --target GLOB    record real input/weight/output tensors of a module
    tmi sweep DIR --out O --lanes N -- EVAL_ARGS   specs over lanes, resumable
    tmi compare A.json B.json ...     deltas vs a baseline, markdown or JSON; warns when
                                      the runs differ in scoring precision or context
    tmi new-policy NAME --kind K      scaffold a policy file, test stub, registry entry
    tmi approx-check -m M --ops OPS --out DIR   clean model against one operation replaced
                                      by its hardware definition (docs/APPROX_CHECK.md)
    tmi calibrate, tmi hwcost         SparQ study commands: with --policy-path
                                      <checkout>/studies/tmi_studies (the plugin tree)

Every subcommand takes ``--json`` for machine-readable output where it makes
sense, and ``--policy-path DIR_OR_FILE`` (repeatable; also ``TMI_POLICY_PATH``) to
load out-of-tree policies without installing them. Policy specs are JSON strings,
``@path`` files or plain paths. A *shared specification* (``{"format": 1, "params",
"quant", "arithmetic"}``) given to ``--spec`` selects the fixed-point path.

Needs the hardware framework (``agentsparse`` importable; in the public repository the
sibling directory ``../agentsparse``, e.g. ``PYTHONPATH=../agentsparse``): ``approx-check``,
the ``sim``, ``fastsim`` and ``card`` backends of ``unit_model`` and of the study engines,
and operator-frame captures. Everything else runs without it.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any


def _read_spec(raw: str) -> Any:
    if raw.startswith("@"):
        raw = Path(raw[1:]).read_text()
    elif not raw.lstrip().startswith(("{", "[")) and Path(raw).is_file():
        raw = Path(raw).read_text()
    return json.loads(raw)


def _split_specs(raws: list[str]) -> tuple[list[Any], Any]:
    """Policy specs and at most one shared specification (``fixed_point.SharedSpec``)."""
    from .fixed_point import is_shared_spec, load_shared_spec
    from .spec import SpecError

    specs, shared = [], None
    for raw in raws:
        try:
            doc = _read_spec(raw)
        except (json.JSONDecodeError, OSError) as e:
            _die(f"bad spec {raw!r}: {e}")
        if not is_shared_spec(doc):
            specs.append(doc)
            continue
        if shared is not None:
            _die("give one shared specification (spec.json) per invocation")
        path = raw[1:] if raw.startswith("@") else raw
        try:
            shared = load_shared_spec(path if Path(path).is_file() else doc)
        except SpecError as e:
            _die(str(e))
    return specs, shared


def _die(msg: str, code: int = 2) -> None:
    print(f"error: {msg}", file=sys.stderr)
    sys.exit(code)


# --------------------------------------------------------------------------- policies
def cmd_policies(args: argparse.Namespace) -> None:
    from .policies import all_policies
    from .spec import describe_policy

    descs = [describe_policy(cls) for _, cls in sorted(all_policies().items())]
    if args.json:
        print(json.dumps(descs, indent=2, default=str))
        return
    for d in descs:
        print(f"{d['name']}  [{d['kind']}]  — {d['summary'] or d['class']}")
        for p in d["params"]:
            default = "required" if p["required"] else f"default={p['default']!r}"
            print(f"    {p['name']}: {p['type'] or 'any'}  ({default})")
        if args.verbose and d["doc"]:
            print("    " + d["doc"].replace("\n", "\n    "))
        print()


# --------------------------------------------------------------------------- targets
def cmd_targets(args: argparse.Namespace) -> None:
    from .spec import SpecError, parse_spec
    from .targets import compact, describe_targets, load_skeleton, match_spec

    try:
        model = load_skeleton(args.model)
    except Exception as e:  # noqa: BLE001
        _die(f"could not build {args.model!r} on the meta device: {e}")
    desc = describe_targets(model)
    out: dict[str, Any] = {"model": args.model, **desc}
    if args.spec:
        try:
            spec = parse_spec(_read_spec(args.spec))
        except SpecError as e:
            _die(str(e))
        out["spec_matches"] = match_spec(model, spec)
    if args.json:
        print(json.dumps(out, indent=2, default=str))
        return
    print(f"{desc['model_class']}  ({desc['parameters'] / 1e6:.1f}M params)")
    print(f"\n{len(desc['linear'])} nn.Linear targets (module policies):")
    for group, names in _group_by_suffix(desc["linear"]).items():
        first = next(e for e in desc["linear"] if e["name"] in names)
        print(
            f"  *.{group}  ×{len(names)}  [{first['in_features']}→{first['out_features']}]"
            f"  e.g. {names[0]}"
        )
    print(f"\n{len(desc['attention'])} attention targets (attention policies):")
    if desc["attention"]:
        a = desc["attention"][0]
        print(
            f"  {a['class']}: heads={a['heads']} kv_heads={a['kv_heads']} head_dim={a['head_dim']}"
            f"  names {compact([x['name'] for x in desc['attention']])}"
        )
    if args.spec:
        print("\nspec matches:")
        for i, m in enumerate(out["spec_matches"]):
            flag = "" if m["matches"] else "   <-- matches nothing"
            print(
                f"  clause {i} {m['clause']['policy']}: {len(m['matches'])} target(s)"
                f" {compact(m['matches'])}{flag}"
            )
        if any(not m["matches"] for m in out["spec_matches"]):
            sys.exit(1)


def _group_by_suffix(entries: list[dict[str, Any]]) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {}
    for e in entries:
        parts = e["name"].split(".")
        suffix = ".".join(p for p in parts[-2:] if not p.isdigit()) if len(parts) > 1 else parts[-1]
        groups.setdefault(suffix, []).append(e["name"])
    return groups


# --------------------------------------------------------------------------- tasks
def cmd_tasks(args: argparse.Namespace) -> None:
    from .eval.tasks import CATALOG, missing_requirements

    rows = [{**e, "missing": missing_requirements(e)} for e in CATALOG]
    if args.kind:
        rows = [e for e in rows if args.kind in e.get("policies", [])]
    if args.json:
        print(json.dumps(rows, indent=2))
        return
    for e in rows:
        miss = f"   MISSING: pip install {' '.join(e['missing'])}" if e["missing"] else ""
        print(f"{e['task']}  — {e['kind']}{miss}")
        print(f"    policies:  {', '.join(e.get('policies', []))}")
        print(f"    metric:    {e['metric']}")
        print(f"    regime:    {e['regime']}")
        print(f"    suggested: {e['suggested']}")
        if e["notes"]:
            print(f"    notes:     {e['notes']}")
        print()


# --------------------------------------------------------------------------- validate
def cmd_validate(args: argparse.Namespace) -> None:
    from .spec import SpecError, parse_spec

    try:
        spec = parse_spec(_read_spec(args.spec))
    except (SpecError, json.JSONDecodeError, OSError) as e:
        _die(str(e), 1)
    report: dict[str, Any] = {"ok": True, "clauses": spec.to_json(), "kinds": sorted(spec.kinds)}
    if args.model:
        from .targets import load_skeleton, match_spec

        matches = match_spec(load_skeleton(args.model), spec)
        report["matches"] = matches
        if any(not m["matches"] for m in matches):
            report["ok"] = False
    if args.run:
        from .selfcheck import check_traffic

        report["traffic"] = []
        for c in spec.clauses:
            try:
                r = check_traffic(c.policy.name, c.config)
            except (ValueError, RuntimeError, TypeError) as e:
                r = {"policy": c.policy.name, "checked": False, "note": None,
                     "problems": [f"the self-check could not run the policy: {e}"]}
            report["traffic"].append(r)
            if r["problems"]:
                report["ok"] = False
    if args.json:
        print(json.dumps(report, indent=2, default=str))
    else:
        n = len(spec.clauses)
        print(f"spec {'ok' if report['ok'] else 'NOT ok'}: {n} clause(s), kinds "
              f"{report['kinds']}")
        for i, m in enumerate(report.get("matches", [])):
            print(
                f"  clause {i}: {len(m['matches'])} target(s)"
                + ("" if m["matches"] else "   <-- matches nothing")
            )
        for i, r in enumerate(report.get("traffic", [])):
            if not r["checked"] and not r["problems"]:
                print(f"  clause {i} ({r['policy']}): traffic not checked ({r['note']})")
                continue
            ran = sum("problems" in p for p in r.get("points", []))
            head = (f"  clause {i} ({r['policy']}): traffic self-check on {ran} point(s)"
                    + (f" ({r['note']})" if r.get("note") else ""))
            print(head + (": ok" if not r["problems"] else f": {len(r['problems'])} problem(s)"))
            for prob in r["problems"]:
                print(f"    error: {prob}")
    if not report["ok"]:
        sys.exit(1)


# --------------------------------------------------------------------------- eval
def cmd_eval(args: argparse.Namespace) -> None:
    from .eval.compare import compare, markdown
    from .eval.evaluator import Evaluator
    from .spec import SpecError

    specs, shared = _split_specs(args.spec or [])
    if shared is not None and not specs:
        _die(
            "a shared specification applies to policy specs; give at least one --spec policy "
            '(for a fixed-point dense run use \'{"policy": "identity", "include": [...]}\')'
        )
    if shared is not None:
        print(f"shared spec {shared.path}: {shared.describe()}", file=sys.stderr)
    reference = None
    if args.reference_spec:
        from .fixed_point import load_shared_spec

        path = args.reference_spec.removeprefix("@")
        try:
            reference = load_shared_spec(path)
        except (OSError, SpecError) as e:
            _die(f"--reference-spec {path}: {e}")
        if reference.cell != "exact":
            _die(
                f"--reference-spec {path}: cell {reference.cell_label}; the reference design "
                "has exact arithmetic (an approximate cell is always a candidate)"
            )
    metadata = json.loads(args.metadata) if args.metadata else None
    tasks = args.tasks.split(",")
    baseline = args.baseline or not specs
    ev = Evaluator(
        args.model,
        device=args.device,
        dtype=args.dtype,
        batch_size=args.batch_size,
        max_length=args.max_length,
        softmax_dtype=args.softmax_dtype,
        include_path=args.include_path,
        chat_template=args.chat_template,
        log_samples=args.log_samples,
    )
    try:
        docs = ev.sweep(
            tasks,
            specs,
            baseline=baseline,
            limit=args.limit,
            metadata=metadata,
            output_dir=args.output_dir,
            labels=args.label or None,
            dry_run=args.dry_run,
            shared=shared,
            cell_targets=args.cell_target,
            cell_mode=args.cell_mode,
            reference=reference,
            check_rows=args.check_rows,
            stream_stats=args.stream_stats,
            cell_netlist=args.cell_netlist,
            cell_emu=args.cell_emu,
        )
    except (SpecError, RuntimeError) as e:
        _die(str(e), 1)
    finally:
        ev.close()
    if args.dry_run:
        print(json.dumps(docs, indent=2, default=str))
        return
    if args.output and len(docs) == 1:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(docs[0], indent=2, default=str))
    cmp = compare(docs, columns=_columns(args.columns))
    if args.json:
        print(json.dumps(cmp, indent=2, default=str))
    else:
        print(markdown(cmp))


def _columns(raw: str | None) -> list[str] | str | None:
    if raw is None:
        return None
    return "all" if raw == "all" else [c.strip() for c in raw.split(",") if c.strip()]


# --------------------------------------------------------------------------- sweep
SWEEP_OWNS = ("--output-dir", "-o", "--output", "--label", "--baseline", "--dry-run")


def cmd_sweep(args: argparse.Namespace) -> None:
    from . import sweep
    from .fixed_point import is_shared_spec
    from .spec import SpecError, parse_spec

    eval_args = list(args.eval_args or [])
    if eval_args[:1] == ["--"]:
        eval_args = eval_args[1:]
    owned = [a for a in eval_args if a.split("=", 1)[0] in SWEEP_OWNS]
    if owned:
        _die(f"tmi sweep sets {', '.join(sorted(set(owned)))} itself; give --out, "
             "--baseline and --dry-run before the eval arguments")
    if not any(a in ("-m", "--model") or a.startswith("--model=") for a in eval_args) or not \
            any(a in ("-t", "--tasks") or a.startswith("--tasks=") for a in eval_args):
        _die("give the tmi eval arguments after --: at least -m MODEL -t TASKS")
    try:
        files = sweep.spec_files(Path(args.specs_dir))
    except FileNotFoundError as e:
        _die(str(e))
    for f in files:  # every spec checked before any lane loads a model
        try:
            doc = _read_spec(str(f))
            if is_shared_spec(doc):
                raise SpecError("a shared specification; pass it as --spec after --")
            parse_spec(doc)
        except (SpecError, json.JSONDecodeError, OSError) as e:
            _die(f"{f}: {e}", 1)
    try:
        report = sweep.run(args.specs_dir, args.out, lanes=args.lanes, eval_args=eval_args,
                           baseline=args.baseline, policy_paths=args.policy_path,
                           dry_run=args.dry_run)
    except (ValueError, FileNotFoundError) as e:
        _die(str(e))
    if args.json:
        print(json.dumps(report, indent=2, default=str))
    if report["failed"]:
        sys.exit(1)


# --------------------------------------------------------------------------- compare
def cmd_compare(args: argparse.Namespace) -> None:
    from .eval.compare import compare, load_docs, markdown

    docs = load_docs(args.docs)
    base = None
    if args.baseline:
        names = [d["_path"] for d in docs] + [d["label"] for d in docs]
        if args.baseline not in names:
            _die(f"--baseline {args.baseline!r} is not one of the documents")
        base = names.index(args.baseline) % len(docs)
    try:
        cmp = compare(docs, base, columns=_columns(args.columns))
    except KeyError as e:
        _die(str(e.args[0]))
    # on stderr, so the table and the JSON stay clean for a pipe
    print(f"tmi compare: baseline {cmp['baseline']} ({cmp['baseline_path']}; "
          f"{cmp['baseline_reason']})", file=sys.stderr)
    for w in cmp["warnings"]:
        print(f"tmi compare: warning: {w}", file=sys.stderr)
    print(json.dumps(cmp, indent=2, default=str) if args.json else markdown(cmp))


# --------------------------------------------------------------------------- capture
def cmd_capture(args: argparse.Namespace) -> None:
    from .capture import capture, mb
    from .fixed_point import is_shared_spec, load_shared_spec
    from .spec import SpecError

    shared = None
    if args.spec:
        path = args.spec[1:] if args.spec.startswith("@") else args.spec
        try:
            if not is_shared_spec(json.loads(Path(path).read_text())):
                _die(f"--spec {path} is not a shared specification; a policy goes in --policy")
            shared = load_shared_spec(path)
        except (OSError, json.JSONDecodeError, SpecError) as e:
            _die(str(e))
    policy = None
    if args.policy:
        try:
            policy = _read_spec(args.policy)
        except (json.JSONDecodeError, OSError) as e:
            _die(f"bad --policy {args.policy!r}: {e}")
    try:
        manifests = capture(
            args.model,
            args.target,
            args.samples,
            args.out,
            policy_spec=policy,
            shared=shared,
            task=None if args.text_file else args.task,
            limit=args.limit,
            max_length=args.max_length,
            text_file=args.text_file,
            weight_rows=args.weight_rows,
            max_mb=args.max_mb,
            seed=args.seed,
            device=args.device,
            dtype=args.dtype,
            cell_targets=args.cell_target,
            cell_mode=args.cell_mode,
        )
    except SpecError as e:
        _die(str(e), 1)
    if args.json:
        print(json.dumps(manifests, indent=2))
        return
    for m in manifests:
        shapes = ", ".join(f"{k} {tuple(v['shape'])} {v['dtype']}" for k, v in m["arrays"].items())
        print(f"{args.out}/{m['module']}.npz  [{shapes}]")
    if manifests:
        print(
            f"wrote {len(manifests)} capture(s), {mb(manifests[0]['_written_bytes_total'])} "
            f"(estimated {mb(manifests[0]['_estimated_bytes_total'])})"
        )


# --------------------------------------------------------------------------- new-policy
MODULE_TEMPLATE = '''"""{title}: a module policy (wraps a submodule's forward)."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from {base_pkg}.metrics import RunningMean
from {base_pkg}.policy import Policy


class {cls}(Policy):
    """One-line summary shown by `tmi policies`; explain what the config means."""

    name = "{name}"

    def __init__(self, strength: float = 0.5) -> None:
        if not 0.0 <= strength <= 1.0:
            raise ValueError(f"strength must be in [0, 1], got {{strength}}")
        super().__init__(strength=strength)  # config is recorded verbatim for provenance
        self.strength = strength
        self._density = RunningMean()

    def prepare(self, module: nn.Module) -> None:
        """One-time setup at injection (static transforms go here; undo them in restore)."""

    def forward(self, module: nn.Module, x: torch.Tensor) -> torch.Tensor:
        # Dynamic behaviour: transform the input, then run the wrapped module.
        self._density.update((x != 0).float().mean().item(), weight=x.numel())
        return module(x)

    def restore(self, module: nn.Module) -> None:
        """Undo prepare(); uninject() calls this."""

    def stats(self) -> dict[str, Any]:
        return {{"strength": self.strength, "achieved_activation_density": self._density.mean,
                "calls": self._density.count}}
'''

ATTENTION_TEMPLATE = '''"""{title}: an attention policy (replaces a HF model's attention math)."""

from __future__ import annotations

from typing import Any

from torch import nn

from {base_pkg}.attention import AttentionPolicy, eager_attention
from {base_pkg}.metrics import RunningMean


class {cls}(AttentionPolicy):
    """One-line summary shown by `tmi policies`; explain what the config means.

    Must be eager-equivalent in its exact path so A/B against the eager
    baseline is fair. Shapes: q (B, H, Lq, D); k/v (B, H_kv, Lkv, D);
    attention_mask additive float (B, 1, Lq, Lkv) or None. Return the output
    as (B, Lq, H, D) — eager_attention() already transposes — and the weights.
    """

    name = "{name}"

    def __init__(self, budget: int = 128) -> None:
        if budget < 1:
            raise ValueError("budget must be positive")
        super().__init__(budget=budget)
        self.budget = budget
        self._kv_len = RunningMean()

    def attention(self, module: nn.Module, query, key, value, attention_mask, *, scaling,
                  dropout=0.0, **kwargs):
        self._kv_len.update(float(key.shape[-2]))
        # Replace this with the policy's math; keep eager_attention as the reference.
        return eager_attention(module, query, key, value, attention_mask, scaling=scaling,
                               dropout=dropout)

    def stats(self) -> dict[str, Any]:
        return {{"budget": self.budget, "calls": self._kv_len.count,
                "mean_kv_length": self._kv_len.mean}}
'''

TEST_TEMPLATE = '''"""Tests for the {name} policy."""
{loader_import}
import torch

from torch_model_injector import collect_stats, inject, uninject
from torch_model_injector.policies import get_policy{loader_name}
{loader_call}

def test_registered_and_roundtrips():
    cls = get_policy("{name}")
    inst = cls()
    assert inst.to_json()["policy"] == "{name}"
    assert cls.kind == "{kind}"


def test_behaviour():
    torch.manual_seed(0)
{behaviour}
'''

MODULE_BEHAVIOUR = """    model = torch.nn.Sequential(torch.nn.Linear(8, 4))
    ref = model(torch.ones(2, 8))
    report = inject(model, get_policy("{name}"))
    assert report.targets == ["0"]
    out = model(torch.ones(2, 8))
    assert out.shape == ref.shape
    stats = collect_stats(model)["0"]["stats"]
    assert stats["calls"] == 1  # TODO: assert the policy's effect on `out` and its stats
    uninject(model)
    assert torch.equal(model(torch.ones(2, 8)), ref)"""

ATTENTION_BEHAVIOUR = """    # TODO: assert the policy's effect and its stats on a toy model
    # (tests/test_attention.py in torch-model-injector shows how).
    assert collect_stats and inject and uninject"""


def cmd_new_policy(args: argparse.Namespace) -> None:
    import re

    name = args.name
    if not re.fullmatch(r"[a-z][a-z0-9_]*", name):
        _die("policy name must be snake_case (letters, digits, underscores)")
    cls = "".join(part.capitalize() for part in name.split("_"))
    template = ATTENTION_TEMPLATE if args.kind == "attention" else MODULE_TEMPLATE
    external = args.dir is not None
    pkg_dir = Path(args.dir) if external else Path(__file__).parent / "policies"
    base_pkg = "torch_model_injector"
    policy_path = pkg_dir / f"{name}.py"
    if policy_path.exists() and not args.force:
        _die(f"{policy_path} exists (use --force to overwrite)")
    pkg_dir.mkdir(parents=True, exist_ok=True)
    policy_path.write_text(template.format(title=cls, cls=cls, name=name, base_pkg=base_pkg))
    test_dir = (
        Path(args.test_dir)
        if args.test_dir
        else (pkg_dir.parent if external else Path(__file__).parent.parent / "tests")
    )
    test_path = test_dir / f"test_{name}.py"
    test_dir.mkdir(parents=True, exist_ok=True)
    loader = {"loader_import": "", "loader_name": "", "loader_call": ""}
    if external:
        rel = os.path.relpath(policy_path.resolve(), test_dir.resolve())
        loader = {
            "loader_import": "\nfrom pathlib import Path\n",
            "loader_name": ", load_policy_path",
            "loader_call": f'\nload_policy_path(Path(__file__).resolve().parent / "{rel}")\n',
        }
    behaviour = (ATTENTION_BEHAVIOUR if args.kind == "attention" else MODULE_BEHAVIOUR).format(
        name=name
    )
    test_path.write_text(
        TEST_TEMPLATE.format(name=name, kind=args.kind, behaviour=behaviour, **loader)
    )
    print(f"wrote {policy_path}\nwrote {test_path}")
    if external:
        print(
            f"\nUse it without installing: tmi policies --policy-path {pkg_dir}\n"
            f"  (any subcommand takes --policy-path; or export TMI_POLICY_PATH={pkg_dir})\n"
            f"Test it: python -m pytest {test_path}\n"
            "\nTo install it instead, register it from your package's pyproject.toml:\n"
            '[project.entry-points."torch_model_injector.policies"]\n'
            f'{name} = "{pkg_dir.name}.{name}:{cls}"\n'
            "then `pip install -e .` and check with `tmi policies`."
        )
    else:
        init = pkg_dir / "__init__.py"
        src = init.read_text()
        marker = "from .topk_activation import TopKActivation\n"
        if f"from .{name} import {cls}" not in src and marker in src:
            src = src.replace(marker, marker + f"from .{name} import {cls}\n")
            src = src.replace("IdentityAttention, UnitModel)",
                              f"IdentityAttention, UnitModel, {cls})")
            init.write_text(src)
            print(f"registered {cls} in {init}")
        else:
            print(f"add `{cls}` to BUILTIN_POLICIES in {init}")


# --------------------------------------------------------------------------- parser
def _plugin_modules() -> list[Any]:
    """Modules of the policy paths named on the command line (``--policy-path``, anywhere
    in it) or in ``TMI_POLICY_PATH``, loaded before the parser is built so a plugin tree
    can add subcommands (``register_cli(sub, common)``)."""
    from .policies import load_env_policy_paths, load_policy_path, loaded_modules

    argv = sys.argv[1:]
    try:
        load_env_policy_paths()
        for i, a in enumerate(argv):
            if a == "--policy-path" and i + 1 < len(argv):
                load_policy_path(argv[i + 1])
            elif a.startswith("--policy-path="):
                load_policy_path(a.split("=", 1)[1])
    except (ImportError, FileNotFoundError, ValueError):
        return []  # reported again, with its reason, when the command loads them
    return loaded_modules()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="tmi", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--policy-path",
        action="append",
        default=[],
        metavar="DIR_OR_FILE",
        help="import out-of-tree policies from a .py file or a directory before lookup "
        "(repeatable; also TMI_POLICY_PATH, os.pathsep-separated)",
    )

    s = sub.add_parser(
        "policies", parents=[common], help="list registered policies and their config fields"
    )
    s.add_argument("--json", action="store_true")
    s.add_argument("-v", "--verbose", action="store_true", help="print full docstrings")
    s.set_defaults(func=cmd_policies)

    s = sub.add_parser(
        "targets", parents=[common], help="list candidate targets of a model (no weights loaded)"
    )
    s.add_argument("model", help="HF model id or local path")
    s.add_argument("--spec", help="spec JSON or @file: show what each clause matches")
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=cmd_targets)

    s = sub.add_parser(
        "tasks", parents=[common], help="curated tasks and their regime knobs, per policy kind"
    )
    s.add_argument("--json", action="store_true")
    s.add_argument("--kind", choices=["module", "attention"], help="only tasks for this kind")
    s.set_defaults(func=cmd_tasks)

    s = sub.add_parser(
        "validate", parents=[common], help="validate a spec offline (optionally against a model)"
    )
    s.add_argument("spec", help="spec JSON or @file")
    s.add_argument("--model", help="also check what the spec matches in this model")
    s.add_argument(
        "--run",
        action="store_true",
        help="also run each attention clause on seeded synthetic operands (CPU, no model) at "
        "its config and at its dense setting, and check its traffic invariants (per-operand "
        "bytes sum to the total; the dense setting reads exactly the dense reference)",
    )
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=cmd_validate)

    s = sub.add_parser(
        "eval", parents=[common], help="evaluate a baseline and/or specs on one loaded model"
    )
    s.add_argument("-m", "--model", required=True, help="HF model id or local path")
    s.add_argument("-t", "--tasks", required=True, help="comma-separated lm-eval tasks")
    s.add_argument(
        "--spec",
        "--policy-json",
        dest="spec",
        action="append",
        help="policy spec JSON, @file or path; repeatable (one model load for all). A shared "
        "specification (spec.json: format/params/quant/arithmetic) applies its params to every "
        "policy spec and, with quant, evaluates the nn.Linear targets in fixed point",
    )
    s.add_argument(
        "--cell-target",
        action="append",
        help="glob: apply the shared spec's arithmetic cell only to these targets (repeatable; "
        "others keep exact products). Use it when a cell is slow",
    )
    s.add_argument(
        "--cell-mode",
        choices=["auto", "table", "gather", "direct", "correction", "bitslice"],
        default="auto",
        help="cell evaluation: table (tabulate all operand pairs once, ≤ 8-bit operands; "
        "exact matmul plus one int8 matmul per activation value with a non-zero error row), "
        "gather (the same table read once per multiply-accumulate; slow reference), direct "
        "(call the cell on operand blocks), correction / bitslice (from the cell's gate "
        "netlist, --cell-netlist: exact product plus a proved correction table, or the "
        "netlist 32 products per word), auto (table when possible, else with a netlist "
        "correction when proved, else bitslice; without one direct)",
    )
    s.add_argument(
        "--cell-netlist",
        metavar="MANIFEST",
        help="the cell's netlist manifest (<cell>.emu.json, written and checked by "
        "asp replay emu or tmi emu check): enables --cell-mode correction/bitslice; refused "
        "unless its equivalence check against the RTL and the twin passed",
    )
    s.add_argument(
        "--cell-emu",
        choices=["auto", "cuda", "torch"],
        default="auto",
        help="netlist modes: the generated CUDA kernel (system nvcc) or the pure-torch "
        "fallback (auto: CUDA when a GPU and nvcc are present)",
    )
    s.add_argument(
        "--check-rows",
        type=int,
        default=2,
        help="fixed point: input vectors per call recomputed with the NumPy cell twin (or "
        "exact int64 products) and required to equal the fast path (default 2; 0 disables)",
    )
    s.add_argument(
        "--stream-stats",
        action="store_true",
        help="fixed point: record per-target operand histograms, value ranges, accumulator "
        "magnitudes and selection counts into <label>.stream.json beside each result",
    )
    s.add_argument("--columns", help="stat columns for the comparison (comma list, or 'all')")
    s.add_argument("--label", action="append", help="label per --spec, same order")
    s.add_argument(
        "--reference-spec",
        default=None,
        metavar="SPEC_JSON",
        help="the study's reference shared spec (exact cell): only a run with no or an "
        "identity policy, exact products and this spec's quantization is recorded with "
        "record.role 'baseline' (default: any quantization with exact products)",
    )
    s.add_argument(
        "--baseline",
        action="store_true",
        help="also run the no-policy baseline (implied when no --spec is given)",
    )
    s.add_argument("--limit", type=float, default=None, help="per-task example limit")
    s.add_argument("--device", default="cuda:0")
    s.add_argument("--dtype", default="bfloat16")
    s.add_argument(
        "--softmax-dtype",
        choices=["float32", "float64", "model"],
        default="float32",
        help="precision of the log-likelihood (log_softmax and per-window sums); 'model' is "
        "lm-eval's default (the model dtype: bf16 sums put perplexities on a coarse grid), "
        "only for reproducing older documents",
    )
    s.add_argument("--batch-size", default="auto")
    s.add_argument("--max-length", type=int, default=None, help="context cap (tokens)")
    s.add_argument("--metadata", default=None, help="task metadata JSON (e.g. RULER lengths)")
    s.add_argument(
        "--include-path",
        action="append",
        metavar="DIR",
        help="a directory of out-of-tree lm-eval task YAML files, searched beside lm-eval's "
        "own (repeatable; recorded in _run_meta.include_path)",
    )
    s.add_argument(
        "--chat-template",
        action="store_true",
        help="prompt through the model's chat template (lm-eval apply_chat_template; the "
        "protocol of instruction-tuned models, e.g. LongBench's). Off by default: lm-eval's "
        "plain prompt. Recorded in _run_meta.chat_template and as ':chat' in the record "
        "workload",
    )
    s.add_argument(
        "--log-samples",
        action="store_true",
        help="write every example's output and scores beside each result document as "
        "<stem>.samples.jsonl (long document fields such as the context are left out)",
    )
    s.add_argument("-o", "--output", default=None, help="result JSON path (single run)")
    s.add_argument("--output-dir", default=None, help="write <label>.json per run here")
    s.add_argument(
        "--dry-run",
        action="store_true",
        help="validate specs and tasks, print the plan, load nothing",
    )
    s.add_argument("--json", action="store_true", help="print the comparison as JSON")
    s.set_defaults(func=cmd_eval)

    s = sub.add_parser(
        "sweep",
        parents=[common],
        help="run a directory of specs over N lanes (one model load each), resumable",
        description="Run every SPECS_DIR/<name>.json as `tmi eval --spec @<file> --label "
        "<name>` into OUT/<name>.json, dealt round-robin to --lanes processes (one model load "
        "per lane). Specs whose document is complete are skipped (rerun the same command to "
        "resume). One line per finished spec; a lane that dies is named with its spec and "
        "log (OUT/logs/lane<i>.log) and the sweep exits 1. Example: tmi sweep specs/ --out "
        "runs/ --lanes 3 --baseline -- -m meta-llama/Llama-3.2-3B -t wikitext --limit 8 "
        "--max-length 2048",
    )
    s.add_argument("specs_dir", help="directory of policy spec files (*.json)")
    s.add_argument("--out", required=True, help="output directory (<name>.json per spec)")
    s.add_argument("--lanes", type=int, default=1, help="parallel tmi eval processes")
    s.add_argument("--baseline", action="store_true",
                   help="lane 0 also runs the no-policy baseline (OUT/baseline.json)")
    s.add_argument("--dry-run", action="store_true", help="print the lanes, run nothing")
    s.add_argument("--json", action="store_true", help="print the sweep report as JSON")
    s.add_argument("eval_args", nargs="*",
                   help="after --: the tmi eval arguments every lane gets (-m, -t, --limit, "
                   "--max-length, a shared --spec, ...)")
    s.set_defaults(func=cmd_sweep)

    s = sub.add_parser(
        "compare", parents=[common], help="compare result documents against a baseline"
    )
    s.add_argument("docs", nargs="+", help="result JSON files")
    s.add_argument("--baseline", help="path or label of the baseline document; default: the "
                   "document labelled 'baseline', else the only one run without a policy, "
                   "else the first given (the choice is printed on stderr)")
    s.add_argument(
        "--columns",
        help="stat columns (summary keys, with or without the mean_ prefix; comma list), or "
        "'all'; default: each policy's headline stats, else every non-config stat",
    )
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=cmd_compare)

    s = sub.add_parser(
        "capture", parents=[common], help="record real tensors of target modules (bridge capture)"
    )
    s.add_argument("-m", "--model", required=True, help="HF model id or local path")
    s.add_argument(
        "--target", action="append", required=True, help="glob over nn.Linear names; repeatable"
    )
    s.add_argument("--samples", type=int, required=True, help="input vectors (tokens) to keep")
    s.add_argument("-o", "--out", required=True, help="directory for <module>.npz/.capture.json")
    s.add_argument("--spec", help="shared specification (spec.json): params and quantization")
    s.add_argument("--policy", help="policy spec JSON, @file or path, active during the capture")
    s.add_argument("-t", "--task", default="wikitext", help="lm-eval task supplying the text")
    s.add_argument("--limit", type=int, default=8, help="documents from the task")
    s.add_argument("--max-length", type=int, default=2048, help="tokens per document")
    s.add_argument("--text-file", help="plain text instead of a task (blank-line separated)")
    s.add_argument("--weight-rows", type=int, help="keep only the first N weight/output rows")
    s.add_argument("--max-mb", type=float, default=256.0, help="refuse captures larger than this")
    s.add_argument("--seed", type=int, default=0, help="sampling seed")
    s.add_argument("--device", default="cuda:0")
    s.add_argument("--dtype", default="bfloat16")
    s.add_argument("--cell-target", action="append", help="as for eval")
    s.add_argument("--cell-mode", choices=["auto", "table", "gather", "direct"], default="auto")
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=cmd_capture)

    s = sub.add_parser(
        "new-policy", parents=[common], help="scaffold a policy file, test stub and registry entry"
    )
    s.add_argument("name", help="snake_case registry name")
    s.add_argument("--kind", choices=["module", "attention"], default="module")
    s.add_argument("--dir", help="write into this package dir instead of the built-in registry")
    s.add_argument("--test-dir", help="where to write the test stub")
    s.add_argument("--force", action="store_true")
    s.set_defaults(func=cmd_new_policy)

    for module in _plugin_modules():  # a policy path's own subcommands
        reg = getattr(module, "register_cli", None)
        if callable(reg):
            reg(sub, common)

    from .emu_cli import register as register_emu

    register_emu(sub, common)
    from .approx_check import register as register_approx

    register_approx(sub, common)
    return p


def main(argv: list[str] | None = None) -> None:
    from .policies import load_env_policy_paths, load_policy_path

    args = build_parser().parse_args(argv)
    try:
        load_env_policy_paths()
        for path in args.policy_path:
            load_policy_path(path)
    except (ImportError, FileNotFoundError, ValueError) as e:
        _die(f"--policy-path: {e}")
    args.func(args)


if __name__ == "__main__":
    main()
