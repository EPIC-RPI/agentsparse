"""Subcommands of the SparQ study (``sparq``, ``hwcost``, ``calibrate``), added to ``tmi``
when this plugin tree is loaded: ``tmi calibrate --policy-path <checkout>/studies/tmi_studies
...`` (also ``TMI_POLICY_PATH``)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from torch_model_injector.cli import _die


# --------------------------------------------------------------------------- calibrate
def cmd_calibrate(args: argparse.Namespace) -> None:
    from .calibrate import (
        calibrate,
        dynamic_report,
        static_pair_doc,
        wikitext_train_docs,
        write_calibration,
    )

    if args.static_pairs:
        doc = static_pair_doc(args.model, args.static_pairs)
        write_calibration(doc, args.output)
        print(
            f"wrote {args.output}  (static {args.static_pairs} RoPE-pair order, "
            f"{len(doc['per_target'])} targets, no calibration)"
        )
        return
    if args.text_file:
        texts = [t for t in Path(args.text_file).read_text().split("\n\n") if t.strip()]
        texts = texts[: args.docs]
    else:
        texts = wikitext_train_docs(args.docs)
    if not texts:
        _die("no calibration texts")
    grid = None
    if args.grid:
        grid = [tuple(int(x) for x in item.split("x")) for item in args.grid.split(",")]
    doc, model, tokenizer = calibrate(
        args.model,
        texts=texts,
        r=args.r,
        k=args.k,
        max_length=args.max_length,
        pairs=args.pairs,
        grid=grid,
        device=args.device,
        dtype=args.dtype,
    )
    doc["source"] = args.text_file or "wikitext-2-raw-v1 train (EleutherAI document level)"
    write_calibration(doc, args.output)
    if args.report:
        configs = [json.loads(c) for c in args.report]
        doc["dynamic"] = dynamic_report(
            model, tokenizer, texts, args.output, configs, max_length=args.max_length
        )
        write_calibration(doc, args.output)
    if args.json:
        print(json.dumps({"summary": doc["summary"], "dynamic": doc["dynamic"]}, indent=2))
        return
    print(f"wrote {args.output}  ({len(doc['per_target'])} targets, {len(texts)} texts)")
    print(
        "\nstatic concentration (mean over layers × KV heads; share of top-r selection "
        "frequency / |q| mass in the best `groups` aligned groups of g):"
    )
    print("| g×groups | freq identity | freq permuted | mass identity | mass permuted |")
    print("|---|---|---|---|---|")
    for key, m in doc["summary"].items():
        print(
            f"| {key} | {m['freq_identity']:.3f} | {m['freq_permuted']:.3f} | "
            f"{m['mass_identity']:.3f} | {m['mass_permuted']:.3f} |"
        )
    if doc["dynamic"]:
        print("\nper-query (dynamic) concentration on the calibration texts:")
        print("| config | channel mass | top-r hit | channel overlap | position overlap |")
        print("|---|---|---|---|---|")
        for label, m in doc["dynamic"].items():
            print(
                f"| {label} | {m['mean_channel_mass']:.3f} | {m['mean_topr_hit']:.3f} | "
                f"{m['mean_channel_overlap']:.3f} | {m['mean_position_overlap']:.3f} |"
            )


# --------------------------------------------------------------------------- hwcost
def cmd_hwcost(args: argparse.Namespace) -> None:
    from .hwcost import cost_table, markdown_table, results_policies

    if args.results:
        found = results_policies(args.results)
        if "sparq" not in found:
            _die(
                "hwcost models SparQ's KV-cache reads only (supported policies: ['sparq']); "
                f"no result document in {args.results} has sparq stats"
                + (f" (found policies: {sorted(found)})" if found else " (no result documents)")
                + ". Module policies report their bytes in their own stats "
                "(e.g. topk_activation: weight_bytes_read); see `tmi compare --columns all`."
            )
    rows, notes = cost_table(
        points=args.points,
        results=args.results,
        n=args.n,
        layouts=args.layouts,
    )
    if args.json:
        print(json.dumps({"rows": rows, "notes": notes}, indent=2))
        return
    cols = [
        ("point", "point"),
        ("layout_name", "layout"),
        ("source", "beats/row source"),
        ("bytes_per_position", "B/pos"),
        ("requests", "requests"),
        ("beats_per_request", "beats/req"),
        ("k_copies", "K copies"),
        ("write_requests", "writes/token"),
        ("est_us_handoff", "est µs (handoff curve)"),
        ("est_us_fitted", "est µs (anchor-fitted curve)"),
    ]
    print(markdown_table(rows, cols))
    for n in notes:
        print(f"\n{n}")



def register_cli(sub: argparse._SubParsersAction, common: argparse.ArgumentParser) -> None:
    s = sub.add_parser(
        "calibrate", parents=[common], help="SparQ channel-selection profile → permutations (S4)"
    )
    s.add_argument("-m", "--model", required=True, help="HF model id or local path")
    s.add_argument("-o", "--output", required=True, help="calibration JSON to write")
    s.add_argument("--r", type=int, default=32, help="channels per query in the profile pass")
    s.add_argument("--k", type=int, default=256)
    s.add_argument("--docs", type=int, default=16, help="calibration documents")
    s.add_argument("--max-length", type=int, default=4096, help="tokens per document")
    s.add_argument(
        "--text-file",
        help="plain text, documents separated by blank lines "
        "(default: wikitext-2 train documents, held out from the eval's test split)",
    )
    s.add_argument(
        "--pairs",
        nargs="?",
        const="halves",
        choices=["halves", "interleave"],
        help="order RoPE channel pairs (i with i + d/2) instead of channels: 'halves' keeps "
        "the two halves aligned (RoPE-foldable), 'interleave' stores each pair adjacently so "
        "a group of g channels is g/2 complete pairs",
    )
    s.add_argument(
        "--static-pairs",
        choices=["halves", "interleave"],
        help="write a calibration-free RoPE-pair order (pair index ascending) for every "
        "(layer, KV head) and exit; loads no weights",
    )
    s.add_argument("--grid", help="static report points as gXgroups, e.g. 16x2,64x1")
    s.add_argument(
        "--report",
        action="append",
        help="SparQ config JSON to measure per-query concentration for, with and "
        "without the permutation; repeatable",
    )
    s.add_argument("--device", default="cuda:0")
    s.add_argument("--dtype", default="bfloat16")
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=cmd_calibrate)

    s = sub.add_parser(
        "hwcost",
        parents=[common],
        help="SparQ only: bytes/requests/estimated time per KV layout for hardware points",
    )
    s.add_argument("--points", help="hardware points JSON ({\"points\": [...]}); default: built-in")
    s.add_argument(
        "--results",
        help="directory of result documents whose sparq stats supply "
        "the measured row-major beats/row",
    )
    s.add_argument("--n", type=int, default=4096, help="cached positions")
    s.add_argument("--layouts", default="0,1,2,3", help="layouts to tabulate")
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=cmd_hwcost)

