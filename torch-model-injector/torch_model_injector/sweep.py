"""``tmi sweep``: a directory of specs over N lanes, one model load per lane, resumable.

Each spec file ``SPECS_DIR/<name>.json`` is one run labelled ``<name>``; its document is
``OUT/<name>.json``. A spec whose document exists and is complete (it parses and has
``results`` and ``record``) is skipped, so a sweep is resumed by running the same command
again. The remaining specs are dealt round-robin (sorted by name) to ``--lanes`` lanes;
each lane is one ``tmi eval`` process over its specs, so it loads the model once. Every
line a lane prints goes to ``OUT/logs/lane<i>.log``; each finished spec prints one
summary line. A lane that exits non-zero is reported with the spec it was running and
its log, the other lanes run to their end, and the sweep exits 1.

This replaces nothing: a study's own ``run.sh`` keeps working.
"""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

BASELINE = "baseline"


def complete(path: Path) -> bool:
    """A finished result document: it parses, is not a dry run, and has results and its
    evidence record (``write_document`` writes the whole document at once)."""
    try:
        doc = json.loads(path.read_text())
    except (OSError, ValueError):
        return False
    return (isinstance(doc, dict) and not doc.get("dry_run")
            and isinstance(doc.get("results"), dict) and isinstance(doc.get("record"), dict))


def spec_files(specs_dir: Path) -> list[Path]:
    """The spec files of a sweep directory, sorted by name (``*.json``, not hidden)."""
    if not specs_dir.is_dir():
        raise FileNotFoundError(f"{specs_dir} is not a directory of spec files")
    files = sorted(p for p in specs_dir.glob("*.json") if not p.name.startswith("."))
    if not files:
        raise FileNotFoundError(f"{specs_dir} holds no *.json spec files")
    return files


@dataclass
class Lane:
    index: int
    names: list[str]  # labels in run order (``baseline`` first when the lane runs it)
    specs: list[Path]
    baseline: bool = False
    finished: list[str] = field(default_factory=list)
    returncode: int | None = None
    log: Path | None = None

    @property
    def running(self) -> str | None:
        """The label the lane was on: the first of its labels without a result line."""
        left = [n for n in self.names if n not in self.finished]
        return left[0] if left else None


def plan(specs_dir: Path, out: Path, lanes: int, baseline: bool) -> tuple[list[Lane], list[str]]:
    """Lanes (only those with work) and the labels skipped as complete."""
    if lanes < 1:
        raise ValueError("--lanes must be at least 1")
    files = spec_files(specs_dir)
    names = [p.stem for p in files]
    if BASELINE in names and baseline:
        raise ValueError(f"{specs_dir}/{BASELINE}.json would collide with the --baseline run")
    skipped = [n for n in names if complete(out / f"{n}.json")]
    todo = [p for p in files if p.stem not in skipped]
    need_base = baseline and not complete(out / f"{BASELINE}.json")
    if baseline and not need_base:
        skipped.insert(0, BASELINE)
    out_lanes = []
    for i in range(lanes):
        mine = todo[i::lanes]
        base = need_base and i == 0
        if mine or base:
            out_lanes.append(Lane(i, ([BASELINE] if base else []) + [p.stem for p in mine],
                                  mine, base))
    return out_lanes, skipped


def lane_command(lane: Lane, out: Path, eval_args: list[str],
                 policy_paths: list[str]) -> list[str]:
    """The ``tmi eval`` process of one lane (same interpreter, same working directory)."""
    cmd = [sys.executable, "-m", "torch_model_injector.cli", "eval", *eval_args,
           "--output-dir", str(out)]
    for p in policy_paths:
        cmd += ["--policy-path", p]
    if lane.baseline:
        cmd.append("--baseline")
    for p in lane.specs:
        cmd += ["--spec", f"@{p}", "--label", p.stem]
    return cmd


def _pump(proc: subprocess.Popen, lane: Lane, total: int, done: list[int],
          lock: threading.Lock, echo) -> None:
    assert proc.stdout is not None and lane.log is not None
    with lane.log.open("a") as log:
        for line in proc.stdout:
            log.write(line)
            log.flush()
            if line.startswith("result "):
                label = line[len("result "):].split(":", 1)[0]
                with lock:
                    lane.finished.append(label)
                    done[0] += 1
                    echo(f"sweep: lane {lane.index} finished {label} ({done[0]}/{total}):"
                         f"{line.split(':', 1)[1].rstrip()}")


def run(specs_dir: str | Path, out: str | Path, *, lanes: int, eval_args: list[str],
        baseline: bool = False, policy_paths: list[str] | None = None, dry_run: bool = False,
        echo=print) -> dict[str, Any]:
    """Run the sweep; returns ``{"lanes", "skipped", "finished", "failed"}`` (``failed``:
    one entry per lane that exited non-zero, with the spec it was running and its log)."""
    specs_dir, out = Path(specs_dir), Path(out)
    lanes_, skipped = plan(specs_dir, out, lanes, baseline)
    total = sum(len(lane.names) for lane in lanes_)
    report: dict[str, Any] = {"lanes": [{"lane": lane.index, "runs": lane.names}
                                        for lane in lanes_],
                              "skipped": skipped, "finished": [], "failed": []}
    if skipped:
        echo(f"sweep: {len(skipped)} complete document(s) in {out} skipped")
    if dry_run or not lanes_:
        if not lanes_:
            echo("sweep: nothing to run")
        for lane in lanes_:
            echo(f"sweep: lane {lane.index}: {' '.join(lane.names)}")
        return report
    logs = out / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    done = [0]
    procs = []
    for lane in lanes_:
        lane.log = logs / f"lane{lane.index}.log"
        cmd = lane_command(lane, out, eval_args, policy_paths or [])
        with lane.log.open("a") as log:
            log.write(f"# {time.strftime('%Y-%m-%dT%H:%M:%S%z')} {' '.join(cmd)}\n")
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, bufsize=1)
        t = threading.Thread(target=_pump, args=(proc, lane, total, done, lock, echo),
                             daemon=True)
        t.start()
        procs.append((lane, proc, t))
        echo(f"sweep: lane {lane.index} started ({len(lane.names)} run(s), pid {proc.pid}, "
             f"log {lane.log})")
    for lane, proc, t in procs:
        lane.returncode = proc.wait()
        t.join()
        report["finished"] += lane.finished
        if lane.returncode != 0:
            name = lane.running
            report["failed"].append({"lane": lane.index, "returncode": lane.returncode,
                                     "spec": name, "log": str(lane.log)})
            echo(f"error: sweep lane {lane.index} exited with code {lane.returncode} while "
                 f"running {name or '(after its last result)'}; log {lane.log}")
    echo(f"sweep: {len(report['finished'])} finished, {len(skipped)} skipped, "
         f"{len(report['failed'])} lane(s) failed")
    return report


__all__ = ["complete", "lane_command", "plan", "run", "spec_files"]
