"""Declared negative controls: variants that must fail (2026-11-27).

A study plants a fault on purpose (a narrowed accumulator, a swapped lane) to show its
checks catch it, and runs the harness on it under a variant (``asp harness sim --variant
mutant-acc42 --set ACC_W=42``). Those runs fail by design. Without a declaration a reader of
the records sees failing candidates, ``asp next`` counts them as failed runs and asks for
baselines beside them. Declared in ``study.toml``::

    [[negative_control]]
    variant = "mutant-acc42"
    why     = "a 42-bit accumulator: the rows at the accumulator bound must not be bit-exact"
    params  = { ACC_W = 42 }      # optional: the planted change, as the records carry it

``why`` is required: a control names what it plants. With ``params``, only records of the
variant that carry those values are the control's; a record of the variant at other values
stays an ordinary record, in every count and table (a variant name alone could hide a design
variant a study really evaluates). A control's records are evidence about the checks, not
about the design (as an ``asp mutate`` record is): they are in no failed-run count, no
baseline pairing and no table or answer. The control is judged on the latest record of each
of its points (``results.query.point_key``):

- **caught at k of N point(s)**: k of them are a *check's* failure (:func:`check_failure`)
  and fresh (not stale): a ``function`` or ``behaviour`` record with ``bit_exact`` false or
  tests that failed, in a run that compared something; a formal counterexample; a failed
  stall check (a deadlock, a timeout or a stream that did not match);
- **NOT CAUGHT**: records exist and none fresh is a check's failure: a **problem** (the checks
  did not see the fault, or it was not planted). A failure of another kind (a synthesis that
  missed timing, a run that broke and recorded no verdict, a bench that compared nothing)
  never catches it: it is named on
  the control's line ("other failures"), so it is not hidden either;
- **stale**: a check caught it, but only on records that may no longer describe the design
  (a re-run says whether the checks still catch it);
- ``not run``: no record of the variant yet.

A control may pass at points its fault does not reach (a narrowed accumulator is exact below
its bound); what must hold is that some point catches it. Contract ``study.md``,
``[[negative_control]]``, and ``results.md``, "Declared negative controls" (adopted
2026-11-27).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

Row = dict[str, Any]
KEY = "negative_control"  # the study.toml array of tables
CHECK_LINKS = ("function", "behaviour")  # the links a check's verdict is recorded on


class ControlError(ValueError):
    """A ``[[negative_control]]`` entry that cannot be read."""


@dataclass(frozen=True)
class Control:
    variant: str
    why: str
    params: tuple[tuple[str, Any], ...] = ()  # the planted change, as records carry it


def declared(raw: Mapping[str, Any] | None) -> dict[str, Control]:
    """The study's negative controls, variant -> :class:`Control`, from its parsed
    ``study.toml``."""
    out: dict[str, Control] = {}
    entries = (raw or {}).get(KEY) or []
    if isinstance(entries, Mapping):
        entries = [entries]
    if not isinstance(entries, list):
        raise ControlError(f"study.toml [[{KEY}]]: an array of tables, each with variant")
    for i, e in enumerate(entries, 1):
        variant = e.get("variant") if isinstance(e, Mapping) else None
        if not isinstance(variant, str) or not variant.strip():
            raise ControlError(f"study.toml [[{KEY}]] entry {i}: needs variant = \"<name>\"")
        why = str(e.get("why", "")).strip()
        if not why:
            raise ControlError(f"study.toml [[{KEY}]] entry {i} ({variant}): needs why = "
                               "\"<the fault it plants and what must catch it>\"")
        params = e.get("params") or {}
        if not isinstance(params, Mapping):
            raise ControlError(f"study.toml [[{KEY}]] entry {i} ({variant}): params is a "
                               "table of the planted values, e.g. { ACC_W = 42 }")
        out[variant.strip()] = Control(variant.strip(), why, tuple(sorted(params.items())))
    return out


def declared_quiet(raw: Mapping[str, Any] | None) -> dict[str, Control]:
    """:func:`declared`, or nothing for an unreadable declaration (``asp next`` and the
    dossier still read the study; ``asp next`` names the fault)."""
    try:
        return declared(raw)
    except ControlError:
        return {}


def is_control(rec: Row, controls: Mapping[str, Control]) -> bool:
    """A record of a declared negative control: its variant, and the planted values when
    the declaration names them."""
    c = controls.get(rec.get("variant") or "")
    if c is None:
        return False
    params = rec.get("params") or {}
    return all(params.get(k) == v for k, v in c.params)


def _value(m: Any) -> Any:
    return m.get("value") if isinstance(m, Mapping) else m


# The counts by which a check record says how much it compared (results.md, "Declared
# negative controls"): ``tests`` (the tests that ran) decides when present; otherwise any of
# these above 0 says something was compared, and all of them at 0 that nothing was
COMPARED = ("vectors", "judgments", "outputs_checked", "blocks_checked", "probes_compared",
            "cycles_replayed")
STALL = "stall"  # the stall step's records' harness (harness.stall.step.HARNESS)


def _count(m: Any) -> float | None:
    v = _value(m)
    return v if isinstance(v, int | float) and not isinstance(v, bool) else None


def compared(rec: Row) -> bool | None:
    """Whether the run behind a check record compared anything: ``False`` when its counts
    say none (no test ran; a bench that did not build or could not open its vectors, a log
    with no checked output, a pair with no probe in common, all of which recorded
    ``bit_exact`` false), ``True`` when one says some, ``None`` when it carries no count."""
    m = rec.get("metrics") or {}
    tests = _count(m.get("tests"))
    if tests is not None:
        return tests > 0
    counts = [c for c in (_count(m.get(k)) for k in COMPARED) if c is not None]
    return any(c > 0 for c in counts) if counts else None


def check_failure(rec: Row) -> bool:
    """A check saw something wrong: a failed ``function`` or ``behaviour`` record whose
    verdict is a check's. That is ``bit_exact`` false or fewer tests passed than ran, in a
    run that compared something (:func:`compared`); a formal counterexample (``asp prove``,
    ``asp equiv``); or a failed stall check (harness ``stall``: a deadlock, a timeout or an
    output stream that did not match; ``deadlock_free`` false). A cost record that missed
    timing, a proof without a verdict, or a run that broke before any comparison (``tests``
    0, ``vectors`` 0) is not one: a run in which nothing was compared never catches."""
    from agentsparse.results.query import formal_verdict, passed

    if rec.get("link") not in CHECK_LINKS or passed(rec):
        return False
    if formal_verdict(rec) == "counterexample":
        return True
    m = rec.get("metrics") or {}
    if rec.get("harness") == STALL or _value(m.get("deadlock_free")) is False:
        # every stall record is the bench's verdict on each run (a run with no verdict
        # writes no record); bit_exact stays the testbenches' (results.md, "Stall checks")
        return True
    if compared(rec) is False:
        # nothing compared: a build error, vectors that could not be read, a missing results
        # file, a timeout: no check saw anything, whatever bit_exact says
        return False
    tests, ok_n, failed = (_value(m.get(k)) for k in ("tests", "passed", "failed"))
    if _count(m.get("tests_errored")):
        # some tests broke on a bench error (an exception that is no failed check): only
        # the tests that failed a check catch, whatever bit_exact says
        return isinstance(failed, int | float) and failed > 0
    if _value(m.get("bit_exact")) is False:
        return True
    if isinstance(failed, int | float) and failed > 0:
        return True
    return isinstance(tests, int | float) and isinstance(ok_n, int | float) and ok_n < tests


def failure_kind(rec: Row) -> str:
    """What a failed record that is no check's failure is: a timing or DRC miss, or a run
    with no check verdict."""
    from agentsparse.results.query import failure

    why = failure(rec)
    if why:
        return f"{rec.get('link')} at {rec.get('tier')}: {why}"
    if rec.get("link") in CHECK_LINKS:
        return f"{rec.get('tier')} run with no check verdict (it broke before one)"
    return f"{rec.get('link')} at {rec.get('tier')}"


@dataclass
class Verdict:
    variant: str
    why: str = ""
    caught: list[str] = field(default_factory=list)  # fresh check failures (latest per point)
    caught_stale: list[str] = field(default_factory=list)  # check failures, stale
    passed: list[str] = field(default_factory=list)  # latest records that passed (fresh)
    passed_stale: list[str] = field(default_factory=list)  # ...that passed, stale
    other: list[tuple[str, str]] = field(default_factory=list)  # (id, kind): other failures
    other_stale: list[tuple[str, str]] = field(default_factory=list)  # ...stale
    # check failures the unmodified design shares: (control id, the design's record id)
    design_fails: list[tuple[str, str]] = field(default_factory=list)
    design_fails_stale: list[tuple[str, str]] = field(default_factory=list)
    # caught ids with no usable run of the same check on the unmodified design (same point,
    # same commit), or one that failed otherwise
    unconfirmed: list[str] = field(default_factory=list)
    runs: int = 0  # every active record of the control
    params: tuple[tuple[str, Any], ...] = ()  # the declaration's planted values

    @property
    def points(self) -> int:
        """The points of the design as it is now: latest records that are not stale (a
        point of an earlier parameterisation, whose records are stale, is counted apart:
        :attr:`stale_points`; before 2026-11-27 it counted in N with no mark)."""
        return len(self.caught) + len(self.passed) + len(self.other) + len(self.design_fails)

    @property
    def stale_points(self) -> int:
        return (len(self.caught_stale) + len(self.passed_stale) + len(self.other_stale)
                + len(self.design_fails_stale))

    @property
    def state(self) -> str:
        if self.caught:
            return "caught"
        if self.design_fails:  # a check failed, but on the unmodified design too
            return "design fails"
        if self.points:  # run on the design as it is, and no check failed there: not
            # caught now, whatever older records caught (2026-11-27)
            return "NOT CAUGHT"
        return "stale" if self.stale_points else "not run"

    @property
    def problem(self) -> bool:
        return self.state in ("NOT CAUGHT", "design fails")

    def _others(self) -> str:
        if not self.other:
            return ""
        kinds = sorted({k for _, k in self.other})
        return (f"; {len(self.other)} other failure(s), which catch nothing: "
                + ", ".join(kinds))

    def _stale(self) -> str:
        if not self.stale_points:
            return ""
        return (f"; {self.stale_points} older point(s) stale"
                + (f" ({len(self.caught_stale)} caught there)" if self.caught_stale else "")
                + " (records that may no longer describe the design; not counted)")

    def _unconfirmed(self) -> str:
        if not self.unconfirmed:
            return ""
        return (f"; {len(self.unconfirmed)} of the catches unconfirmed (no clean run of the "
                "same check on the unmodified design at the same point and commit shows it "
                "passes there)")

    def _design_fails(self) -> str:
        if not self.design_fails:
            return ""
        return (f"; at {len(self.design_fails)} point(s) the unmodified design fails the "
                "same check too (" + ", ".join(f"{c} beside {d}" for c, d in
                                               self.design_fails[:4]) + ")")

    def line(self) -> str:
        head = f"negative control {self.variant}: "
        if self.caught:
            return (head + f"caught at {len(self.caught)} of {self.points} point(s) (a check "
                    "failed there, as declared)" + self._unconfirmed() + self._design_fails()
                    + self._others() + self._stale())
        if self.design_fails:
            c, d = self.design_fails[0]
            return (head + "the unmodified design fails this check too at the same point "
                    f"({c} beside the design's {d}): the control shows nothing. Fix or "
                    "explain the design's failing check, then re-run the control"
                    + self._others() + self._stale())
        if self.points:
            return (head + f"NOT CAUGHT (no check failed at any of its {self.points} latest "
                    "point(s): the checks did not see the planted fault)" + self._others()
                    + self._stale())
        if self.stale_points:
            return (head + (f"stale: caught at {len(self.caught_stale)} point(s) only on "
                            "records that may no longer describe the design; re-run it"
                            if self.caught_stale else
                            f"stale: its {self.stale_points} point(s) are all on records "
                            "that may no longer describe the design; re-run it"))
        return head + "not run (no record of the variant)"

    def to_dict(self) -> dict[str, Any]:
        """What ``asp next --json`` lists: every count the line is made of."""
        return {"variant": self.variant, "state": self.state, "points": self.points,
                "stale_points": self.stale_points, "caught": self.caught,
                "caught_stale": self.caught_stale, "passed": self.passed,
                "passed_stale": self.passed_stale, "unconfirmed": self.unconfirmed,
                "design_fails": [c for c, _ in self.design_fails],
                "other": [i for i, _ in self.other],
                "other_stale": [i for i, _ in self.other_stale]}


def _reference_key(r: Row, drop: tuple[str, ...]) -> tuple:
    """The point of the same check on the unmodified design: the record's link and tier and
    its ``point_key`` (unit, harness, workload, parameters, projection, clock, profile,
    kind) without its variant and role and without the control's planted parameters
    ``drop``, at the same study commit."""
    from agentsparse.results.query import _params_key, clock_of, kind_of, profile_of, projection_key

    return (r.get("link"), r.get("tier"), r.get("unit"), r.get("harness"),
            r.get("workload", ""), _params_key(r, drop), projection_key(r), clock_of(r),
            kind_of(r), profile_of(r), (r.get("source") or {}).get("commit"))


def _usable_reference(r: Row) -> bool:
    """A record that can stand for the unmodified design: a candidate with no variant, a
    measurement (not an ``asp mutate`` or other kind), from a clean tree, that compared
    something (retracted records are gone already: callers pass active records)."""
    from agentsparse.results.query import kind_of

    return (not r.get("variant") and r.get("role", "candidate") == "candidate"
            and kind_of(r) == "measurement" and not (r.get("source") or {}).get("dirty")
            and compared(r) is not False)


def verdicts(rows: Iterable[Row], controls: Mapping[str, Control],
             stale: Iterable[str] = ()) -> list[Verdict]:
    """One :class:`Verdict` per declared control, judged on the latest record of each point
    of its records (:func:`is_control`) among ``rows`` (active records, the design's too);
    ``stale``: ids of records that may no longer describe the design
    (``dossier.staleness``). A control's check failure is compared with the same check on
    the unmodified design (:func:`_reference_key`, :func:`_usable_reference`; the latest
    such record): when that record is itself a check's failure, the control shows nothing
    (``design_fails``); when it passed, the catch is confirmed; when there is none, or it
    failed otherwise, the catch counts, marked ``unconfirmed``."""
    from agentsparse.results.query import passed, point_key

    stale = set(stale)
    rows = sorted(rows, key=lambda r: str(r.get("ts", "")))
    out = {v: Verdict(v, c.why, params=c.params) for v, c in controls.items()}
    latest: dict[tuple, Row] = {}
    design = [r for r in rows if not is_control(r, controls) and _usable_reference(r)]
    for r in rows:
        if not is_control(r, controls):
            continue
        out[r["variant"]].runs += 1
        latest[(r["variant"], r.get("link"), r.get("tier"), *point_key(r))] = r
    for r in latest.values():
        v = out[r["variant"]]
        old = r["id"] in stale
        if passed(r):
            (v.passed_stale if old else v.passed).append(r["id"])
        elif check_failure(r):
            drop = tuple(k for k, _ in controls[r["variant"]].params)
            key = _reference_key(r, drop)
            ref = None
            if key[-1]:  # an unknown commit matches none
                ref = next((d for d in reversed(design) if _reference_key(d, drop) == key),
                           None)
            if ref is not None and check_failure(ref):
                (v.design_fails_stale if old else v.design_fails).append((r["id"], ref["id"]))
                continue
            (v.caught_stale if old else v.caught).append(r["id"])
            if (ref is None or not passed(ref)) and not old:
                v.unconfirmed.append(r["id"])
        else:
            (v.other_stale if old else v.other).append((r["id"], failure_kind(r)))
    return list(out.values())


def latest_rows(rows: Iterable[Row], controls: Mapping[str, Control]) -> list[Row]:
    """The latest record of each point of each control (what :func:`verdicts` judges): the
    ones a staleness check is asked about."""
    from agentsparse.results.query import point_key

    latest: dict[tuple, Row] = {}
    for r in sorted((r for r in rows if is_control(r, controls)),
                    key=lambda r: str(r.get("ts", ""))):
        latest[(r["variant"], r.get("link"), r.get("tier"), *point_key(r))] = r
    return list(latest.values())
