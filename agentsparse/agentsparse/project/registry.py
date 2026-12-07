"""The projection-model registry: what a landing-spot model takes, assumes and returns.

A projection model is a small documented function that turns measured coefficients (port
efficiency, bytes moved, area, a unit speedup) into what they imply at a landing spot the
group cannot build. Each model declares

- its **inputs**: for each one, the record metric that supplies it (and from which side of
  a candidate/baseline pair), or that it must be stated with ``--set``, with a unit;
- its **assumptions**, as plain sentences the dossier prints beside the result;
- its **outputs**, with units.

The model function itself is pure: ``fn(values) -> {"candidate": {...}, "baseline": {...}}``
where ``values`` maps every input name to a number (or text, for text inputs) and the
returned dicts map output names to numbers. Binding inputs to records, and writing the
results as ``link: projection`` records, is :mod:`agentsparse.project.runner`'s job.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

Values = dict[str, Any]
Result = dict[str, dict[str, float] | None]


@dataclass(frozen=True)
class Input:
    """One input of a model.

    ``metric`` names the record metric that supplies the value; ``"$name"`` means "the
    metric named by the text input ``name``" (``area_overhead --set metric=lut``). ``side``
    is the side of the candidate/baseline pair it is read from. An input without
    ``metric`` must be stated (``--set name=value``) unless it has a ``default``. A stated
    value always wins over a record, and is then recorded as an assumption.
    """

    name: str
    unit: str
    doc: str
    metric: str | None = None
    side: str = "candidate"  # "candidate" or "baseline"
    default: Any = None
    required: bool = True
    text: bool = False

    @property
    def stated_only(self) -> bool:
        return self.metric is None


@dataclass(frozen=True)
class Output:
    name: str
    unit: str
    doc: str
    baseline: bool = False  # also produced for the baseline side


@dataclass(frozen=True)
class Model:
    name: str
    summary: str
    inputs: tuple[Input, ...]
    outputs: tuple[Output, ...]
    assumptions: tuple[str, ...]
    fn: Callable[[Values], Result] = field(repr=False)
    links: tuple[str, ...] = ("behaviour",)  # links of the records it consumes
    # Outputs that predict a quantity the harness itself measures at the same design point,
    # so they can be checked against measurement (compare_tiers). A model that projects to
    # a different place (another bandwidth, a reference block) checks nothing.
    checks: tuple[str, ...] = ()

    def input(self, name: str) -> Input:
        for inp in self.inputs:
            if inp.name == name:
                return inp
        raise KeyError(f"{self.name} has no input {name!r}")

    def metric_of(self, inp: Input, settings: Values) -> str | None:
        """The record metric ``inp`` is read from, given the stated text settings."""
        if inp.metric and inp.metric.startswith("$"):
            ref = inp.metric[1:]
            return str(settings.get(ref, self.input(ref).default))
        return inp.metric

    def key_metric(self, settings: Values) -> str | None:
        """The candidate-side metric that defines a design point for this model (the first
        record-bound candidate input), or ``None`` for a model with only stated inputs."""
        for inp in self.inputs:
            if inp.metric and inp.side == "candidate":
                return self.metric_of(inp, settings)
        return None

    def describe(self) -> str:
        lines = [f"{self.name}: {self.summary}", "", "Inputs:"]
        for inp in self.inputs:
            if inp.metric:
                src = f"record metric `{inp.metric}` ({inp.side})"
            else:
                src = "stated with --set"
            extra = "" if inp.default is None else f", default {inp.default}"
            opt = "" if inp.required else ", optional"
            lines.append(f"  {inp.name} [{inp.unit}]: {inp.doc} <- {src}{extra}{opt}")
        lines += ["", "Assumptions:"] + [f"  - {a}" for a in self.assumptions]
        lines += ["", "Outputs:"]
        for out in self.outputs:
            side = " (candidate and baseline)" if out.baseline else ""
            lines.append(f"  {out.name} [{out.unit}]: {out.doc}{side}")
        return "\n".join(lines)


_MODELS: dict[str, Model] = {}


def register(model: Model) -> Model:
    """Add ``model`` to the registry (re-registering a name replaces it)."""
    _MODELS[model.name] = model
    return model


def get(name: str) -> Model:
    if name not in _MODELS:
        raise KeyError(f"unknown projection model {name!r}; registered: {available()}")
    return _MODELS[name]


def available() -> list[str]:
    return sorted(_MODELS)
