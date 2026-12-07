"""Orthogonal (schematic-style) routing on top of a placement.

Graphviz places the boxes (ranks left to right, order within a rank); its splines are not
used, because ``splines=ortho`` ignores ports. Every connection is routed here with
horizontal and vertical segments only:

- it leaves its source port horizontally on the port's side and enters its target port
  horizontally from the target's side;
- vertical runs sit in the channels between columns of boxes; all connections leaving one
  source port share one vertical *trunk* in the channel beside the source (a fan-out,
  with a junction dot where a branch leaves it), and all connections arriving at one
  target port share one trunk beside the target (a fan-in);
- different trunks in one channel get distinct tracks, so parallel nets never overlap;
- a horizontal run between the two channels uses the target's row or the source's row
  when no box is in the way, else the nearest free lane between or around the boxes,
  kept apart from other nets' lanes;
- a channel too narrow for its tracks is reported, and the placement is redone wider.
"""

from __future__ import annotations

from dataclasses import dataclass, field

STUB = 14.0  # horizontal run out of / into a port before the first bend
SPACING = 7.0  # between parallel tracks and lanes
CLEAR = 6.0  # kept around a box
Point = tuple[float, float]
Box = tuple[float, float, float, float]  # x0, y0, x1, y1


@dataclass
class Request:
    id: str
    src: Point
    src_side: str  # "r": leaves to the right, "l": to the left
    dst: Point
    dst_side: str  # "l": entered from the left, "r": from the right
    net: str  # source key: connections from one source port share a trunk
    sink: str  # target key: connections into one target port share a trunk
    label_w: float = 0.0  # width of the edge's label (0: none)
    label_key: str = ""  # labels are placed once per (net, key): "" labels a fan-out once
    label_short_w: float = 0.0  # a shorter form tried when the label does not fit (0: none)


@dataclass
class Routed:
    paths: dict[str, list[Point]]
    junctions: list[tuple[Point, list[str]]]  # (point, ids of the edges of its net)
    labels: dict[str, Point]
    need: float = 0.0  # widest channel shortfall (px); > 0 asks for a wider placement
    bounds: Box = (0.0, 0.0, 0.0, 0.0)
    short: set[str] = field(default_factory=set)  # edges labelled with their short form


@dataclass
class _Channel:
    x0: float
    x1: float
    trunks: dict[str, list[float]] = field(default_factory=dict)  # key -> [y lo, y hi]
    x: dict[str, float] = field(default_factory=dict)  # key -> track x

    @property
    def mid(self) -> float:
        return (self.x0 + self.x1) / 2


def columns(boxes: list[Box]) -> list[tuple[float, float]]:
    """The x-extents of the columns of boxes (overlapping extents merged)."""
    spans = sorted((b[0], b[2]) for b in boxes)
    out: list[list[float]] = []
    for a, b in spans:
        if out and a <= out[-1][1] + 1:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def route(requests: list[Request], boxes: list[Box]) -> Routed:
    cols = columns(boxes)
    left = (cols[0][0] if cols else 0.0) - 60.0
    right = (cols[-1][1] if cols else 0.0) + 60.0
    edges = [left] + [x for c in cols for x in c] + [right]
    channels = [_Channel(edges[2 * k], edges[2 * k + 1]) for k in range(len(cols) + 1)]

    def channel_at(x: float, side: str) -> _Channel:
        """The channel on ``side`` of a port at ``x``."""
        if side == "r":
            return next((c for c in channels if c.x0 >= x - 1), channels[-1])
        return next((c for c in reversed(channels) if c.x1 <= x + 1), channels[0])

    plan: list[tuple[Request, _Channel, _Channel, float | None]] = []
    lanes: list[tuple[float, float, float, str]] = []  # y, x lo, x hi, net
    for r in requests:
        cs = channel_at(r.src[0], r.src_side)
        ct = channel_at(r.dst[0], r.dst_side)
        same = cs is ct
        lane = None
        if not same:
            lane = _lane(r, cs.mid, ct.mid, boxes, lanes)
            lanes.append((lane, min(cs.mid, ct.mid), max(cs.mid, ct.mid), r.net))
        plan.append((r, cs, ct, lane))
        ys = (r.src[1], lane if lane is not None else r.dst[1])
        cs.trunks.setdefault(f"s:{r.net}", [min(ys), max(ys)])
        t = cs.trunks[f"s:{r.net}"]
        t[0], t[1] = min(t[0], *ys), max(t[1], *ys)
        if not same:
            ys2 = (lane, r.dst[1])
            ct.trunks.setdefault(f"t:{r.sink}", [min(ys2), max(ys2)])
            t = ct.trunks[f"t:{r.sink}"]
            t[0], t[1] = min(t[0], *ys2), max(t[1], *ys2)
    need = 0.0
    for c in channels:
        need = max(need, _tracks(c))
    paths: dict[str, list[Point]] = {}
    for r, cs, ct, lane in plan:
        xs = cs.x[f"s:{r.net}"]
        if lane is None:
            pts = [r.src, (xs, r.src[1]), (xs, r.dst[1]), r.dst]
        else:
            xt = ct.x[f"t:{r.sink}"]
            pts = [r.src, (xs, r.src[1]), (xs, lane), (xt, lane), (xt, r.dst[1]), r.dst]
        paths[r.id] = _simplify(pts)
    junctions = _junctions(requests, paths)
    short: set[str] = set()
    labels = _labels(requests, paths, boxes, short)
    allpts = [p for pts in paths.values() for p in pts] + [
        p for b in boxes for p in ((b[0], b[1]), (b[2], b[3]))]
    bounds = (min(p[0] for p in allpts), min(p[1] for p in allpts),
              max(p[0] for p in allpts), max(p[1] for p in allpts)) if allpts else (0, 0, 0, 0)
    return Routed(paths, junctions, labels, need, bounds, short)


def _labels(requests: list[Request], paths: dict[str, list[Point]], boxes: list[Box],
            short: set[str] | None = None) -> dict[str, Point]:
    """Each label on a horizontal segment of its edge, where it overlaps no box and no
    label already placed; an edge with no such place goes without (its tooltip and the
    tables still give the width)."""
    placed: list[Box] = []
    out: dict[str, Point] = {}
    nets: set[tuple[str, str]] = set()
    for r in sorted(requests, key=lambda r: r.id):
        if r.label_w <= 0 or r.id not in paths or (r.net, r.label_key) in nets:
            continue  # a fan-out is labelled once (per distinct label when keyed)
        pts = paths[r.id]
        segs = sorted(((abs(b[0] - a[0]), a, b) for a, b in zip(pts, pts[1:], strict=False)
                       if a[1] == b[1]), key=lambda t: -t[0])
        done = False
        widths = [(r.label_w, False)] + ([(r.label_short_w, True)] if r.label_short_w else [])
        for lw, is_short in widths:
            for length, a, b in segs:
                if length < lw + 6:
                    continue
                lo = min(a[0], b[0])
                for frac in (0.5, 0.3, 0.7, 0.15, 0.85):
                    cx = lo + length * frac
                    if cx - lw / 2 < lo + 2 or cx + lw / 2 > lo + length - 2:
                        continue
                    box = (cx - lw / 2, a[1] - 11, cx + lw / 2, a[1] - 1)
                    if any(_overlap(box, o) for o in placed + boxes):
                        continue
                    placed.append(box)
                    nets.add((r.net, r.label_key))
                    out[r.id] = (cx, a[1] - 4)
                    if is_short and short is not None:
                        short.add(r.id)
                    done = True
                    break
                if done:
                    break
            if done:
                break
    return out


def _overlap(a: Box, b: Box) -> bool:
    return a[0] < b[2] and a[2] > b[0] and a[1] < b[3] and a[3] > b[1]


def _tracks(c: _Channel) -> float:
    """Give each trunk of a channel its own track (interval colouring by y-range);
    returns how much wider the channel would need to be (0 when it fits)."""
    order = sorted(c.trunks.items(), key=lambda kv: (kv[1][0], kv[1][1], kv[0]))
    track_end: list[float] = []
    assigned: dict[str, int] = {}
    for key, (lo, hi) in order:
        for k, end in enumerate(track_end):
            if lo > end + SPACING:
                track_end[k] = hi
                assigned[key] = k
                break
        else:
            assigned[key] = len(track_end)
            track_end.append(hi)
    n = len(track_end)
    width = c.x1 - c.x0 - 2 * STUB
    step = SPACING if n <= 1 else min(SPACING * 1.6, max(SPACING, width / (n - 1)))
    for key, k in assigned.items():
        c.x[key] = c.mid + (k - (n - 1) / 2) * step
    return max(0.0, (n - 1) * SPACING - width)


def _blocked(y: float, xa: float, xb: float, boxes: list[Box]) -> bool:
    lo, hi = min(xa, xb), max(xa, xb)
    return any(b[1] - CLEAR < y < b[3] + CLEAR and b[0] - 1 < hi and b[2] + 1 > lo
               for b in boxes)


def _lane(r: Request, xa: float, xb: float, boxes: list[Box],
          lanes: list[tuple[float, float, float, str]]) -> float:
    """The y of the horizontal run between the source's and the target's channels."""
    lo, hi = min(xa, xb), max(xa, xb)

    def free(y: float) -> bool:
        if _blocked(y, lo, hi, boxes):
            return False
        return not any(net != r.net and abs(ly - y) < SPACING and lx0 < hi and lx1 > lo
                       for ly, lx0, lx1, net in lanes)

    for y in (r.dst[1], r.src[1]):
        if free(y):
            return y
    inside = [b for b in boxes if b[0] - 1 < hi and b[2] + 1 > lo]
    cands: list[float] = []
    for b in inside:
        for k in range(8):
            cands += [b[1] - CLEAR - SPACING * (k + 0.5), b[3] + CLEAR + SPACING * (k + 0.5)]
    target = (r.src[1] + r.dst[1]) / 2
    for y in sorted(cands, key=lambda y: (abs(y - r.dst[1]) + abs(y - r.src[1]),
                                          abs(y - target), y)):
        if free(y):
            return y
    top = min((b[1] for b in inside), default=r.dst[1])
    return top - CLEAR - SPACING * (1 + len(lanes) % 6)


def _simplify(pts: list[Point]) -> list[Point]:
    """Drop repeated and collinear points."""
    out: list[Point] = []
    for p in pts:
        p = (round(p[0], 1), round(p[1], 1))
        if out and p == out[-1]:
            continue
        if len(out) >= 2:
            a, b = out[-2], out[-1]
            if (a[0] == b[0] == p[0]) or (a[1] == b[1] == p[1]):
                out[-1] = p
                continue
        out.append(p)
    return out


def _junctions(requests: list[Request], paths: dict[str, list[Point]]
               ) -> list[tuple[Point, list[str]]]:
    """Points where one net (a fan-out from a source, or a fan-in into a target) splits:
    three or more directions leave the point along that net's segments."""
    groups: dict[str, list[str]] = {}
    for r in requests:
        groups.setdefault(f"s:{r.net}", []).append(r.id)
        groups.setdefault(f"t:{r.sink}", []).append(r.id)
    out: dict[Point, list[str]] = {}
    for ids in groups.values():
        if len(ids) < 2:
            continue
        segs = [(a, b) for i in ids for a, b in zip(paths[i], paths[i][1:], strict=False)
                if a != b]
        points = {p for i in ids for p in paths[i][1:-1]}
        for p in points:
            dirs: set[tuple[int, int]] = set()
            for a, b in segs:
                for q, other in ((a, b), (b, a)):
                    if q == p:
                        dirs.add(_dir(p, other))
                if _inside(p, a, b):
                    dirs.add(_dir(p, a))
                    dirs.add(_dir(p, b))
            if len(dirs) >= 3:
                out.setdefault(p, sorted(ids))
    return sorted(out.items())


def _dir(p: Point, q: Point) -> tuple[int, int]:
    return ((q[0] > p[0]) - (q[0] < p[0]), (q[1] > p[1]) - (q[1] < p[1]))


def _inside(p: Point, a: Point, b: Point) -> bool:
    if a[0] == b[0] == p[0]:
        return min(a[1], b[1]) < p[1] < max(a[1], b[1])
    if a[1] == b[1] == p[1]:
        return min(a[0], b[0]) < p[0] < max(a[0], b[0])
    return False
