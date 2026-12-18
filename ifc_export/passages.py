"""Optional unfilled passage candidates supported by measured voids between rooms."""

import numpy as np
from shapely.geometry import Point

from .reconstruction import Opening, clear_spans


def gaps(wall, xyz):
    """Find floor-level gaps flanked by jambs and covered by a solid lintel."""
    s, t = xyz[:, wall.axis], xyz[:, 1 - wall.axis]
    z = xyz[:, 2] - wall.z
    inside = (abs(t - wall.line) < wall.thickness / 2 + .035) & (z > .08)
    along = np.linspace(wall.start, wall.end, round(wall.length / .05) + 1)
    levels = np.arange(.10, min(wall.height - .04, 3.), .1)
    grid = np.histogram2d(s[inside], z[inside], bins=(along, levels))[0] > 0
    lower = grid[:, levels[1:] <= 1.95]
    empty = lower.mean(axis=1) <= .10
    edges = np.flatnonzero(np.diff(np.r_[False, empty, False]))
    for i, j in edges.reshape(-1, 2):
        if not .62 <= along[j] - along[i] <= 1.55 or i < 2 or j + 2 > len(grid):
            continue
        if min(lower[i-2:i].mean(), lower[j:j+2].mean()) < .55:
            continue
        profile = grid[i:j].mean(axis=0)
        head = np.flatnonzero((levels[:-2] >= 1.95) & (profile[:-1] > .70) & (profile[1:] > .70))
        if len(head) and profile[:head[0]].mean() < .08:
            yield float(along[i]), float(along[j]), float(levels[head[0]])


def infer_passages(walls, rooms, apertures, xyz):
    result = []
    for index, wall in enumerate(walls):
        if not wall.from_faces or wall.length < .90 or wall.height < 2.3:
            continue
        spans = list(clear_spans(walls, index))
        for start, end, height in gaps(wall, xyz):
            if any(o.host == index and o.start < end + .10 and o.end > start - .10 for o in apertures):
                continue
            center = (start + end) / 2
            span = next(((a, b) for a, b in spans if a < center < b), None)
            if span is None:
                continue
            lo, hi = max(start, span[0]), min(end, span[1])
            if hi - lo < max(.60, .90 * (end - start)):
                continue
            half = wall.thickness / 2
            sides = [Point(wall.xy(center, wall.line + sign * (half + .12))) for sign in (-1, 1)]
            adjacent = {i for i, room in enumerate(rooms) if any(room.contains(p) for p in sides)}
            if len(adjacent) != 2:
                continue
            cut = wall.strip(lo, hi, wall.line - half - .025, wall.line + half + .025)
            if wall.opening_volume(cut, wall.z, wall.z + height) < .995 * (hi - lo) * wall.thickness * height:
                continue
            label = f'Scan passage {len(result)+1:02d} (review)'
            result.append(Opening('Passage', index, lo, hi, wall.z, wall.z + height, {label}, cut))
    return result
