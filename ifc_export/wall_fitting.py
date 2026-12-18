"""Fit continuous wall axes to fragmented, axis-aligned SpatialLM faces (metres)."""

from dataclasses import replace
from itertools import combinations

import numpy as np

from .reconstruction import compatible, overlap


def bridged_recess(a, b, faces):
    """Only close larger breaks if the prediction traces a shallow detour."""
    left, right = sorted((a, b), key=lambda w: w.start)
    return any(compatible(a, w) and abs(w.line - a.line) <= .22
               and abs(w.start - left.end) < .025 and abs(w.end - right.start) < .025
               for w in faces)


def face_runs(faces):
    """Rejoin room-side fragments before looking for the opposite side."""
    runs = sorted(faces, key=lambda w: -w.length)
    result = []
    while runs:
        a = runs.pop(0)
        while True:
            candidates = []
            for i, b in enumerate(runs):
                if not compatible(a, b):
                    continue
                offset = abs(a.line - b.line)
                shared = overlap(a, b)
                if a.from_faces or b.from_faces:
                    if not (a.from_faces and b.from_faces and offset < .015
                            and abs(a.thickness - b.thickness) < .01 and shared >= -.06):
                        continue
                elif offset <= .055:
                    if shared < -.34 and (shared < -.50 or not bridged_recess(a, b, faces)):
                        continue
                elif (offset > .16 or not -.32 <= shared <= .02
                      or b.length < .40 or a.length < 3 * offset):
                    continue
                candidates.append((offset, -shared, i))
            if not candidates:
                break
            b = runs.pop(min(candidates)[-1])
            a = replace(a, start=min(a.start, b.start), end=max(a.end, b.end),
                        sources=a.sources | b.sources)
        result.append(a)
    return result


def collapse_returns(runs, hosts):
    """Remove small offsets in a continuous wall, preserving free-standing short walls."""
    keep = []
    for w in sorted(runs, key=lambda x: -x.length):
        if w.from_faces or w.sources & hosts:
            keep.append(w)
            continue
        for a in keep:
            if a.from_faces or len(a.sources) < 2 or a.length < 3 * w.length:
                continue
            if abs(a.z - w.z) > .06 or abs(a.height - w.height) > .1:
                continue
            if w.axis == a.axis:
                # A shallow recess along a much longer face.
                absorbed = (w.length <= .50 and abs(a.line - w.line) <= (.31 if w.length < .1 else .22)
                            and overlap(a, w) >= w.length - .01)
            else:
                # End caps and the two returns of a recess.
                absorbed = (w.length <= .30 and a.start - .01 <= w.line <= a.end + .01
                            and w.start - .025 <= a.line <= w.end + .025)
            if absorbed:
                a.sources.update(w.sources)
                break
        else:
            keep.append(w)
    return keep


def surface_peaks(wall, xyz):
    """Estimate stable scan faces using support along the wall at multiple heights."""
    s, t = xyz[:, wall.axis], xyz[:, 1 - wall.axis]
    z = xyz[:, 2] - wall.z
    mask = ((s > wall.start + .04) & (s < wall.end - .04) & (abs(t - wall.line) < .39)
            & (z > .20) & (z < min(2.35, wall.height - .20)))
    s, t, z = s[mask], t[mask], z[mask]
    counts, edges = np.histogram(t, np.arange(wall.line - .4, wall.line + .41, .01))
    density = np.convolve(counts, [1, 4, 6, 4, 1], mode='same') / 16
    peaks = np.flatnonzero((density[1:-1] > density[:-2]) &
                           (density[1:-1] >= density[2:]) & (density[1:-1] >= 10)) + 1
    along = np.linspace(wall.start, wall.end, max(3, round(wall.length / .12) + 1))
    for i in peaks:
        near = abs(t - (edges[i] + .005)) < .024
        grid = np.histogram2d(s[near], z[near], bins=(along, [.2, .7, 1.25, 1.8, 2.35]))[0]
        covered = (grid >= 2).sum(axis=1) >= 3
        if covered.mean() >= .10:
            yield round(float(np.median(t[near])), 3), covered


def fit_faces(wall, xyz):
    if wall.depth_source == 'SpatialLM prediction' or wall.length < .4:
        return
    peaks = list(surface_peaks(wall, xyz))
    pairs = []
    for (left, first), (right, second) in combinations(peaks, 2):
        a, b = first.mean(), second.mean()
        if not .075 <= right - left <= .34 or min(a, b) < .16:
            continue
        # A window and a wall in different bays can also produce two strong peaks.
        common = (first & second).mean()
        if common < .55 * min(a, b):
            continue
        if wall.paired:
            error = max(abs(left - wall.line + wall.thickness / 2),
                        abs(right - wall.line - wall.thickness / 2))
            if error > .115:
                continue
        else:
            error = min(abs(left - wall.line), abs(right - wall.line))
            if error > .06 or min(a, b) < .55 * max(a, b):
                continue
        pairs.append((common / (1 + error / .12), left, right))
    if pairs:
        _, left, right = max(pairs)
        wall.line = round((left + right) / 2, 4)
        wall.thickness = round(right - left, 3)
        wall.from_faces = True
        wall.depth_source = 'Point cloud parallel surfaces'


def extend_hosts(walls, fixtures, xyz):
    """Bridge a truncated opening host only up to a measured, bounded continuation."""
    for item in fixtures:
        for wall in walls:
            if item.parent_wall not in wall.sources or not wall.paired:
                continue
            s, t = (item.cx, item.cy) if wall.axis == 0 else (item.cy, item.cx)
            if wall.start <= s <= wall.end or abs(t - wall.line) > wall.thickness / 2 + .05:
                continue
            sign = 1 if s > wall.end else -1
            end = wall.end if sign == 1 else wall.start
            stops = [b.line for b in walls if b.axis != wall.axis
                     and b.start <= wall.line <= b.end and (b.line - end) * sign > .25
                     and min(wall.z + wall.height, b.z + b.height) > max(wall.z, b.z)]
            if not stops:
                continue
            stop = min(stops, key=lambda x: abs(x - end))
            if (stop - s) * sign < item.width / 2 or abs(stop - end) > item.width + 1.2:
                continue
            segment = replace(wall, start=min(stop, end), end=max(stop, end))
            peaks = list(surface_peaks(segment, xyz))
            if all(any(abs(pos - face) < .06 and covered.mean() >= .22 for pos, covered in peaks)
                   for face in (wall.line - wall.thickness / 2, wall.line + wall.thickness / 2)):
                wall.start, wall.end = min(wall.start, stop), max(wall.end, stop)


def fit_walls(faces, xyz, fixtures):
    runs = collapse_returns(face_runs(faces), {o.parent_wall for o in fixtures})
    candidates = []
    for (i, a), (j, b) in combinations(enumerate(runs), 2):
        if a.from_faces or b.from_faces or not compatible(a, b):
            continue
        shared = overlap(a, b)
        if (.055 <= abs(a.line - b.line) <= .335 and shared >= .38
                and shared >= .60 * min(a.length, b.length)
                and shared >= .40 * max(a.length, b.length)):
            candidates.append((shared, i, j))

    used = set()
    walls = []
    for _, i, j in sorted(candidates, reverse=True):
        if i in used or j in used:
            continue
        a, b = runs[i], runs[j]
        wall = replace(a, line=round((a.line + b.line) / 2, 4),
                       start=min(a.start, b.start), end=max(a.end, b.end),
                       thickness=round(abs(a.line - b.line), 4),
                       sources=a.sources | b.sources, paired=True, from_faces=True,
                       depth_source='Paired predicted wall faces')
        walls.append(wall)
        used.update((i, j))
    walls.extend(w for i, w in enumerate(runs) if i not in used)
    extend_hosts(walls, fixtures, xyz)
    for wall in walls:
        fit_faces(wall, xyz)
    return walls
