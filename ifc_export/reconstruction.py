"""Reconstruct walls, openings, and spaces from a SpatialLM prediction."""

import math
from dataclasses import dataclass, field, replace
from itertools import combinations

import numpy as np
from shapely import set_precision
from shapely.geometry import LineString, Polygon, box
from shapely.ops import polygonize, unary_union

from .layout_input import wall_length

GRID_SIZE = 0.0001


@dataclass(frozen=True)
class WallSolid:
    footprint: Polygon
    bottom: float
    top: float


@dataclass
class Wall:
    axis: int
    line: float
    start: float
    end: float
    sources: set
    z: float
    height: float
    thickness: float = .16
    paired: bool = False
    from_faces: bool = False
    depth_source: str = 'Assumed 160 mm'
    reach: list = field(default_factory=lambda: [0., 0.])
    footprint: object = None
    solids: tuple[WallSolid, ...] = ()

    @property
    def length(self):
        return self.end - self.start

    def xy(self, s, t=None):
        t = self.line if t is None else t
        return (s,t) if self.axis == 0 else (t,s)

    def strip(self, a, b, t0, t1):
        return box(*self.xy(a,t0), *self.xy(b,t1))

    def raw_footprint(self):
        half = self.thickness / 2
        return set_precision(self.strip(self.start-self.reach[0], self.end+self.reach[1], self.line-half, self.line+half), GRID_SIZE)

    def opening_volume(self, cut, bottom, top):
        return sum(
            solid.footprint.intersection(cut).area * (min(top, solid.top) - max(bottom, solid.bottom))
            for solid in self.solids
            if min(top, solid.top) > max(bottom, solid.bottom)
        )

def normalize(walls):
    out = []
    zero = set()
    for raw in walls:
        if wall_length(raw) < .01:
            zero.add(raw.name)
            continue
        a, b = (raw.x1,raw.y1), (raw.x2,raw.y2)
        axis = int(abs(b[1]-a[1]) > abs(b[0]-a[0]))
        assert abs(b[1-axis] - a[1-axis]) < .001, raw.name
        positive_width = .045 <= raw.thickness <= .45
        out.append(Wall(axis, round(a[1-axis],4), round(min(a[axis], b[axis]),4),
                        round(max(a[axis], b[axis]),4), {raw.name},
                        raw.z1, raw.height, raw.thickness if positive_width else .16,
                        depth_source='SpatialLM prediction' if positive_width else 'Assumed 160 mm'))
    return out, zero

def overlap(a,b):
    return min(a.end,b.end) - max(a.start,b.start)

def compatible(a,b):
    return a.axis == b.axis and abs(a.z-b.z)<.06 and abs(a.height-b.height)<.1

def merge_runs(walls, offset, gap):
    walls = sorted(walls, key=lambda w: (-w.from_faces, -w.paired, -w.length, w.axis, w.line, w.start))
    i = 0
    while i < len(walls):
        a = walls[i]
        merged = False
        for j in range(i+1,len(walls)):
            b = walls[j]
            delta = abs(a.line-b.line)
            shared = overlap(a, b)
            if not compatible(a, b) or delta > offset or shared < -gap:
                continue
            lateral_touch = delta <= min(a.thickness, b.thickness) / 3 and shared >= -.075
            if delta > .015 and shared < max(.25, .55 * min(a.length, b.length)) and not lateral_touch:
                continue
            if a.from_faces and b.from_faces and abs(a.thickness - b.thickness) > .065:
                continue
            a.start, a.end = min(a.start,b.start), max(a.end,b.end)
            a.sources.update(b.sources)
            walls.pop(j)
            merged = True
            break
        if not merged:
            i += 1
    return walls

def read_cloud(path):
    fields = {}
    with open(path,'rb') as cloud:
        in_vertices = False
        kinds = {'float':'<f4','uchar':'u1','double':'<f8'}
        stride = 0
        while True:
            line = cloud.readline().decode('ascii').strip().split()
            if line[0]=='format':
                assert line[1]=='binary_little_endian'
            if line[0]=='element':
                in_vertices=line[1]=='vertex'
                if in_vertices:
                    count=int(line[2])
            if line[0]=='property' and in_vertices:
                kind=kinds[line[1]]
                fields[line[2]]=(kind,stride)
                stride+=np.dtype(kind).itemsize
            if line[0]=='end_header':
                offset=cloud.tell()
                break
    dtype=np.dtype({'names':list(fields), 'formats':[v[0] for v in fields.values()],
                    'offsets':[v[1] for v in fields.values()], 'itemsize':stride})
    data=np.memmap(path,mode='r',dtype=dtype,offset=offset,shape=(count,))
    rng=np.random.default_rng(55)
    indices=np.sort(rng.choice(count,size=min(count,850000),replace=False))
    return np.column_stack([data[k][indices] for k in 'xyz'])

def estimate_unpaired(walls, xyz):
    fitted = 0
    for wall in walls:
        if wall.depth_source != 'Assumed 160 mm' or wall.length < .5:
            continue
        s = xyz[:,wall.axis]
        d = xyz[:,1-wall.axis]-wall.line
        z = xyz[:,2]-wall.z
        nearby = (s>wall.start+.10)&(s<wall.end-.10)&(z>.35)&(z<min(2.2,wall.height-.25))&(abs(d)<.38)
        dd, ss, zz = d[nearby], s[nearby], z[nearby]
        if len(dd)<60:
            continue
        def coverage(center):
            is_near = abs(dd-center)<.022
            occupancy = set(zip(((ss[is_near]-wall.start)/.22).astype(int), ((zz[is_near]-.35)/.27).astype(int)))
            return len(occupancy)
        bins=np.arange(-.375,.385,.01)
        histogram,edges=np.histogram(dd,bins)
        centers=(edges[:-1]+edges[1:])*.5
        peaks=[c for i,c in enumerate(centers[1:-1],1) if histogram[i]>=max(10,histogram[i-1],histogram[i+1])]
        anchored=sorted((coverage(float(c)),float(c)) for c in peaks if abs(c)<.055)
        if not anchored or anchored[-1][0]<9:
            continue
        support,near=anchored[-1]
        opposite=sorted((coverage(float(c)),float(c)) for c in peaks if .08<=abs(c-near)<=.31)
        if not opposite or opposite[-1][0]<max(12,.56*support):
            continue
        strength,far=opposite[-1]
        valley=coverage((near+far)/2)
        if valley>max(5,.42*min(support,strength)):
            continue
        other_side=[weight for weight,c in opposite if (c-near)*(far-near)<0]
        if other_side and max(other_side)>.76*strength:
            continue
        center=wall.line+far/2
        if any(other is not wall and compatible(wall,other) and overlap(wall,other)>.40
               and abs(other.line-center)<(other.thickness+abs(far-near))/2-.018 for other in walls):
            continue
        wall.line=round(center,4)
        wall.thickness=round(abs(far-near),4)
        wall.from_faces=True
        wall.depth_source='Point cloud parallel surfaces'
        fitted +=1
    return fitted

def pair_faces(walls):
    ranking=[]
    for (i,a),(j,b) in combinations(enumerate(walls),2):
        delta=abs(a.line-b.line)
        shared=overlap(a,b)
        if (a.depth_source == b.depth_source == 'Assumed 160 mm'
                and compatible(a,b) and .055<=delta<=.335 and shared>=.38
                and shared>=.63*min(a.length,b.length) and shared>=.43*max(a.length,b.length)):
            score=shared + .45*shared/max(a.length,b.length) - .9*max(0.,delta-.22)
            ranking.append((score,i,j))
    consumed=set()
    combined=[]
    for _,i,j in sorted(ranking,reverse=True):
        if i in consumed or j in consumed:
            continue
        a,b=walls[i],walls[j]
        low,high=min(a.start,b.start),max(a.end,b.end)
        if abs(a.start-b.start) > .40 or abs(a.end-b.end) > .40:
            low,high=max(a.start,b.start),min(a.end,b.end)
            for original in (a,b):
                for lo,hi in [(original.start,low),(high,original.end)]:
                    if hi-lo>.22:
                        combined.append(Wall(original.axis,original.line,lo,hi,set(original.sources),
                                             original.z,original.height,original.thickness,depth_source=original.depth_source))
        combined.append(Wall(a.axis,round((a.line+b.line)/2,4),low,high,a.sources|b.sources,
                             (a.z+b.z)/2,(a.height+b.height)/2,round(abs(a.line-b.line),4),
                             paired=True, from_faces=True, depth_source='Paired predicted wall faces'))
        consumed.update((i,j))
    combined.extend(w for i,w in enumerate(walls) if i not in consumed)
    return combined,len(consumed)//2

def joints(walls):
    """Snap compatible ends to a shared axis intersection, then give them material to trim."""
    candidates = []
    ends = [[wall.start, wall.end] for wall in walls]
    for (i, a), (j, b) in combinations(enumerate(walls), 2):
        if a.axis == b.axis or min(a.z + a.height, b.z + b.height) <= max(a.z, b.z):
            continue
        a_side = min(range(2), key=lambda side: abs(ends[i][side] - b.line))
        b_side = min(range(2), key=lambda side: abs(ends[j][side] - a.line))
        a_distance = abs(ends[i][a_side] - b.line)
        b_distance = abs(ends[j][b_side] - a.line)
        a_near_end = a_distance <= min(.28, a.length * .45 + .02)
        b_near_end = b_distance <= min(.28, b.length * .45 + .02)

        if a_near_end and b_near_end and math.hypot(a_distance, b_distance) <= .34:
            candidates.append((math.hypot(a_distance, b_distance), ((i, a_side, j), (j, b_side, i))))
        elif a_near_end and b.start <= a.line <= b.end:
            candidates.append((a_distance, ((i, a_side, j),)))
        elif b_near_end and a.start <= b.line <= a.end:
            candidates.append((b_distance, ((j, b_side, i),)))

    updates = {}
    for _, connections in sorted(candidates):
        trial = []
        for i, side, other in connections:
            bounds = ends[i].copy()
            bounds[side] = walls[other].line
            if (i, side) in updates or bounds[1] - bounds[0] < .025:
                break
            trial.append(bounds)
        else:
            for (i, side, other), bounds in zip(connections, trial):
                ends[i] = bounds
                updates[i, side] = other

    for wall, (start, end) in zip(walls, ends):
        wall.start, wall.end = start, end
    for (i, side), j in updates.items():
        wall, other = walls[i], walls[j]
        if other.start - GRID_SIZE <= wall.line <= other.end + GRID_SIZE:
            wall.reach[side] = other.thickness / 2
    return len(updates)

def polygons(shape):
    if shape.is_empty:
        return []
    if shape.geom_type=='Polygon':
        return [shape]
    return [p for item in getattr(shape,'geoms',[]) for p in polygons(item)]

def partition_walls(walls):
    """Partition upright wall volumes wherever their vertical intervals overlap."""
    through = [0] * len(walls)
    for (i, a), (j, b) in combinations(enumerate(walls), 2):
        if a.axis == b.axis or min(a.z + a.height, b.z + b.height) <= max(a.z, b.z):
            continue
        if a.start + a.thickness < b.line < a.end - a.thickness and min(abs(b.start - a.line), abs(b.end - a.line)) <= GRID_SIZE:
            through[i] += 1
        if b.start + b.thickness < a.line < b.end - b.thickness and min(abs(a.start - b.line), abs(a.end - b.line)) <= GRID_SIZE:
            through[j] += 1

    ordered = sorted(enumerate(walls), key=lambda item: (-through[item[0]], -item[1].length, -item[1].thickness))
    footprints = [wall.raw_footprint() for wall in walls]
    heights = [(round(wall.z, 6), round(wall.z + wall.height, 6)) for wall in walls]
    levels = sorted({height for interval in heights for height in interval})
    slices = [[] for _ in walls]
    for bottom, top in zip(levels, levels[1:]):
        occupied = Polygon()
        for index, _ in ordered:
            low, high = heights[index]
            if low > bottom or high < top:
                continue
            profile = footprints[index].difference(occupied)
            occupied = occupied.union(footprints[index])
            parts = polygons(profile)
            if not parts:
                continue
            previous = slices[index][-len(parts):]
            if len(previous) == len(parts) and all(
                solid.top == bottom and solid.footprint.equals(part) for solid, part in zip(previous, parts)
            ):
                slices[index][-len(parts):] = [replace(solid, top=top) for solid in previous]
            else:
                slices[index].extend(WallSolid(part, bottom, top) for part in parts)

    gross = []
    for index, wall in enumerate(walls):
        solids = tuple(slices[index])
        if solids:
            footprint = unary_union([solid.footprint for solid in solids])
            gross.append(replace(wall, solids=solids, footprint=footprint))
    for index, wall in enumerate(walls):
        if not slices[index]:
          for owner in gross:
            if owner.opening_volume(footprints[index], *heights[index]) > GRID_SIZE**3:
                owner.sources.update(wall.sources)
    return gross


def wall_contacts(walls):
    for (i, a), (j, b) in combinations(enumerate(walls), 2):
        if not a.footprint.intersects(b.footprint):
            continue
        if any(solids_share_face(first, second) for first in a.solids for second in b.solids):
            yield i, j


def solids_share_face(a, b):
    shared_height = min(a.top, b.top) - max(a.bottom, b.bottom)
    if shared_height > GRID_SIZE:
        return a.footprint.boundary.intersection(b.footprint.boundary).length > GRID_SIZE
    if abs(shared_height) <= GRID_SIZE:
        return a.footprint.intersection(b.footprint).area > GRID_SIZE**2
    return False


def walls_and_rooms(walls):
    gross = partition_walls(walls)
    boundary=unary_union([LineString((w.xy(w.start),w.xy(w.end))) for w in gross])
    wall_union=unary_union([w.footprint for w in gross])
    candidates=[]
    for face in polygonize(boundary):
        if len(face.exterior.coords)<5 or face.area<.85:
            continue
        clear=face.difference(wall_union)
        for p in polygons(clear):
            if p.area>.72 and p.buffer(-.24).area>.12:
                candidates.append((p,face))
    closed=[]
    for part in polygons(wall_union):
        for hole in part.interiors:
            room=Polygon(hole)
            if room.area>.72 and room.buffer(-.24).area>.12:
                closed.append(room)
    rooms=list(closed)
    for room,_ in candidates:
        if not any(room.intersection(other).area>.5*room.area for other in rooms):
            rooms.append(room)
    slab_parts=list(rooms)
    enclosed=unary_union(rooms)
    for w in gross:
        if w.footprint.distance(enclosed)<.001 and w.footprint.boundary.intersection(enclosed.boundary).length>.05:
            slab_parts.append(w.footprint)
    slab=unary_union(slab_parts)
    return gross,rooms,slab

@dataclass
class Opening:
    kind: str
    host: int
    start: float
    end: float
    bottom: float
    top: float
    sources: set
    cut: object

def openings(walls, fixtures, original):
    out=[]
    unresolved=[]
    adjusted=[]
    for kind,item in fixtures:
        base=original.get(item.parent_wall)
        xy=(item.cx,item.cy)
        if base and wall_length(base)>.02:
            required_axis=int(abs(base.y2-base.y1)>abs(base.x2-base.x1))
        else:
            required_axis=None
        possible=[]
        for i,wall in enumerate(walls):
            s,t=xy[wall.axis],xy[1-wall.axis]
            delta=abs(t-wall.line)
            attached=item.parent_wall in wall.sources
            if (required_axis is not None and required_axis != wall.axis) or delta>(.26 if attached else .165):
                continue
            a,b=s-item.width/2,s+item.width/2
            lo,hi=max(a,wall.start),min(b,wall.end)
            if hi-lo<max(.24,.68*item.width):
                continue
            if required_axis is None and delta>.10:
                continue
            low = max(wall.z, item.cz - item.height / 2)
            high = min(wall.z + wall.height, item.cz + item.height / 2)
            if high - low < max(.27, .62 * item.height):
                continue
            if kind == 'Door' and low - wall.z < .08:
                low = wall.z
            half=wall.thickness/2+.025
            candidate_cut=wall.strip(lo,hi,wall.line-half,wall.line+half)
            coverage = wall.opening_volume(candidate_cut, low, high) / ((hi - lo) * wall.thickness * (high - low))
            if coverage<.53:
                continue
            score = (hi - lo) / item.width - 2.0 * delta + (.23 if attached else 0.) + .20 * coverage
            possible.append((score, i, lo, hi, low, high, candidate_cut))
        if not possible:
            unresolved.append((item.name,'no geometrically supported host'))
            continue
        _, idx, a, b, low, high, cut = max(possible, key=lambda candidate: candidate[:2])
        if b-a<item.width-.04 or abs(low-(item.cz-item.height*.5))>.045 or abs(high-(item.cz+item.height*.5))>.045:
            adjusted.append(item.name)
        same=next((o for o in out if o.host==idx and abs(o.bottom-low)<.16 and abs(o.top-high)<.19
                   and min(o.end,b)-max(o.start,a)>.70*min(b-a,o.end-o.start)),None)
        if same:
            same.sources.add(item.name)
            continue
        clash=any(o.host==idx and min(o.end,b)-max(o.start,a)>.035
                 and min(o.top,high)-max(o.bottom,low)>.035 for o in out)
        if clash:
            unresolved.append((item.name,'overlapping opening prediction'))
            continue
        out.append(Opening(kind,idx,a,b,low,high,{item.name},cut))
    return out,unresolved,adjusted


def overlap_volume(footprints):
    # The inputs are extrusions. Compute overlap by partitioning at the z levels.
    levels=sorted(set(v for _,a,b in footprints for v in (a,b)))
    total=0.
    for bottom,top in zip(levels,levels[1:]):
        band=[p for p,a,b in footprints if a<=bottom and b>=top]
        total+=max(0.,sum(p.area for p in band)-unary_union(band).area)*(top-bottom)
    return total

