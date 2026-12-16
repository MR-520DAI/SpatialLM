"""Reconstruct walls, openings, and spaces from a SpatialLM prediction."""

import math
from dataclasses import dataclass, field, replace
from itertools import combinations

import numpy as np
from shapely import set_precision
from shapely.geometry import LineString, Polygon, box
from shapely.ops import polygonize, unary_union

from .layout_input import wall_length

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
        return set_precision(self.strip(self.start-self.reach[0], self.end+self.reach[1], self.line-half, self.line+half), .0001)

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
    walls = sorted(walls, key=lambda w: (-w.paired,-w.length,w.axis,w.line,w.start))
    i = 0
    while i < len(walls):
        a = walls[i]
        merged = False
        for j in range(i+1,len(walls)):
            b = walls[j]
            delta = abs(a.line-b.line)
            if not compatible(a,b) or delta > offset or overlap(a,b) < -gap:
                continue
            if delta > .015 and overlap(a,b) < max(.25, .55*min(a.length,b.length)):
                continue
            if a.paired and b.paired and abs(a.thickness-b.thickness)>.065:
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
        if (compatible(a,b) and .055<=delta<=.335 and shared>=.38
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
    updates={}
    for i,w in enumerate(walls):
        for side,end in enumerate((w.start,w.end)):
            matches=[]
            for j,other in enumerate(walls):
                if w.axis==other.axis or abs(w.z-other.z)>.06:
                    continue
                dx=abs(other.line-end)
                dy=max(other.start-w.line,w.line-other.end,0)
                dist=math.hypot(dx,dy)
                if dist<=.28 and dx<=min(.24,w.length*.48+.02):
                    matches.append((dist,dx,j))
            if matches:
                _,_,j=min(matches)
                updates[(i,side)]=j
    old=[(w.start,w.end) for w in walls]
    for (i,side),j in updates.items():
        w,o=walls[i],walls[j]
        if side==0:
            w.start=o.line
        else:
            w.end=o.line
    for i,w in enumerate(walls):
        if w.length<.045:
            w.start,w.end=old[i]
    for (i,side),j in updates.items():
        w,o=walls[i],walls[j]
        end=(w.start,w.end)[side]
        if abs(end-o.line)>.0002 or not o.start-.001<=w.line<=o.end+.001:
            continue
        w.reach[side]=o.thickness/2
    return len(updates)

def polygons(shape):
    if shape.is_empty:
        return []
    if shape.geom_type=='Polygon':
        return [shape]
    return [p for item in getattr(shape,'geoms',[]) for p in polygons(item)]

def walls_and_rooms(walls):
    ordered=sorted(walls,key=lambda w:(-w.thickness,-w.length,w.axis,w.line,w.start))
    gross=[]
    for w in ordered:
        footprint=w.raw_footprint()
        for previous in gross:
            if abs(w.z-previous.z)<.06:
                footprint=footprint.difference(previous.footprint)
        pieces=[p for p in polygons(footprint) if p.area>.0001]
        for piece in pieces:
            bounds=piece.bounds
            lo=max(w.start,bounds[w.axis])
            hi=min(w.end,bounds[w.axis+2])
            if hi-lo>.025:
                gross.append(replace(w,start=lo,end=hi,footprint=piece))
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
            half=wall.thickness/2+.025
            candidate_cut=wall.strip(lo,hi,wall.line-half,wall.line+half)
            coverage=wall.footprint.intersection(candidate_cut).area/((hi-lo)*wall.thickness)
            if coverage<.53:
                continue
            possible.append(((hi-lo)/item.width - 2.0*delta + (.23 if attached else 0.)+.20*coverage,i,lo,hi))
        if not possible:
            unresolved.append((item.name,'no geometrically supported host'))
            continue
        _,idx,a,b=max(possible)
        wall=walls[idx]
        low,high=max(wall.z,item.cz-item.height*.5),min(wall.z+wall.height,item.cz+item.height*.5)
        if high-low<max(.27,.62*item.height):
            unresolved.append((item.name,'height does not fit host'))
            continue
        if kind=='Door' and 0<=low-wall.z<.08:
            low=wall.z
        if b-a<item.width-.04 or abs(low-(item.cz-item.height*.5))>.045 or abs(high-(item.cz+item.height*.5))>.045:
            adjusted.append(item.name)
        half=wall.thickness/2+.025
        cut=wall.strip(a,b,wall.line-half,wall.line+half)
        area=cut.intersection(wall.footprint).area
        if area<.53*(b-a)*wall.thickness:
            unresolved.append((item.name,'junction leaves insufficient wall for an opening'))
            continue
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

