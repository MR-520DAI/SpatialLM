"""Export and verify a wall-integrated IFC4 model from a SpatialLM prediction."""

import argparse
import json
import math
import sys
import tempfile
from pathlib import Path

if not __package__:
    # Resolve package imports when the file is run directly.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "ifc_export"

import ifcopenshell as ifc
import numpy as np
from ifcopenshell import geom, validate
from ifcopenshell.api import aggregate, context, feature, geometry, project, pset, root, spatial, unit
from shapely.geometry import box
from shapely.geometry.polygon import orient
from shapely.ops import unary_union

from .layout_input import parse_spatiallm_txt
from .passages import infer_passages
from .wall_fitting import fit_walls
from .reconstruction import (
    joints,
    normalize,
    openings,
    overlap_volume,
    polygons,
    read_cloud,
    wall_contacts,
    walls_and_rooms,
)

def place(model,obj,anchor,angle=0.0):
    c,s=math.cos(angle),math.sin(angle)
    x,y,z=anchor
    matrix=np.array([[c,-s,0.,x],[s,c,0.,y],[0.,0.,1.,z],[0.,0.,0.,1.]])
    geometry.edit_object_placement(model,product=obj,matrix=matrix)

def add_prism(model,obj,shape,anchor,height,body,wall_solids=()):
    ax,ay,az=anchor
    def loop(points):
        return model.createIfcPolyline([model.createIfcCartesianPoint((float(x-ax),float(y-ay))) for x,y in points])
    solids=[]
    profiles = [(solid.footprint, solid.bottom, solid.top - solid.bottom) for solid in wall_solids]
    if not profiles:
        profiles = [(poly, az, height) for poly in polygons(shape)]
    for poly, bottom, depth in profiles:
        poly=orient(poly,sign=1.)
        outer=loop(poly.exterior.coords)
        if poly.interiors:
            profile=model.createIfcArbitraryProfileDefWithVoids('AREA',None,outer,[loop(ring.coords) for ring in poly.interiors])
        else:
            profile=model.createIfcArbitraryClosedProfileDef('AREA',None,outer)
        local=model.createIfcAxis2Placement3D(model.createIfcCartesianPoint((0.,0.,float(bottom-az))),None,None)
        solids.append(model.createIfcExtrudedAreaSolid(profile,local,model.createIfcDirection((0.,0.,1.)),float(depth)))
    representation=model.createIfcShapeRepresentation(body,'Body','SweptSolid',solids)
    geometry.assign_representation(model,product=obj,representation=representation)
    place(model,obj,anchor)

def add_provenance(model,obj,details):
    properties=pset.add_pset(model,product=obj,name='ScanToBIM')
    pset.edit_pset(model,pset=properties,properties=details)

def build_model(stem,walls,rooms,slab,apertures,objects):
    model=project.create_file(version='IFC4')
    job=root.create_entity(model,ifc_class='IfcProject',name=stem)
    unit.assign_unit(model,units=[unit.add_si_unit(model,unit_type=k) for k in ('LENGTHUNIT','AREAUNIT','VOLUMEUNIT')])
    world=context.add_context(model,context_type='Model')
    body=context.add_context(model,context_type='Model',context_identifier='Body',target_view='MODEL_VIEW',parent=world)
    axis_context=context.add_context(model,context_type='Model',context_identifier='Axis',target_view='GRAPH_VIEW',parent=world)
    site=root.create_entity(model,ifc_class='IfcSite',name='Site')
    building=root.create_entity(model,ifc_class='IfcBuilding',name='Building')
    floor=root.create_entity(model,ifc_class='IfcBuildingStorey',name='Ground Floor')
    for parent,child in ((job,site),(site,building),(building,floor)):
        aggregate.assign_object(model,products=[child],relating_object=parent)
    level=min(w.z for w in walls)
    floor.Elevation=level
    place(model,floor,(0.,0.,level))
    elements=[]
    wall_entities=[]
    for i,w in enumerate(walls,1):
        entity=root.create_entity(model,ifc_class='IfcWall',name=f'Wall {i:03d}')
        anchor=(*w.xy(w.start),w.z)
        add_prism(model,entity,w.footprint,anchor,w.height,body,wall_solids=w.solids)
        endpoint=(w.length,0.,0.) if w.axis==0 else (0.,w.length,0.)
        axis_curve=model.createIfcPolyline([model.createIfcCartesianPoint(x) for x in ((0.,0.,0.),endpoint)])
        geometry.assign_representation(model,product=entity,representation=model.createIfcShapeRepresentation(axis_context,'Axis','Curve3D',[axis_curve]))
        add_provenance(model,entity,{'SourcePredictions':', '.join(sorted(w.sources)),
              'NominalThicknessMetres':w.thickness,'ThicknessSource':w.depth_source})
        wall_entities.append(entity)
        elements.append(entity)
    for i, j in wall_contacts(walls):
        model.createIfcRelConnectsElements(ifc.guid.new(),None,None,None,None,wall_entities[i],wall_entities[j])
    spaces=[]
    for i,room in enumerate(sorted(rooms,key=lambda p:(p.centroid.y,p.centroid.x)),1):
        space=root.create_entity(model,ifc_class='IfcSpace',name=f'Space {i:02d}')
        add_prism(model,space,room,(*room.representative_point().coords[0],level),min(w.height for w in walls),body)
        spaces.append(space)
    if spaces:
        aggregate.assign_object(model,products=spaces,relating_object=floor)
    if not slab.is_empty:
        entity=root.create_entity(model,ifc_class='IfcSlab',predefined_type='FLOOR',name='Floor')
        add_prism(model,entity,slab,(*slab.representative_point().coords[0],level-.10),.10,body)
        elements.append(entity)
    for b in objects:
        from shapely.affinity import rotate,translate
        poly=rotate(box(-b.length/2,-b.width/2,b.length/2,b.width/2), b.rotation, origin=(0,0),use_radians=True)
        poly=translate(poly,b.cx,b.cy)
        entity=root.create_entity(model,ifc_class='IfcFurnishingElement',name=b.name)
        entity.Description=b.obj_class
        add_prism(model,entity,poly,(b.cx,b.cy,b.cz-b.height/2),b.height,body)
        elements.append(entity)
    spatial.assign_container(model,products=elements,relating_structure=floor)

    for aperture in apertures:
        host=walls[aperture.host]
        target=wall_entities[aperture.host]
        name=', '.join(sorted(aperture.sources))
        opening=root.create_entity(model,ifc_class='IfcOpeningElement',predefined_type='OPENING',name=name+' opening')
        anchor=(*host.xy(aperture.start),aperture.bottom)
        add_prism(model,opening,aperture.cut,anchor,aperture.top-aperture.bottom,body)
        feature.add_feature(model,feature=opening,element=target)
        if aperture.kind == 'Passage':
            add_provenance(model, opening, {'Method': 'Point cloud gap', 'NeedsReview': True})
            continue
        element=root.create_entity(model,ifc_class='Ifc'+aperture.kind,name=name)
        panel_depth=min(.048,host.thickness*.62)
        bisector=(aperture.start+aperture.end)/2
        panel=host.strip(aperture.start+.006,aperture.end-.006,host.line-panel_depth/2,host.line+panel_depth/2)
        panel=panel.intersection(host.footprint)
        add_prism(model,element,panel,(*host.xy(bisector),aperture.bottom+.004),aperture.top-aperture.bottom-.008,body)
        element.OverallWidth=aperture.end-aperture.start
        element.OverallHeight=aperture.top-aperture.bottom
        add_provenance(model,element,{'SourcePredictions':name})
        spatial.assign_container(model,products=[element],relating_structure=floor)
        feature.add_filling(model,opening=opening,element=element)
    return model

def shape_volume(settings, item):
    shape=geom.create_shape(settings,item)
    mesh=shape.geometry
    vertices=np.asarray(mesh.verts,dtype=float).reshape((-1,3))
    faces=np.asarray(mesh.faces,dtype=int).reshape((-1,3))
    assert len(faces)>0, item
    a,b,c=(vertices[faces[:,i]] for i in range(3))
    return abs(np.einsum('ij,ij->i',a,np.cross(b,c)).sum()/6)

def verify(path,walls,apertures):
    model=ifc.open(str(path))
    logger=validate.json_logger()
    validate.validate(model,logger)
    assert not logger.statements, logger.statements[:4]
    assert len(model.by_type('IfcOpeningElement'))==len(apertures)
    assert len(model.by_type('IfcRelVoidsElement'))==len(apertures)
    assert len(model.by_type('IfcRelFillsElement'))==sum(o.kind != 'Passage' for o in apertures)
    ifc_walls = model.by_type('IfcWall')
    assert len(ifc_walls) == len(walls)
    connections = model.by_type('IfcRelConnectsElements', include_subtypes=False)
    connected_ids = {(link.RelatingElement.id(), link.RelatedElement.id()) for link in connections}
    expected_ids = {(ifc_walls[i].id(), ifc_walls[j].id()) for i, j in wall_contacts(walls)}
    assert connected_ids == expected_ids and len(connections) == len(expected_ids)
    settings=geom.settings()
    no_cuts=geom.settings()
    no_cuts.set('disable-opening-subtractions',True)
    by_wall={}
    for aperture in apertures:
        by_wall.setdefault(aperture.host,[]).append(aperture)
    for i,item in enumerate(ifc_walls):
        gross=shape_volume(no_cuts,item)
        net=shape_volume(settings,item)
        wall = walls[i]
        expected_gross = sum(solid.footprint.area * (solid.top - solid.bottom) for solid in wall.solids)
        expected = sum(wall.opening_volume(o.cut, o.bottom, o.top) for o in by_wall.get(i, []))
        assert gross>1e-6 and net>1e-6, (item.Name,gross,net)
        assert abs(gross - expected_gross) < max(.00001, .0001 * expected_gross), (item.Name, gross, expected_gross)
        assert abs((gross-net)-expected)<max(.0008,.015*expected), (item.Name,gross,net,expected)
    for cls in ('IfcDoor','IfcWindow','IfcSpace','IfcSlab','IfcFurnishingElement'):
        for item in model.by_type(cls):
            assert shape_volume(settings,item)>1e-7, (cls,item.Name)
    return len(connections)


def main():
    parser = argparse.ArgumentParser(description='Rebuild one IFC model from a SpatialLM layout and its point cloud.')
    parser.add_argument('--layout', type=Path, required=True, help='SpatialLM prediction TXT file')
    parser.add_argument('--point_cloud', type=Path, required=True, help='Matching binary PLY point cloud')
    parser.add_argument('--output', type=Path, required=True, help='Output IFC file path')
    parser.add_argument('--infer_passages', action='store_true',
                        help='Cut additional unfilled passages between rooms from scan evidence (review required)')
    args = parser.parse_args()

    for path in (args.layout, args.point_cloud):
        if not path.is_file():
            parser.error(f'Input file not found: {path}')
    if args.output.suffix.lower() != '.ifc':
        parser.error('--output must be an .ifc file path')
    if args.output.exists():
        parser.error(f'Output already exists: {args.output}')

    stem = args.layout.stem
    raw,doors,windows,objects=parse_spatiallm_txt(args.layout)
    normalized,zero=normalize(raw)
    if not normalized:
        parser.error(f'No usable walls in layout: {args.layout}')
    initial=[(wall.strip(wall.start,wall.end,wall.line-.10,wall.line+.10),wall.z,wall.z+wall.height) for wall in normalized]
    xyz=read_cloud(args.point_cloud)
    wall_candidates=fit_walls(normalized,xyz,doors+windows)
    num_pairs=sum(w.paired for w in wall_candidates)
    cloud_fitted=sum(w.depth_source=='Point cloud parallel surfaces' for w in wall_candidates)
    adjusted_ends=joints(wall_candidates)
    junction_solids = [(wall.raw_footprint(), round(wall.z, 6), round(wall.z + wall.height, 6)) for wall in wall_candidates]
    walls,rooms,slab=walls_and_rooms(wall_candidates)
    access=[('Door',d) for d in doors]+[('Window',w) for w in windows]
    apertures,unresolved,adjusted_openings=openings(walls,access,{w.name:w for w in raw})
    passages=infer_passages(walls,rooms,apertures,xyz) if args.infer_passages else []
    new_solids = [(solid.footprint, solid.bottom, solid.top) for w in walls for solid in w.solids]
    junction_volume = sum(p.area * (top - bottom) for p, bottom, top in junction_solids)
    wall_volume = sum(p.area * (top - bottom) for p, bottom, top in new_solids)
    volume_change = wall_volume - (junction_volume - overlap_volume(junction_solids))
    stats={'scene':stem,'raw_walls':len(raw),'zero':len(zero),'walls':len(walls),'paired':num_pairs,
           'point_cloud_fits':cloud_fitted,'default':sum(w.depth_source=='Assumed 160 mm' for w in walls),
           'joints_adjusted':adjusted_ends,'spaces':len(rooms),'space_areas':[round(r.area,1) for r in rooms],
           'slab_area':round(slab.area,1),'slab_parts':len(polygons(slab)),
           'wall_overlap_before_m3':round(overlap_volume(initial),5),'wall_overlap_after_m3':round(overlap_volume(new_solids),7),
           'wall_partition_volume_change_m3':round(volume_change, 7),
           'wall_groups':len(polygons(unary_union([w.footprint for w in walls]))),
           'disconnected_wall_profiles':sum(len(polygons(w.footprint))>1 for w in walls),
           'door':sum(o.kind=='Door' for o in apertures),'window':sum(o.kind=='Window' for o in apertures),
           'passages_for_review':len(passages),
           'duplicates_openings':len(access)-len(apertures)-len(unresolved),'unresolved_openings':unresolved,
           'adjusted_openings':adjusted_openings, 'furnishing':len(objects)}
    assert stats['wall_overlap_after_m3']<1e-5
    assert abs(volume_change) < 1e-5, volume_change
    print(json.dumps(stats,ensure_ascii=True),flush=True)
    all_openings = apertures + passages

    with tempfile.TemporaryDirectory(prefix='spatiallm-ifc-') as directory:
        staged_path = Path(directory) / 'model.ifc'
        build_model(stem,walls,rooms,slab,all_openings,objects).write(str(staged_path))
        links = verify(staged_path,walls,all_openings)
        payload = staged_path.read_bytes()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    try:
        output_file = args.output.open('xb')
    except FileExistsError:
        parser.error(f'Output already exists: {args.output}')
    try:
        with output_file:
            output_file.write(payload)
    except OSError:
        args.output.unlink(missing_ok=True)
        raise
    print(f'{args.output}: geometry and IFC verified, {links} wall links', flush=True)


if __name__ == '__main__':
    main()
