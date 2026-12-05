# Scatterer - paint collections of objects onto surfaces with a circle brush.
# Works as a Blender extension (4.2+), tested on Blender 5.3.
# SPDX-License-Identifier: MIT

bl_info = {
    "name": "Scatterer",
    "author": "Scatterer",
    "version": (1, 6, 0),
    "blender": (4, 2, 0),
    "location": "Add Modifier > Scatterer  |  3D View > Sidebar (N) > Scatterer",
    "description": "Paint a collection of objects onto surfaces with a circle brush",
    "category": "Object",
}

import functools
import math
import os
import random
import re

import bpy
import bpy.utils.previews
import gpu
from bpy.app.handlers import persistent
from bpy.props import (BoolProperty, CollectionProperty, EnumProperty, FloatProperty,
                       IntProperty, PointerProperty, StringProperty)
from bpy_extras import view3d_utils
from gpu_extras.batch import batch_for_shader
from mathutils import Euler, Matrix, Quaternion, Vector, geometry, kdtree
from mathutils.bvhtree import BVHTree

GROUP_NAME = "Scatterer"
GROUP_TAG = "scatterer_version"
GROUP_VERSION = 3
MOD_NAME = "Scatterer"
DATA_COLLECTION = "Scatterer Data"

# Painted area ("coverage"): points on the surface, stored in the target's local space.
# The objects themselves are worked out live by the node tree from these + the settings.
CV_RAD = "cv_rad"      # FLOAT: how far around this point counts as painted (world units)
CV_NRM = "cv_nrm"      # FLOAT_VECTOR: surface direction (the mesh's own orientation, local)
CV_BOTH = "cv_both"    # BOOLEAN: painted with "Paint Hidden Side"
CV_FLIP = "cv_flip"    # BOOLEAN: the surface was inside out where painted
ATTR_BASE = "sc_base"  # FLOAT4X4 on the Models object: each model's own rotation/scale + lift
ATTR_PICK = "sc_pick"  # INT, made in the node tree: which model
ATTR_XF = "sc_xf"      # FLOAT4X4, made in the node tree: final placement
# older versions (read only, for upgrading what was painted before)
OLD_NRM = "sc_nrm"
OLD_MAT = "sc_mat"


# ---------------------------------------------------------------------------
# Modifier input helpers (Blender 5.x API + 4.x fallback)
# ---------------------------------------------------------------------------

def _socket_id(group, name):
    for item in group.interface.items_tree:
        if item.item_type == 'SOCKET' and item.in_out == 'INPUT' and item.name == name:
            return item.identifier
    return None


def mod_input(mod, name):
    """Return (owner, property_path) for a modifier input.
    Blender 5.x: mod.properties.inputs.<id>.value ; Blender 4.x: mod["<id>"]."""
    sid = _socket_id(mod.node_group, name)
    if sid is None:
        return None, None
    props = getattr(mod, "properties", None)
    inputs = getattr(props, "inputs", None) if props is not None else None
    if inputs is not None:
        item = getattr(inputs, sid, None)
        if item is not None:
            return item, "value"
    return mod, f'["{sid}"]'


def mod_get(mod, name):
    owner, path = mod_input(mod, name)
    if owner is None:
        return None
    if path == "value":
        return owner.value
    return owner.get(path[2:-2])


def mod_set(mod, name, value):
    owner, path = mod_input(mod, name)
    if owner is None:
        return
    if path == "value":
        owner.value = value
    else:
        owner[path[2:-2]] = value


# ---------------------------------------------------------------------------
# Geometry Nodes group
# ---------------------------------------------------------------------------

def get_scatter_group():
    for g in bpy.data.node_groups:
        if g.bl_idname == 'GeometryNodeTree' and g.get(GROUP_TAG) == GROUP_VERSION:
            return g
    return build_scatter_group()


def _sock_in(node, name):
    """First visible input socket with this name (some nodes keep hidden twins)."""
    for s in node.inputs:
        if s.name == name and s.enabled:
            return s
    return node.inputs[name]


def _sock_out(node, name):
    for s in node.outputs:
        if s.name == name and s.enabled:
            return s
    return node.outputs[name]


def build_scatter_group():
    g = bpy.data.node_groups.new(GROUP_NAME, 'GeometryNodeTree')
    g[GROUP_TAG] = GROUP_VERSION
    try:
        g.is_modifier = True
    except Exception:
        pass

    iface = g.interface

    def sock(name, stype, default=None, mn=None, mx=None, subtype=None, desc="", hidden=False):
        s = iface.new_socket(name, in_out='INPUT', socket_type=stype)
        if default is not None:
            s.default_value = default
        if mn is not None:
            s.min_value = mn
        if mx is not None:
            s.max_value = mx
        if subtype:
            try:
                s.subtype = subtype
            except Exception:
                pass
        s.description = desc
        if hidden:
            try:
                s.hide_in_modifier = True
            except Exception:
                pass
        return s

    F = 'NodeSocketFloat'
    sock("Geometry", 'NodeSocketGeometry')
    sock("Collection", 'NodeSocketCollection', desc="Collection of models to scatter")
    sock("Density", F, 4.0, 0.0, 100000.0, desc="Objects per square meter")
    sock("Spacing", F, 0.2, 0.0, subtype='DISTANCE', desc="Smallest gap between two objects")
    sock("Seed", 'NodeSocketInt', 0, desc="Change for a different random layout")
    sock("Align to Surface", 'NodeSocketBool', True, desc="Tilt objects to follow the surface")
    sock("Random Rotation", F, 1.0, 0.0, 1.0, 'FACTOR', "Random spin around the up axis")
    sock("Random Tilt", F, 0.0, 0.0, math.radians(90), 'ANGLE', "Random lean away from straight up")
    sock("Scale", F, 1.0, 0.0, desc="Overall size of all objects")
    sock("Scale Random", F, 0.3, 0.0, 1.0, 'FACTOR', "Random overall size")
    sock("Width", F, 1.0, 0.0, desc="Size in X and Y")
    sock("Width Random", F, 0.0, 0.0, 1.0, 'FACTOR', "Random size in X and Y")
    sock("Height", F, 1.0, 0.0, desc="Size in Z (height)")
    sock("Height Random", F, 0.0, 0.0, 1.0, 'FACTOR', "Random height")
    sock("Z Offset", F, 0.0, subtype='DISTANCE', desc="Move objects up (+) or sink them in (-)")
    sock("Paint", 'NodeSocketObject', desc="Painted area (managed by Scatterer)", hidden=True)
    sock("Models", 'NodeSocketObject', desc="Model info (managed by Scatterer)", hidden=True)
    iface.new_socket("Geometry", in_out='OUTPUT', socket_type='NodeSocketGeometry')

    N, L = g.nodes, g.links
    col = [0]

    def nd(t, **props):
        n = N.new(t)
        col[0] += 1
        n.location = ((col[0] % 12) * 220 - 1400, -(col[0] // 12) * 260)
        for k, v in props.items():
            setattr(n, k, v)
        return n

    def ln(a, b):
        L.new(a, b)

    def val(sock, v):
        if isinstance(v, bpy.types.NodeSocket):
            ln(v, sock)
        elif v is not None:
            sock.default_value = v

    gin = nd('NodeGroupInput')
    gout = nd('NodeGroupOutput')
    I = lambda name: gin.outputs[name]

    def fmath(op, a, b=None):
        n = nd('ShaderNodeMath', operation=op)
        val(n.inputs[0], a)
        if b is not None:
            val(n.inputs[1], b)
        return n.outputs[0]

    def vmath(op, a, b=None):
        n = nd('ShaderNodeVectorMath', operation=op)
        val(n.inputs[0], a)
        if b is not None:
            val(n.inputs[1], b)
        return _sock_out(n, "Value" if op in {'DOT_PRODUCT', 'DISTANCE', 'LENGTH'} else "Vector")

    def compare(op, a, b):
        n = nd('FunctionNodeCompare', data_type='FLOAT', operation=op)
        val(_sock_in(n, "A"), a)
        val(_sock_in(n, "B"), b)
        return n.outputs["Result"]

    def boolean(op, a, b=None):
        n = nd('FunctionNodeBooleanMath', operation=op)
        val(n.inputs[0], a)
        if b is not None:
            val(n.inputs[1], b)
        return n.outputs[0]

    def seed(offset):
        n = nd('FunctionNodeIntegerMath', operation='ADD')
        ln(I("Seed"), n.inputs[0])
        n.inputs[1].default_value = offset
        return n.outputs[0]

    def rand(dtype, mn, mx, offset):
        n = nd('FunctionNodeRandomValue', data_type=dtype)
        val(_sock_in(n, "Min"), mn)
        val(_sock_in(n, "Max"), mx)
        ln(seed(offset), _sock_in(n, "Seed"))
        return _sock_out(n, "Value")

    def named(name, dtype):
        n = nd('GeometryNodeInputNamedAttribute', data_type=dtype)
        n.inputs["Name"].default_value = name
        return _sock_out(n, "Attribute")

    def obj_geo(obj_socket):
        n = nd('GeometryNodeObjectInfo', transform_space='ORIGINAL')
        ln(obj_socket, n.inputs["Object"])
        return n

    def xform(geo, matrix):
        n = nd('GeometryNodeTransform')
        mode = n.inputs.get("Mode")
        if mode is not None:
            for v in ("Matrix", "MATRIX"):
                try:
                    mode.default_value = v
                    break
                except Exception:
                    pass
        ln(geo, n.inputs["Geometry"])
        ln(matrix, n.inputs["Transform"])
        return n.outputs["Geometry"]

    def sample(geo, dtype, value, index):
        n = nd('GeometryNodeSampleIndex', data_type=dtype, domain='POINT')
        ln(geo, n.inputs["Geometry"])
        val(_sock_in(n, "Value"), value)
        ln(index, n.inputs["Index"])
        return _sock_out(n, "Value")

    def switch(itype, cond, if_true):
        n = nd('GeometryNodeSwitch', input_type=itype)
        ln(cond, n.inputs["Switch"])
        ln(if_true, _sock_in(n, "True"))
        return _sock_out(n, "Output")

    def axis_angle(axis, angle):
        n = nd('FunctionNodeAxisAngleToRotation')
        val(n.inputs["Axis"], axis)
        val(n.inputs["Angle"], angle)
        return n.outputs[0]

    def rotate_local(rot, by):
        n = nd('FunctionNodeRotateRotation', rotation_space='LOCAL')
        ln(rot, n.inputs["Rotation"])
        ln(by, n.inputs["Rotate By"])
        return n.outputs[0]

    def xyz(x, y, z):
        n = nd('ShaderNodeCombineXYZ')
        for i, v in enumerate((x, y, z)):
            val(n.inputs[i], v)
        return n.outputs[0]

    def transform(translation=None, rotation=None, scale=None):
        n = nd('FunctionNodeCombineTransform')
        val(n.inputs["Translation"], translation)
        val(n.inputs["Rotation"], rotation)
        val(n.inputs["Scale"], scale)
        return n.outputs[0]

    def matmul(a, b):
        n = nd('FunctionNodeMatrixMultiply')
        ln(a, n.inputs[0])
        ln(b, n.inputs[1])
        return n.outputs[0]

    # --- work in world space so density/spacing are real meters, whatever the object's scale
    self_info = obj_geo(nd('GeometryNodeSelfObject').outputs[0])
    M = self_info.outputs["Transform"]
    inv = nd('FunctionNodeInvertMatrix')
    ln(M, inv.inputs["Matrix"])
    Minv = inv.outputs["Matrix"]

    dist = nd('GeometryNodeDistributePointsOnFaces', distribute_method='POISSON')
    ln(xform(I("Geometry"), M), dist.inputs["Mesh"])
    ln(I("Spacing"), dist.inputs["Distance Min"])
    ln(I("Density"), dist.inputs["Density Max"])
    ln(I("Seed"), dist.inputs["Seed"])
    points, f_normal, f_rot = dist.outputs["Points"], dist.outputs["Normal"], dist.outputs["Rotation"]

    # --- painted area: keep only points close to a painted spot (on the painted side)
    cov = xform(obj_geo(I("Paint")).outputs["Geometry"], M)
    pos = nd('GeometryNodeInputPosition').outputs[0]
    near = nd('GeometryNodeSampleNearest', domain='POINT')
    ln(cov, near.inputs["Geometry"])
    ln(pos, near.inputs["Sample Position"])
    idx = near.outputs["Index"]
    c_rad = sample(cov, 'FLOAT', named(CV_RAD, 'FLOAT'), idx)
    c_pos = sample(cov, 'FLOAT_VECTOR', pos, idx)
    tdir = nd('FunctionNodeTransformDirection')
    ln(named(CV_NRM, 'FLOAT_VECTOR'), tdir.inputs["Direction"])
    ln(M, tdir.inputs["Transform"])
    c_nrm = sample(cov, 'FLOAT_VECTOR', vmath('NORMALIZE', tdir.outputs[0]), idx)
    c_both = sample(cov, 'BOOLEAN', named(CV_BOTH, 'BOOLEAN'), idx)
    c_flip = sample(cov, 'BOOLEAN', named(CV_FLIP, 'BOOLEAN'), idx)
    inside = compare('LESS_EQUAL', vmath('DISTANCE', pos, c_pos), c_rad)
    facing = compare('GREATER_EQUAL', vmath('DOT_PRODUCT', f_normal, c_nrm), FACING_LIMIT)
    keep = boolean('AND', inside, boolean('OR', facing, c_both))

    # --- rotation: follow surface, fix inside-out surfaces, random tilt, random spin
    rot = switch('ROTATION', I("Align to Surface"), f_rot)
    rot = rotate_local(rot, switch('ROTATION', c_flip, axis_angle((1.0, 0.0, 0.0), math_pi)))
    tilt_axis = rand('FLOAT_VECTOR', (-1.0, -1.0, 0.0), (1.0, 1.0, 0.0), 11)
    rot = rotate_local(rot, axis_angle(tilt_axis, fmath('MULTIPLY', rand('FLOAT', 0.0, 1.0, 12), I("Random Tilt"))))
    spin = fmath('MULTIPLY', fmath('MULTIPLY', rand('FLOAT', 0.0, 1.0, 13), I("Random Rotation")), math_pi * 2)
    rot = rotate_local(rot, axis_angle((0.0, 0.0, 1.0), spin))

    # --- which model, and that model's own rotation/scale + lift onto the surface
    models = obj_geo(I("Models")).outputs["Geometry"]
    count = nd('GeometryNodeAttributeDomainSize', component='MESH')
    ln(models, count.inputs["Geometry"])
    pick = nd('FunctionNodeIntegerMath')
    for op in ('FLOORED_MODULO', 'MODULO'):
        try:
            pick.operation = op
            break
        except Exception:
            pass
    ln(rand('INT', 0, 1000000, 14), pick.inputs[0])
    ln(count.outputs["Point Count"], pick.inputs[1])
    pick = pick.outputs[0]
    base = sample(models, 'FLOAT4X4', named(ATTR_BASE, 'FLOAT4X4'), pick)

    # --- size: overall * width/height, each with its own randomness
    def sized(base_in, amount_in, offset):
        m = fmath('MULTIPLY', rand('FLOAT', -1.0, 1.0, offset), amount_in)
        return fmath('MULTIPLY', fmath('ADD', m, 1.0), base_in)
    overall = sized(I("Scale"), I("Scale Random"), 15)
    sxy = fmath('MAXIMUM', fmath('MULTIPLY', overall, sized(I("Width"), I("Width Random"), 16)), 0.0)
    sz = fmath('MAXIMUM', fmath('MULTIPLY', overall, sized(I("Height"), I("Height Random"), 17)), 0.0)

    xf = transform(translation=pos, rotation=rot)
    xf = matmul(xf, transform(translation=xyz(0.0, 0.0, I("Z Offset"))))
    xf = matmul(xf, transform(scale=xyz(sxy, sxy, sz)))
    xf = matmul(xf, base)

    # values are worked out on all points first, so painting more area never
    # changes the objects you already have
    st = nd('GeometryNodeStoreNamedAttribute', data_type='INT', domain='POINT')
    ln(points, st.inputs["Geometry"])
    st.inputs["Name"].default_value = ATTR_PICK
    ln(pick, _sock_in(st, "Value"))
    st2 = nd('GeometryNodeStoreNamedAttribute', data_type='FLOAT4X4', domain='POINT')
    ln(st.outputs[0], st2.inputs["Geometry"])
    st2.inputs["Name"].default_value = ATTR_XF
    ln(xf, _sock_in(st2, "Value"))
    dele = nd('GeometryNodeDeleteGeometry', domain='POINT')
    ln(st2.outputs[0], dele.inputs["Geometry"])
    ln(boolean('NOT', keep), dele.inputs["Selection"])

    coll_info = nd('GeometryNodeCollectionInfo', transform_space='ORIGINAL')
    ln(I("Collection"), coll_info.inputs["Collection"])
    coll_info.inputs["Separate Children"].default_value = True
    coll_info.inputs["Reset Children"].default_value = True
    iop = nd('GeometryNodeInstanceOnPoints')
    ln(dele.outputs[0], iop.inputs["Points"])
    ln(coll_info.outputs[0], iop.inputs["Instance"])
    iop.inputs["Pick Instance"].default_value = True
    ln(named(ATTR_PICK, 'INT'), iop.inputs["Instance Index"])
    sit = nd('GeometryNodeSetInstanceTransform')
    ln(iop.outputs["Instances"], sit.inputs["Instances"])
    ln(named(ATTR_XF, 'FLOAT4X4'), sit.inputs["Transform"])

    join = nd('GeometryNodeJoinGeometry')
    ln(I("Geometry"), join.inputs["Geometry"])
    ln(xform(sit.outputs["Instances"], Minv), join.inputs["Geometry"])
    ln(join.outputs["Geometry"], gout.inputs["Geometry"])
    return g


math_pi = math.pi
FACING_LIMIT = -0.3   # how far around the side the brush wraps (dot with brush direction)


def is_scatter_mod(mod):
    return (mod.type == 'NODES' and mod.node_group is not None
            and mod.node_group.get(GROUP_TAG) is not None)


def find_scatter_mod(obj):
    if obj is None:
        return None
    mod = getattr(obj.modifiers, "active", None)
    if mod is not None and is_scatter_mod(mod):
        return mod
    for mod in obj.modifiers:
        if is_scatter_mod(mod):
            return mod
    return None


def get_data_collection(scene):
    coll = bpy.data.collections.get(DATA_COLLECTION)
    if coll is None:
        coll = bpy.data.collections.new(DATA_COLLECTION)
        coll.hide_render = True
        coll.hide_select = True
    if coll.name not in scene.collection.children:
        scene.collection.children.link(coll)
    coll.hide_viewport = True
    return coll


def _hidden_mesh_object(context, name):
    me = bpy.data.meshes.new(name)
    ob = bpy.data.objects.new(name, me)
    ob.hide_render = True
    ob.hide_select = True
    get_data_collection(context.scene).objects.link(ob)
    return ob


def ensure_paint_object(context, target, mod):
    ob = mod_get(mod, "Paint")
    if ob is None or ob.type != 'MESH':
        ob = _hidden_mesh_object(context, target.name + "_ScatterPaint")
        mod_set(mod, "Paint", ob)
    return ob


def ensure_models_object(context, target, mod):
    ob = mod_get(mod, "Models")
    if ob is None or ob.type != 'MESH':
        ob = _hidden_mesh_object(context, target.name + "_ScatterModels")
        mod_set(mod, "Models", ob)
    return ob


def _match_count(context, target, mod, wanted):
    """Tune Density so about as many objects show as were painted before."""
    if wanted <= 0:
        return
    try:
        write_models(mod_get(mod, "Models"), mod_get(mod, "Collection"))
        dg = context.evaluated_depsgraph_get()
        for _ in range(3):
            target.update_tag()
            dg.update()
            n = sum(1 for d in dg.object_instances
                    if d.is_instance and d.parent is not None and d.parent.original == target)
            if n == 0 or abs(n - wanted) <= max(2, wanted * 0.05):
                break
            mod_set(mod, "Density", round(mod_get(mod, "Density") * wanted / n, 2))
    except Exception:
        pass


KEEP_ON_UPGRADE = ("Collection", "Scale", "Scale Random", "Width", "Width Random",
                   "Height", "Height Random", "Z Offset")


def upgrade_mod(context, target, mod):
    """Move a Scatterer made by an older version onto the current setup.
    Objects painted before become painted area, so they keep showing."""
    if mod.node_group.get(GROUP_TAG) == GROUP_VERSION:
        return False
    vals = {k: mod_get(mod, k) for k in KEEP_ON_UPGRADE}
    old_pts = mod_get(mod, "Points")
    mod.node_group = get_scatter_group()
    for k, v in vals.items():
        if v is not None:
            mod_set(mod, k, v)
    if old_pts is not None and old_pts.type == 'MESH':
        found = convert_old_points(old_pts)
        mod_set(mod, "Paint", old_pts)
        if found:
            density, gap = found
            mod_set(mod, "Density", density)
            # a smaller spacing so the density slider can still go up from here
            mod_set(mod, "Spacing", round(min(mod_get(mod, "Spacing") or 0.2, gap * 0.4), 3))
            ensure_models_object(context, target, mod)
            _match_count(context, target, mod, len(old_pts.data.vertices))
    ensure_paint_object(context, target, mod)
    ensure_models_object(context, target, mod)
    return True


# ---------------------------------------------------------------------------
# Models in the collection: own rotation/scale and how far to lift them
# ---------------------------------------------------------------------------

def model_bases(coll):
    """One matrix per collection item, in the order Collection Info uses
    (sorted by name). Keeps each model's own rotation/scale and lifts it so
    its lowest point touches the surface."""
    if coll is None:
        return [Matrix.Identity(4)]
    if len(coll.children):
        # Nested collections: no per-model info, keep models as they are.
        return [Matrix.Identity(4)] * max(1, len(coll.children) + len(coll.objects))
    bases = []
    for ob in sorted(coll.objects, key=lambda o: o.name):
        m = ob.matrix_world.copy()
        m.translation = (0.0, 0.0, 0.0)
        try:
            corners = [m @ Vector(c) for c in ob.bound_box]
            bottom = min(c.z for c in corners)
        except Exception:
            bottom = 0.0
        bases.append(Matrix.Translation((0.0, 0.0, -bottom)) @ m)
    return bases or [Matrix.Identity(4)]


def _flat(m):
    return [m[r][c] for c in range(4) for r in range(4)]   # column-major


def _write_attr(me, name, dtype, flat):
    attr = me.attributes.get(name)
    if attr is None or attr.data_type != dtype or attr.domain != 'POINT':
        if attr is not None:
            me.attributes.remove(attr)
        attr = me.attributes.new(name, dtype, 'POINT')
    if len(flat):
        attr.data.foreach_set('vector' if dtype == 'FLOAT_VECTOR' else 'value', flat)


def _read_attr(me, name, width, n, default):
    attr = me.attributes.get(name)
    if attr is None or len(attr.data) != n:
        return [default] * n
    int_type = attr.data_type in {'INT', 'INT8', 'BOOLEAN'}
    flat = [False if attr.data_type == 'BOOLEAN' else (0 if int_type else 0.0)] * (n * width)
    key = 'vector' if attr.data_type == 'FLOAT_VECTOR' else 'value'
    attr.data.foreach_get(key, flat)
    if width == 1:
        return list(flat)
    return [tuple(flat[i * width:(i + 1) * width]) for i in range(n)]


def write_models(models_ob, coll):
    bases = model_bases(coll)
    me = models_ob.data
    me.clear_geometry()
    me.vertices.add(len(bases))
    _write_attr(me, ATTR_BASE, 'FLOAT4X4', [v for b in bases for v in _flat(b)])
    me.update()


class Coverage:
    """The painted area: spots on the surface (target local space)."""
    FIELDS = ("co", "rad", "nrm", "both", "flip")

    def __init__(self, ob):
        self.obj = ob
        me = ob.data
        n = len(me.vertices)
        co = [0.0] * (n * 3)
        me.vertices.foreach_get("co", co)
        self.co = [Vector(co[i * 3:i * 3 + 3]) for i in range(n)]
        self.rad = _read_attr(me, CV_RAD, 1, n, 0.0)
        self.nrm = [Vector(v) for v in _read_attr(me, CV_NRM, 3, n, (0.0, 0.0, 1.0))]
        self.both = [bool(v) for v in _read_attr(me, CV_BOTH, 1, n, False)]
        self.flip = [bool(v) for v in _read_attr(me, CV_FLIP, 1, n, False)]

    def __len__(self):
        return len(self.co)

    def add(self, co, rad, nrm, both, flip):
        self.co.append(co)
        self.rad.append(rad)
        self.nrm.append(nrm)
        self.both.append(both)
        self.flip.append(flip)

    def remove(self, keep_mask):
        for name in self.FIELDS:
            lst = getattr(self, name)
            setattr(self, name, [v for v, k in zip(lst, keep_mask) if k])

    def clear(self):
        for name in self.FIELDS:
            setattr(self, name, [])

    def write(self):
        me = self.obj.data
        me.clear_geometry()
        for a in list(me.attributes):
            if a.name.startswith("sc_") and not a.is_internal:
                try:
                    me.attributes.remove(a)
                except Exception:
                    pass
        me.vertices.add(len(self.co))
        me.vertices.foreach_set("co", [c for v in self.co for c in v])
        _write_attr(me, CV_RAD, 'FLOAT', self.rad)
        _write_attr(me, CV_NRM, 'FLOAT_VECTOR', [c for v in self.nrm for c in v])
        _write_attr(me, CV_BOTH, 'BOOLEAN', self.both)
        _write_attr(me, CV_FLIP, 'BOOLEAN', self.flip)
        me.update()


def convert_old_points(ob):
    """Objects painted by an older version -> painted area around each of them.
    Returns the density they had (objects per square meter), roughly."""
    me = ob.data
    n = len(me.vertices)
    if n == 0 or me.attributes.get(CV_RAD) is not None:
        return None
    co = [0.0] * (n * 3)
    me.vertices.foreach_get("co", co)
    pts = [Vector(co[i * 3:i * 3 + 3]) for i in range(n)]
    nrms = _read_attr(me, OLD_NRM, 3, n, None)
    if nrms[:1] == [None]:
        mats = _read_attr(me, OLD_MAT, 16, n, None)
        nrms = [((m[8], m[9], m[10]) if m else (0.0, 0.0, 1.0)) for m in mats]
    kd = kdtree.KDTree(n)
    for i, p in enumerate(pts):
        kd.insert(p, i)
    kd.balance()
    gaps = []
    for p in pts:
        found = kd.find_n(p, 2)
        gaps.append(found[1][2] if len(found) > 1 else 0.5)
    typical = sorted(gaps)[len(gaps) // 2] or 0.5
    cov = Coverage.__new__(Coverage)
    cov.obj = ob
    cov.co = pts
    cov.rad = [max(min(g * 1.6, typical * 3.0), typical) for g in gaps]
    cov.nrm = [Vector(v).normalized() if Vector(v).length > 1e-9 else Vector((0, 0, 1)) for v in nrms]
    cov.both = [False] * n
    cov.flip = [False] * n
    cov.write()
    return round(1.0 / (typical * typical * 1.4), 2), typical


def refresh_scatter(context, target, mod):
    """Upgrade old setups and re-read the models (size, rotation, how far to lift)."""
    upgrade_mod(context, target, mod)
    ensure_paint_object(context, target, mod)
    write_models(ensure_models_object(context, target, mod), mod_get(mod, "Collection"))
    target.update_tag()


# Keep model info up to date by itself when you add, remove, scale or rotate a model.
_model_sigs = {}
_models_pending = set()


def _models_signature(coll):
    if coll is None:
        return None
    sig = []
    for o in sorted(coll.objects, key=lambda o: o.name):
        m = o.matrix_world
        sig.append((o.name, tuple(round(m[r][c], 5) for r in range(3) for c in range(3)),
                    tuple(round(v, 4) for corner in o.bound_box for v in corner)))
    return tuple(sig)


def _apply_models():
    for obname, modname in list(_models_pending):
        ob = bpy.data.objects.get(obname)
        mod = ob.modifiers.get(modname) if ob else None
        if mod is None or not is_scatter_mod(mod):
            continue
        models = mod_get(mod, "Models")
        if models is not None and models.type == 'MESH':
            write_models(models, mod_get(mod, "Collection"))
    _models_pending.clear()
    return None


@persistent
def _watch_models(scene, _depsgraph):
    try:
        for ob in scene.objects:
            if ob.type != 'MESH' or not ob.modifiers:
                continue
            for mod in ob.modifiers:
                if not is_scatter_mod(mod) or mod.node_group.get(GROUP_TAG) != GROUP_VERSION:
                    continue
                key = (ob.name, mod.name)
                sig = _models_signature(mod_get(mod, "Collection"))
                if _model_sigs.get(key, 0) != sig:
                    _model_sigs[key] = sig
                    _models_pending.add(key)
        if _models_pending and not bpy.app.timers.is_registered(_apply_models):
            bpy.app.timers.register(_apply_models, first_interval=0.05)
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Surface sampling: picks points evenly on the real surface inside the brush,
# so curved shapes (cylinders, spheres, rocks) fill evenly all the way around.
# ---------------------------------------------------------------------------

def _bary(p, a, b, c):
    v0, v1, v2 = b - a, c - a, p - a
    d00, d01, d11 = v0.dot(v0), v0.dot(v1), v1.dot(v1)
    d20, d21 = v2.dot(v0), v2.dot(v1)
    den = d00 * d11 - d01 * d01
    if den == 0:
        return None
    v = (d11 * d20 - d01 * d21) / den
    w = (d00 * d21 - d01 * d20) / den
    return 1.0 - v - w, v, w


class Surface:
    """World-space triangles of the target as it looks in the viewport."""

    def __init__(self, context, target):
        dg = context.evaluated_depsgraph_get()
        ob = target.evaluated_get(dg)
        me = ob.to_mesh()
        try:
            me.calc_loop_triangles()
            mw = target.matrix_world
            nmat = mw.inverted_safe().transposed().to_3x3()
            nv = len(me.vertices)
            co = [0.0] * (nv * 3)
            me.vertices.foreach_get("co", co)
            self.verts = [mw @ Vector(co[i * 3:i * 3 + 3]) for i in range(nv)]
            nt = len(me.loop_triangles)
            tv = [0] * (nt * 3)
            me.loop_triangles.foreach_get("vertices", tv)
            try:
                sn = [0.0] * (nt * 9)
                me.loop_triangles.foreach_get("split_normals", sn)
            except Exception:
                sn = None
        finally:
            ob.to_mesh_clear()

        self.tris = [(tv[i * 3], tv[i * 3 + 1], tv[i * 3 + 2]) for i in range(nt)]
        self.area = []
        self.fnrm = []
        for a, b, c in self.tris:
            va, vb, vc = self.verts[a], self.verts[b], self.verts[c]
            cr = (vb - va).cross(vc - va)
            ln = cr.length
            self.area.append(ln * 0.5)
            self.fnrm.append(cr / ln if ln > 0 else Vector((0, 0, 1)))
        if sn is not None:
            self.snrm = []
            for i in range(nt):
                trio = []
                for k in range(3):
                    v = nmat @ Vector(sn[i * 9 + k * 3:i * 9 + k * 3 + 3])
                    trio.append(v.normalized() if v.length > 0 else self.fnrm[i])
                self.snrm.append(trio)
        else:
            self.snrm = [(f, f, f) for f in self.fnrm]
        self.bvh = BVHTree.FromPolygons(self.verts, self.tris, all_triangles=True)

    def ray_cast(self, origin, direction):
        loc, nor, idx, _d = self.bvh.ray_cast(origin, direction)
        if loc is None:
            return None
        return loc, nor.normalized(), idx

    def gather(self, center, r, brush_n, sign, back_sides):
        """Triangles touching the brush sphere, each with an area to sample from."""
        items = []
        for _loc, _n, idx, _d in self.bvh.find_nearest_range(center, r):
            if idx is None:
                continue
            area = self.area[idx]
            if area <= 0:
                continue
            fn = self.fnrm[idx]
            if not back_sides and (fn * sign).dot(brush_n) < FACING_LIMIT:
                continue
            va = self.verts[self.tris[idx][0]]
            d = (center - va).dot(fn)
            rr2 = r * r - d * d
            if rr2 <= 0:
                continue
            disc = math.pi * rr2
            if area <= disc:
                items.append((idx, area, None))
            else:   # big triangle: sample in the brush disc on its plane instead
                t, b = _circle_basis(fn)
                items.append((idx, disc, (center - fn * d, math.sqrt(rr2), t, b)))
        return items

    def sample(self, items, center, r, k, sign):
        """k tries; returns evenly spread surface points inside the brush."""
        out = []
        if not items:
            return out
        picks = random.choices(items, weights=[it[1] for it in items], k=k)
        r2 = r * r
        for idx, _w, disc in picks:
            ia, ib, ic = self.tris[idx]
            va, vb, vc = self.verts[ia], self.verts[ib], self.verts[ic]
            if disc is None:
                u, v = random.random(), random.random()
                if u + v > 1.0:
                    u, v = 1.0 - u, 1.0 - v
                p = va + (vb - va) * u + (vc - va) * v
                if (p - center).length_squared > r2:
                    continue
                w = (1.0 - u - v, u, v)
            else:
                proj, rr, t, b = disc
                ang = random.random() * 2 * math.pi
                dist = rr * math.sqrt(random.random())
                p = proj + (t * math.cos(ang) + b * math.sin(ang)) * dist
                w = _bary(p, va, vb, vc)
                if w is None or min(w) < -1e-7:
                    continue
            na, nb, nc = self.snrm[idx]
            n = na * w[0] + nb * w[1] + nc * w[2]
            n = n.normalized() if n.length > 1e-9 else self.fnrm[idx]
            out.append((p, n * sign))
        return out

    def total(self, items):
        return sum(it[1] for it in items)


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

class ScattererSettings(bpy.types.PropertyGroup):
    radius: FloatProperty(
        name="Brush Size", description="Radius of the brush circle",
        default=1.0, min=0.01, soft_max=20.0, subtype='DISTANCE', unit='LENGTH')
    back_sides: BoolProperty(
        name="Paint Hidden Side",
        description="Also paint the far side of thin objects inside the brush "
                    "(off: only the side you are looking at, wrapping around the edges)",
        default=False)
    tab: EnumProperty(
        name="Tab",
        items=[('PAINT', "Paint", "Paint objects onto the surface", 'BRUSH_DATA', 0),
               ('STORAGE', "Storage", "Your saved models, available in every project", 'PACKAGE', 1)],
        default='PAINT')

class ScattererStorageItem(bpy.types.PropertyGroup):
    checked: BoolProperty(name="Use", description="Pick this model to add to the Scatterer",
                          default=False)


# ---------------------------------------------------------------------------
# Storage: models saved outside your .blend files, so every project can use them
# ---------------------------------------------------------------------------

STORAGE_TAG = "scatterer_storage"
STORAGE_COPY_TAG = "scatterer_storage_copy"   # set only on copies brought in from Storage
MODELS_COLLECTION = "Scatter Models"


def storage_dir(create=True):
    return bpy.utils.user_resource('DATAFILES', path="scatterer_storage", create=create)


def storage_path(name):
    return os.path.join(storage_dir(), name + ".blend")


def storage_names():
    d = storage_dir(create=False)
    if not d or not os.path.isdir(d):
        return []
    names = [f[:-6] for f in os.listdir(d) if f.lower().endswith(".blend")]
    return sorted(names, key=str.lower)


def storage_name_for(ob):
    return ob.get(STORAGE_TAG) or bpy.path.clean_name(ob.name)


def storage_refresh_list(wm=None):
    wm = wm or bpy.context.window_manager
    if wm is None:
        return
    checked = {it.name for it in wm.scatterer_storage if it.checked}
    wm.scatterer_storage.clear()
    for n in storage_names():
        it = wm.scatterer_storage.add()
        it.name = n
        it.checked = n in checked


def storage_save(ob):
    name = storage_name_for(ob)
    ob[STORAGE_TAG] = name
    path = storage_path(name)
    existed = os.path.isfile(path)
    bpy.data.libraries.write(path, {ob}, fake_user=True, path_remap='ABSOLUTE', compress=True)
    try:
        render_thumbnail(ob, thumb_path(name))
    except Exception as ex:
        print("Scatterer: could not make a picture for", name, ex)
    return name, existed


def storage_delete(name):
    path = storage_path(name)
    found = os.path.isfile(path)
    for p in (path, thumb_path(name)):
        if os.path.isfile(p):
            os.remove(p)
    return found


# ---------------------------------------------------------------------------
# Thumbnails: a small picture of each stored model
# ---------------------------------------------------------------------------

THUMB_SIZE = 256
_previews = None


def thumb_path(name):
    return os.path.join(storage_dir(), name + ".png")


def thumb_icon(name):
    """Icon id of a stored model's picture (0 if there is none)."""
    if _previews is None:
        return 0
    p = thumb_path(name)
    if not os.path.isfile(p):
        return 0
    key = f"{name}|{os.path.getmtime(p)}"
    if key not in _previews:
        _previews.load(key, p, 'IMAGE')
    return _previews[key].icon_id


def _material_color(mat):
    if mat is None:
        return (0.8, 0.8, 0.8)
    try:
        if mat.node_tree:
            for node in mat.node_tree.nodes:
                if node.type == 'BSDF_PRINCIPLED':
                    inp = node.inputs.get("Base Color")
                    if inp is not None and not inp.is_linked:
                        return tuple(inp.default_value[:3])
    except Exception:
        pass
    return tuple(mat.diffuse_color[:3])


def render_thumbnail(ob, path):
    """Draw the object from a 3/4 view into a PNG with a see-through background."""
    import numpy as np
    if bpy.app.background:
        gpu.init()
    dg = bpy.context.evaluated_depsgraph_get()
    ob_eval = ob.evaluated_get(dg)
    me = ob_eval.to_mesh()
    if me is None:
        return False
    try:
        me.calc_loop_triangles()
        m3 = ob.matrix_world.to_3x3()
        nm = m3.inverted_safe().transposed()
        nv = len(me.vertices)
        nt = len(me.loop_triangles)
        if nv == 0 or nt == 0:
            return False
        co = np.empty(nv * 3, dtype=np.float32)
        me.vertices.foreach_get("co", co)
        tv = np.empty(nt * 3, dtype=np.int32)
        me.loop_triangles.foreach_get("vertices", tv)
        sn = np.empty(nt * 9, dtype=np.float32)
        me.loop_triangles.foreach_get("split_normals", sn)
        mi = np.empty(nt, dtype=np.int32)
        me.loop_triangles.foreach_get("material_index", mi)
        mats = [_material_color(s.material) for s in ob.material_slots] or [(0.8, 0.8, 0.8)]
    finally:
        ob_eval.to_mesh_clear()

    M = np.array(m3, dtype=np.float32)
    N = np.array(nm, dtype=np.float32)
    verts = co.reshape(-1, 3) @ M.T
    pos = verts[tv]                                   # (nt*3, 3)
    nrm = sn.reshape(-1, 3) @ N.T
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-9)
    lo, hi = verts.min(axis=0), verts.max(axis=0)
    center = (lo + hi) * 0.5
    pos = pos - center
    radius = float(np.linalg.norm(pos, axis=1).max()) or 1.0

    view_dir = Vector((1.0, -1.25, 0.85)).normalized()       # from object towards camera
    light = (view_dir + Vector((-0.4, 0.2, 0.9))).normalized()
    shade = 0.32 + 0.68 * np.clip(nrm @ np.array(light, dtype=np.float32), 0.0, 1.0)
    base = np.array(mats, dtype=np.float32)[np.clip(np.repeat(mi, 3), 0, len(mats) - 1)]
    rgb = np.clip(base * shade[:, None], 0.0, 1.0) ** (1.0 / 2.2)   # to screen colors
    col = np.hstack([rgb, np.ones((len(rgb), 1), dtype=np.float32)])

    dist = radius * 4.0
    eye = view_dir * dist
    cam = Matrix.Translation(eye) @ (-view_dir).to_track_quat('-Z', 'Y').to_matrix().to_4x4()
    view = cam.inverted()
    r = radius * 1.08
    near, far = 0.001, dist * 2.0
    proj = Matrix(((1 / r, 0, 0, 0), (0, 1 / r, 0, 0),
                   (0, 0, -2 / (far - near), -(far + near) / (far - near)), (0, 0, 0, 1)))

    size = THUMB_SIZE
    off = gpu.types.GPUOffScreen(size, size)
    try:
        with off.bind():
            fb = gpu.state.active_framebuffer_get()
            fb.clear(color=(0.0, 0.0, 0.0, 0.0), depth=1.0)
            gpu.state.depth_test_set('LESS_EQUAL')
            gpu.state.depth_mask_set(True)
            with gpu.matrix.push_pop():
                gpu.matrix.load_matrix(view)
                with gpu.matrix.push_pop_projection():
                    gpu.matrix.load_projection_matrix(proj)
                    shader = gpu.shader.from_builtin('SMOOTH_COLOR')
                    batch = batch_for_shader(shader, 'TRIS', {
                        "pos": np.ascontiguousarray(pos, dtype=np.float32),
                        "color": np.ascontiguousarray(col, dtype=np.float32)})
                    batch.draw(shader)
            buf = fb.read_color(0, 0, size, size, 4, 0, 'UBYTE')
            gpu.state.depth_test_set('NONE')
            gpu.state.depth_mask_set(False)
    finally:
        off.free()

    buf.dimensions = size * size * 4
    px = np.array(buf, dtype=np.float32) / 255.0
    img = bpy.data.images.new("_scatterer_thumb", size, size, alpha=True)
    try:
        try:
            img.colorspace_settings.name = 'Non-Color'   # keep the colors exactly as drawn
        except Exception:
            pass
        img.pixels.foreach_set(px)
        img.filepath_raw = path
        img.file_format = 'PNG'
        img.save()
    finally:
        bpy.data.images.remove(img)
    return True


def make_missing_thumbnails():
    """Pictures for models stored before pictures existed. Loads each one
    for a moment, draws it, then removes everything it loaded."""
    made = 0
    for name in storage_names():
        if os.path.isfile(thumb_path(name)):
            continue
        kinds = ("objects", "meshes", "materials", "images", "node_groups", "curves", "textures")
        before = {k: set(getattr(bpy.data, k)) for k in kinds}
        try:
            with bpy.data.libraries.load(storage_path(name), link=False) as (src, dst):
                dst.objects = list(src.objects)
            loaded = [o for o in dst.objects if o is not None]
            main = [o for o in loaded if o.get(STORAGE_TAG) == name] or loaded[:1]
            if main and render_thumbnail(main[0], thumb_path(name)):
                made += 1
        except Exception as ex:
            print("Scatterer: could not make a picture for", name, ex)
        finally:
            for k in kinds:
                coll = getattr(bpy.data, k)
                new = [i for i in coll if i not in before[k]]
                for i in new:
                    try:
                        coll.remove(i)
                    except Exception:
                        pass
    return made


# ---------------------------------------------------------------------------
# Updates: new versions are dropped into the updates folder; one click installs
# ---------------------------------------------------------------------------

def updates_dir(create=True):
    return bpy.utils.user_resource('DATAFILES', path="scatterer_updates", create=create)


def _parse_version(text):
    m = re.search(r"(\d+)\.(\d+)\.(\d+)", text or "")
    return tuple(int(x) for x in m.groups()) if m else None


def current_version():
    try:
        with open(os.path.join(os.path.dirname(__file__), "blender_manifest.toml"), encoding="utf8") as f:
            for line in f:
                if line.startswith("version"):
                    return _parse_version(line) or (0, 0, 0)
    except Exception:
        pass
    return tuple(bl_info["version"]) if "bl_info" in globals() else (0, 0, 0)


def newest_update():
    d = updates_dir(create=False)
    best = None
    if d and os.path.isdir(d):
        for f in os.listdir(d):
            if f.lower().startswith("scatterer") and f.lower().endswith(".zip"):
                v = _parse_version(f)
                if v and (best is None or v > best[0]):
                    best = (v, os.path.join(d, f))
    return best


def _install_update(path):
    try:
        repo = __package__.split(".")[1] if __package__ and __package__.startswith("bl_ext.") else "user_default"
        bpy.ops.extensions.package_install_files(
            filepath=path, repo=repo, enable_on_install=True, overwrite=True)
    except Exception as ex:
        print("Scatterer: update failed:", ex)
    return None


def _ver_text(v):
    return ".".join(str(x) for x in v)


class SCATTERER_OT_update(bpy.types.Operator):
    """Install the newest Scatterer version without restarting Blender"""
    bl_idname = "scatterer.update_addon"
    bl_label = "Update Add-on"

    def execute(self, context):
        cur = current_version()
        new = newest_update()
        if new is None or new[0] <= cur:
            self.report({'INFO'}, f"Scatterer is up to date ({_ver_text(cur)})")
            return {'FINISHED'}
        self.report({'INFO'}, f"Updating Scatterer {_ver_text(cur)} -> {_ver_text(new[0])}")
        bpy.app.timers.register(functools.partial(_install_update, new[1]), first_interval=0.1)
        return {'FINISHED'}


# ---------------------------------------------------------------------------
# Auto-update from GitHub: every push to the repo that changes the add-on
# folder is downloaded and installed by itself (no restart).
# ---------------------------------------------------------------------------

GITHUB_REPO = "mrquirkaura1/scatterer"
GITHUB_BRANCH = "main"
GITHUB_FOLDER = "scatterer"      # the add-on's folder inside the repo
GITHUB_EVERY = 10 * 60           # seconds between checks
SHA_FILE = "build_sha.txt"       # which commit this copy was built from

_gh = {"state": "idle", "msg": "", "zip": None, "sha": None, "ver": None,
       "last": 0.0, "busy": False, "skip": None}
_painting = [False]


def installed_sha():
    try:
        with open(os.path.join(os.path.dirname(__file__), SHA_FILE), encoding="utf8") as f:
            return f.read().strip() or None
    except Exception:
        return None


def _addon_prefs():
    try:
        return bpy.context.preferences.addons[__package__].preferences
    except Exception:
        return None


def auto_update_on():
    p = _addon_prefs()
    return p is None or p.auto_update


def online_allowed():
    return bool(getattr(bpy.app, "online_access", True))


def _gh_get(url, timeout=20):
    import urllib.request
    req = urllib.request.Request(url, headers={
        "User-Agent": "scatterer-blender-addon",
        "Accept": "application/vnd.github+json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def _gh_worker(work_dir, have_sha, have_ver, skip_sha):
    """Runs in a background thread: no bpy calls in here."""
    import io
    import json
    import zipfile
    try:
        data = json.loads(_gh_get(
            f"https://api.github.com/repos/{GITHUB_REPO}/commits"
            f"?path={GITHUB_FOLDER}&sha={GITHUB_BRANCH}&per_page=1"))
        if not data:
            _gh.update(state="error", msg="Add-on folder not found on GitHub")
            return
        sha = data[0]["sha"]
        if sha == have_sha or sha == skip_sha:
            _gh.update(state="ok", msg="Up to date with GitHub", sha=sha)
            return
        raw = _gh_get(f"https://codeload.github.com/{GITHUB_REPO}/zip/{sha}", timeout=60)
        files = {}
        with zipfile.ZipFile(io.BytesIO(raw)) as src:
            for name in src.namelist():
                parts = name.split("/", 2)        # "<repo>-<sha>/scatterer/<file>"
                if len(parts) == 3 and parts[1] == GITHUB_FOLDER and parts[2] and not name.endswith("/"):
                    if "__pycache__" in parts[2]:
                        continue
                    files[parts[2]] = src.read(name)
        manifest = files.get("blender_manifest.toml", b"").decode("utf8", "replace")
        ver = None
        for line in manifest.splitlines():
            if line.startswith("version"):
                ver = _parse_version(line)
                break
        if ver is None or "__init__.py" not in files:
            _gh.update(state="error", msg="GitHub copy is missing files", skip=sha)
            return
        if ver < have_ver:
            # this copy is newer than what is on GitHub (e.g. testing before a push)
            _gh.update(state="ok", msg=f"Newer than GitHub ({_ver_text(ver)})", skip=sha, sha=sha)
            return
        os.makedirs(work_dir, exist_ok=True)
        for old in os.listdir(work_dir):
            if old.endswith(".zip"):
                try:
                    os.remove(os.path.join(work_dir, old))
                except OSError:
                    pass
        path = os.path.join(work_dir, f"scatterer-{_ver_text(ver)}-{sha[:7]}.zip")
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as out:
            for name, blob in files.items():
                out.writestr(name, blob)
            out.writestr(SHA_FILE, sha)
        _gh.update(state="ready", msg=f"Installing {_ver_text(ver)} ({sha[:7]})", zip=path, sha=sha, ver=ver)
    except Exception as ex:
        _gh.update(state="error", msg=f"Could not reach GitHub ({type(ex).__name__})")
    finally:
        _gh["busy"] = False
        _tag_redraw_later[0] = True


_tag_redraw_later = [False]


def gh_check(force=False):
    """Start a check in the background. Returns False if not allowed right now."""
    import threading
    import time
    if _gh["busy"] or not online_allowed() or (not force and not auto_update_on()):
        return False
    _gh.update(busy=True, state="checking", msg="Checking GitHub...", last=time.time())
    work = bpy.utils.user_resource('DATAFILES', path="scatterer_github", create=True)
    threading.Thread(target=_gh_worker, daemon=True,
                     args=(work, installed_sha(), current_version(),
                           None if force else _gh["skip"])).start()
    return True


def _gh_timer():
    import time
    try:
        if _tag_redraw_later[0]:
            _tag_redraw_later[0] = False
            for win in bpy.context.window_manager.windows:
                for area in win.screen.areas:
                    if area.type == 'VIEW_3D':
                        area.tag_redraw()
        if _gh["state"] == "ready" and _gh["zip"] and not _painting[0]:
            path = _gh["zip"]
            _gh.update(state="installing", zip=None)
            print("Scatterer: updating from GitHub:", path)
            bpy.app.timers.register(functools.partial(_install_update, path), first_interval=0.1)
        if auto_update_on() and online_allowed() and time.time() - _gh["last"] > GITHUB_EVERY:
            gh_check()
    except Exception as ex:
        print("Scatterer: GitHub check failed:", ex)
    return 5.0


class SCATTERER_OT_github_check(bpy.types.Operator):
    """Check GitHub for a newer version now and install it"""
    bl_idname = "scatterer.github_check"
    bl_label = "Check GitHub Now"

    def execute(self, context):
        if not online_allowed():
            self.report({'WARNING'}, "Allow Online Access first (button in the Scatterer panel)")
            return {'CANCELLED'}
        if not gh_check(force=True):
            self.report({'INFO'}, "Already checking...")
        if not bpy.app.timers.is_registered(_gh_timer):
            bpy.app.timers.register(_gh_timer, first_interval=1.0, persistent=True)
        return {'FINISHED'}


class SCATTERER_OT_allow_online(bpy.types.Operator):
    """Turn on Blender's "Allow Online Access" (Preferences > System) so Scatterer can update itself from GitHub"""
    bl_idname = "scatterer.allow_online"
    bl_label = "Allow Online Access"

    def execute(self, context):
        context.preferences.system.use_online_access = True
        try:
            if not context.preferences.use_preferences_save:
                bpy.ops.wm.save_userpref()
        except Exception:
            pass
        gh_check(force=True)
        return {'FINISHED'}


class ScattererPreferences(bpy.types.AddonPreferences):
    bl_idname = __package__

    auto_update: BoolProperty(
        name="Auto-update from GitHub",
        description=f"Install new versions pushed to github.com/{GITHUB_REPO} by themselves",
        default=True)

    def draw(self, context):
        draw_github_box(self.layout)


def _find_layer_collection(layer_coll, coll):
    if layer_coll.collection == coll:
        return layer_coll
    for child in layer_coll.children:
        found = _find_layer_collection(child, coll)
        if found is not None:
            return found
    return None


def models_collection(context, mod):
    """The collection the Scatterer paints with; made (and hidden) if there is none."""
    coll = mod_get(mod, "Collection") if mod is not None else None
    if coll is not None:
        return coll
    coll = bpy.data.collections.get(MODELS_COLLECTION)
    if coll is None:
        coll = bpy.data.collections.new(MODELS_COLLECTION)
    if coll.name not in context.scene.collection.children:
        context.scene.collection.children.link(coll)
    lc = _find_layer_collection(context.view_layer.layer_collection, coll)
    if lc is not None:
        lc.exclude = True     # hides the originals; the painted copies still show
    if mod is not None:
        mod_set(mod, "Collection", coll)
    return coll


def storage_import(context, names, coll):
    """Bring stored models into coll. Models already in it are skipped."""
    have = {o.get(STORAGE_TAG) for o in coll.all_objects}
    added = []
    for name in names:
        if name in have:
            continue
        path = storage_path(name)
        if not os.path.isfile(path):
            continue
        with bpy.data.libraries.load(path, link=False) as (src, dst):
            dst.objects = list(src.objects)
        loaded = [o for o in dst.objects if o is not None]
        main = [o for o in loaded if o.get(STORAGE_TAG) == name] or loaded[:1]
        for ob in main:
            mw = ob.matrix_world.copy()
            ob.parent = None
            ob.matrix_world = mw
            ob.location = (0.0, 0.0, 0.0)
            ob[STORAGE_TAG] = name
            ob[STORAGE_COPY_TAG] = True
            coll.objects.link(ob)
            try:
                ob.hide_set(True)   # keep the original out of sight; copies still show
            except Exception:
                pass
            added.append(ob)
    return added


@persistent
def _storage_on_load(_dummy):
    try:
        storage_refresh_list()
    except Exception:
        pass


def _storage_first_refresh():
    try:
        storage_refresh_list()
    except Exception:
        pass
    return None


def _thumbs_at_start():
    """Once after Blender starts: give older stored models a picture."""
    try:
        if any(not os.path.isfile(thumb_path(n)) for n in storage_names()):
            make_missing_thumbnails()
            for window in bpy.context.window_manager.windows:
                for area in window.screen.areas:
                    if area.type == 'VIEW_3D':
                        area.tag_redraw()
    except Exception as ex:
        print("Scatterer: pictures at start failed:", ex)
    return None


# ---------------------------------------------------------------------------
# Operators
# ---------------------------------------------------------------------------

class OBJECT_OT_scatterer_add(bpy.types.Operator):
    """Add a Scatterer modifier to paint objects onto this mesh"""
    bl_idname = "object.scatterer_add"
    bl_label = "Scatterer"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        ob = context.active_object
        return ob is not None and ob.type == 'MESH'

    def execute(self, context):
        target = context.active_object
        mod = target.modifiers.new(MOD_NAME, 'NODES')
        mod.node_group = get_scatter_group()
        refresh_scatter(context, target, mod)
        try:
            target.modifiers.active = mod
        except Exception:
            pass
        self.report({'INFO'}, "Scatterer added: add a model, then press Paint (Sidebar > Scatterer)")
        return {'FINISHED'}


class OBJECT_OT_scatterer_clear(bpy.types.Operator):
    """Remove everything painted on this Scatterer"""
    bl_idname = "object.scatterer_clear"
    bl_label = "Clear All"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return find_scatter_mod(context.active_object) is not None

    def execute(self, context):
        target = context.active_object
        mod = find_scatter_mod(target)
        refresh_scatter(context, target, mod)
        cov = Coverage(ensure_paint_object(context, target, mod))
        cov.clear()
        cov.write()
        target.update_tag()
        return {'FINISHED'}


class OBJECT_OT_scatterer_refresh(bpy.types.Operator):
    """Re-read the models in the collection (after you change, rotate or rescale them)"""
    bl_idname = "object.scatterer_refresh"
    bl_label = "Update Models"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return find_scatter_mod(context.active_object) is not None

    def execute(self, context):
        target = context.active_object
        refresh_scatter(context, target, find_scatter_mod(target))
        return {'FINISHED'}

def _circle_basis(normal):
    up = Vector((0, 0, 1)) if abs(normal.z) < 0.99 else Vector((1, 0, 0))
    t = normal.cross(up).normalized()
    b = normal.cross(t).normalized()
    return t, b


_shader_cache = {}


def _get_shader():
    if "s" not in _shader_cache:
        try:
            _shader_cache["s"] = (gpu.shader.from_builtin('POLYLINE_UNIFORM_COLOR'), True)
        except Exception:
            _shader_cache["s"] = (gpu.shader.from_builtin('UNIFORM_COLOR'), False)
    return _shader_cache["s"]


def draw_brush_cb(op):
    if op.hit is None:
        return
    center, normal = op.hit[0], op.hit[1]
    r = op.settings.radius
    t, b = _circle_basis(normal)
    lift = normal * (r * 0.01)
    seg = 64
    angles = [i * 2 * math.pi / seg for i in range(seg + 1)]
    ring = [center + lift + (t * math.cos(a) + b * math.sin(a)) * r for a in angles]
    sp = min(mod_get(op.mod, "Spacing") or 0.0, r)
    inner = [center + lift + (t * math.cos(a) + b * math.sin(a)) * sp for a in angles]
    erase = op.erasing
    color = (1.0, 0.3, 0.3, 0.95) if erase else (0.35, 1.0, 0.55, 0.95)

    shader, poly = _get_shader()
    gpu.state.blend_set('ALPHA')
    gpu.state.depth_test_set('NONE')
    shader.bind()
    if poly:
        reg = bpy.context.region
        shader.uniform_float("viewportSize", (reg.width, reg.height))
        shader.uniform_float("lineWidth", 2.0)
    shader.uniform_float("color", color)
    batch_for_shader(shader, 'LINE_STRIP', {"pos": ring}).draw(shader)
    if not erase and sp > 0:
        shader.uniform_float("color", (color[0], color[1], color[2], 0.35))
        batch_for_shader(shader, 'LINE_STRIP', {"pos": inner}).draw(shader)
    shader.uniform_float("color", (color[0], color[1], color[2], 0.6))
    batch_for_shader(shader, 'LINES', {"pos": [center, center + normal * r * 0.5]}).draw(shader)
    gpu.state.blend_set('NONE')


NAV_EVENTS = {
    'MIDDLEMOUSE', 'WHEELUPMOUSE', 'WHEELDOWNMOUSE', 'WHEELINMOUSE', 'WHEELOUTMOUSE',
    'TRACKPADPAN', 'TRACKPADZOOM', 'MOUSEROTATE', 'MOUSESMARTZOOM',
    'NUMPAD_0', 'NUMPAD_1', 'NUMPAD_2', 'NUMPAD_3', 'NUMPAD_4', 'NUMPAD_5',
    'NUMPAD_6', 'NUMPAD_7', 'NUMPAD_8', 'NUMPAD_9', 'NUMPAD_PERIOD',
    'NUMPAD_PLUS', 'NUMPAD_MINUS', 'NDOF_MOTION',
}


class OBJECT_OT_scatterer_paint(bpy.types.Operator):
    """Paint where objects go. LMB paint, Ctrl+LMB erase, [ ] or Ctrl+Wheel resize, Esc/RMB to finish"""
    bl_idname = "object.scatterer_paint"
    bl_label = "Paint Scatter"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        ob = context.active_object
        return (ob is not None and ob.mode == 'OBJECT'
                and find_scatter_mod(ob) is not None)

    # -- helpers -----------------------------------------------------------
    def _view_region(self):
        for region in self.area.regions:
            if region.type == 'WINDOW':
                return region
        return None

    def _mouse_in_region(self, event):
        reg = self.region
        x, y = event.mouse_x - reg.x, event.mouse_y - reg.y
        return 0 <= x < reg.width and 0 <= y < reg.height, (x, y)

    def _pick(self, coord):
        """Mouse -> (point, brush direction facing the camera, sign).
        sign flips the mesh's own normals if you are looking at their back."""
        rv3d = self.area.spaces.active.region_3d
        origin = view3d_utils.region_2d_to_origin_3d(self.region, rv3d, coord)
        direction = view3d_utils.region_2d_to_vector_3d(self.region, rv3d, coord)
        res = self.surface.ray_cast(origin, direction)
        if res is None:
            return None
        w, n, idx = res
        if n.dot(direction) > 0:
            n = -n
        sign = 1.0 if self.surface.fnrm[idx].dot(n) >= 0 else -1.0
        return w, n, sign

    def _rebuild_kd(self):
        mw = self.target.matrix_world
        world = [mw @ c for c in self.cov.co]
        self.world_nrm = [(self.nmat @ v).normalized() for v in self.cov.nrm]
        kd = kdtree.KDTree(len(world))
        for i, p in enumerate(world):
            kd.insert(p, i)
        kd.balance()
        self.kd = kd

    # -- painting: marks WHERE objects go; the node tree places them live ----
    def stamp(self, center, normal, sign=1.0):
        s = self.settings
        r = s.radius
        if self.erasing:
            if not self.cov.co:
                return
            drop = set()
            for _co, idx, _d in self.kd.find_range(center, r):
                if s.back_sides or (self.world_nrm[idx] * sign).dot(normal) >= FACING_LIMIT:
                    drop.add(idx)
            if drop:
                self.cov.remove([i not in drop for i in range(len(self.cov.co))])
                self._commit()
            return

        surf = self.surface
        cell = r / 5.0                  # painted spots, about 5 across the brush radius
        spot = cell * 1.15              # each spot covers a little more than its cell
        inner = max(r - spot, r * 0.5)  # so the painted edge lands on the brush circle
        items = surf.gather(center, inner, normal, sign, s.back_sides)
        if not items:
            return
        probe_n = 512
        cands = surf.sample(items, center, inner, probe_n, sign)
        area = surf.total(items) * len(cands) / probe_n
        want = int(area / (cell * cell) * 1.3) + 1
        tries = probe_n
        while len(cands) < want * 3 and tries < 8000:
            cands += surf.sample(items, center, inner, 256, sign)
            tries += 256
        random.shuffle(cands)

        gap = cell * 0.6
        grid = {}

        def key(p):
            return (int(math.floor(p.x / gap)), int(math.floor(p.y / gap)), int(math.floor(p.z / gap)))

        def near_new(p):
            kx, ky, kz = key(p)
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dz in (-1, 0, 1):
                        for q in grid.get((kx + dx, ky + dy, kz + dz), ()):
                            if (p - q).length < gap:
                                return True
            return False

        mw3t = self.target.matrix_world.to_3x3().transposed()
        added = 0
        for p, n_signed in cands:
            if added >= want:
                break
            if self.cov.co:
                _co, _i, dist = self.kd.find(p)
                if dist is not None and dist < gap:
                    continue
            if near_new(p):
                continue
            grid.setdefault(key(p), []).append(p)
            raw = n_signed * sign          # the mesh's own surface direction
            self.cov.add(self.mwi @ p, spot, (mw3t @ raw).normalized(), s.back_sides, sign < 0)
            added += 1
        if added:
            self._commit()

    def _commit(self):
        self.cov.write()
        self.target.update_tag()
        self._rebuild_kd()

    def _status(self):
        s = self.settings
        dens = mod_get(self.mod, "Density") or 0.0
        txt = ("Scatterer  |  LMB paint   Ctrl+LMB erase   [ ] / Ctrl+Wheel size   "
               "Shift+Wheel density   Esc / RMB finish     "
               f"Size {s.radius:.2f}   Density {dens:.1f}/m²")
        self.area.header_text_set(txt)

    # -- modal -------------------------------------------------------------
    def invoke(self, context, event):
        area = context.area
        if area is None or area.type != 'VIEW_3D':
            self.report({'WARNING'}, "Run Paint from a 3D Viewport")
            return {'CANCELLED'}
        self.area = area
        self.region = self._view_region()
        if self.region is None:
            return {'CANCELLED'}
        self.target = context.active_object
        self.mod = find_scatter_mod(self.target)
        refresh_scatter(context, self.target, self.mod)
        coll = mod_get(self.mod, "Collection")
        if coll is None or not len(coll.all_objects):
            self.report({'WARNING'}, "Add a model first (Models to paint > Add Model from Storage)")
            return {'CANCELLED'}
        self.settings = context.scene.scatterer
        self.cov = Coverage(ensure_paint_object(context, self.target, self.mod))
        mw = self.target.matrix_world
        self.mwi = mw.inverted_safe()
        self.nmat = self.mwi.transposed().to_3x3()
        self.surface = Surface(context, self.target)
        if not self.surface.tris:
            self.report({'WARNING'}, "This object has no faces to paint on")
            return {'CANCELLED'}
        self._rebuild_kd()
        self.hit = None
        self.erasing = False
        self.painting = False
        self.last_stamp = None
        self._handle = bpy.types.SpaceView3D.draw_handler_add(
            draw_brush_cb, (self,), 'WINDOW', 'POST_VIEW')
        context.window.cursor_modal_set('PAINT_BRUSH')
        context.window_manager.modal_handler_add(self)
        _painting[0] = True
        self._status()
        return {'RUNNING_MODAL'}

    def finish(self, context):
        _painting[0] = False
        try:
            bpy.types.SpaceView3D.draw_handler_remove(self._handle, 'WINDOW')
        except Exception:
            pass
        try:
            context.window.cursor_modal_restore()
        except Exception:
            pass
        self.area.header_text_set(None)
        self.area.tag_redraw()

    def _try_stamp(self):
        if self.hit is None:
            return
        c, n, sign = self.hit
        step = max(self.settings.radius * 0.3, 1e-4)
        if self.last_stamp is None or (c - self.last_stamp).length >= step:
            self.stamp(c, n, sign)
            self.last_stamp = c

    def modal(self, context, event):
        try:
            return self._modal(context, event)
        except Exception as ex:
            self.finish(context)
            self.report({'ERROR'}, f"Scatterer stopped: {ex}")
            return {'CANCELLED'}

    def _modal(self, context, event):
        s = self.settings
        self.area.tag_redraw()
        self.erasing = event.ctrl

        inside, coord = self._mouse_in_region(event)
        if event.type == 'ESC' or (event.type == 'RIGHTMOUSE' and event.value == 'PRESS' and inside) \
                or (event.type in {'RET', 'NUMPAD_ENTER'} and event.value == 'PRESS'):
            self.finish(context)
            return {'FINISHED'}

        self.hit = self._pick(coord) if inside else None

        # Let the user use the sidebar / other editors while painting.
        if not inside and not self.painting:
            return {'PASS_THROUGH'}

        if event.type in {'LEFT_BRACKET', 'RIGHT_BRACKET'} and event.value == 'PRESS':
            s.radius = s.radius / 1.15 if event.type == 'LEFT_BRACKET' else s.radius * 1.15
            self._status()
            return {'RUNNING_MODAL'}

        if event.type in {'WHEELUPMOUSE', 'WHEELDOWNMOUSE'} and (event.ctrl or event.shift):
            up = event.type == 'WHEELUPMOUSE'
            if event.ctrl:
                s.radius = s.radius * 1.1 if up else s.radius / 1.1
            else:
                d = mod_get(self.mod, "Density") or 1.0
                mod_set(self.mod, "Density", d * 1.15 if up else d / 1.15)
                self.target.update_tag()
            self._status()
            return {'RUNNING_MODAL'}

        if event.type in NAV_EVENTS or (event.type == 'LEFTMOUSE' and event.alt):
            return {'PASS_THROUGH'}

        if event.type == 'LEFTMOUSE':
            if event.value == 'PRESS':
                self.painting = True
                self.last_stamp = None
                self._try_stamp()
                self._status()
            elif event.value == 'RELEASE':
                self.painting = False
            return {'RUNNING_MODAL'}

        if event.type in {'MOUSEMOVE', 'INBETWEEN_MOUSEMOVE'}:
            if self.painting:
                self._try_stamp()
            return {'RUNNING_MODAL'}

        return {'RUNNING_MODAL'}


# ---------------------------------------------------------------------------
# Storage operators
# ---------------------------------------------------------------------------

STORABLE = {'MESH', 'CURVE', 'SURFACE', 'META', 'FONT', 'CURVES', 'POINTCLOUD', 'VOLUME', 'EMPTY'}


class SCATTERER_OT_storage_add(bpy.types.Operator):
    """Save the selected objects into Scatterer Storage, so every project can use them"""
    bl_idname = "scatterer.storage_add"
    bl_label = "Put in Storage"
    bl_options = {'REGISTER'}

    @classmethod
    def poll(cls, context):
        return any(o.type in STORABLE for o in context.selected_objects)

    def execute(self, context):
        saved, updated = [], []
        for ob in context.selected_objects:
            if ob.type not in STORABLE:
                continue
            name, existed = storage_save(ob)
            (updated if existed else saved).append(name)
        storage_refresh_list(context.window_manager)
        msg = []
        if saved:
            msg.append("Stored: " + ", ".join(saved))
        if updated:
            msg.append("Updated: " + ", ".join(updated))
        self.report({'INFO'}, "  ".join(msg) or "Nothing to store")
        return {'FINISHED'}


class SCATTERER_OT_storage_remove(bpy.types.Operator):
    """Delete this model from Scatterer Storage (your scenes keep their copies)"""
    bl_idname = "scatterer.storage_remove"
    bl_label = "Delete from Storage"
    bl_options = {'REGISTER'}

    name: StringProperty(options={'HIDDEN'})

    def invoke(self, context, event):
        if _confirm_has_kwargs():
            return context.window_manager.invoke_confirm(
                self, event, title=f'Delete "{self.name}" from Storage?',
                message="It is removed from Storage for good. Your scenes keep their copies.",
                confirm_text="Delete", icon='WARNING')
        return context.window_manager.invoke_confirm(self, event)

    def execute(self, context):
        ok = storage_delete(self.name)
        storage_refresh_list(context.window_manager)
        self.report({'INFO'} if ok else {'WARNING'},
                    f"Deleted {self.name} from Storage" if ok else f"{self.name} was not in Storage")
        return {'FINISHED'}


def _selected_in_storage(context):
    names = set(storage_names())
    return [storage_name_for(o) for o in context.selected_objects
            if storage_name_for(o) in names]


class SCATTERER_OT_storage_remove_selected(bpy.types.Operator):
    """Delete the selected objects from Scatterer Storage (the objects themselves stay)"""
    bl_idname = "scatterer.storage_remove_selected"
    bl_label = "Delete from Storage"
    bl_options = {'REGISTER'}

    @classmethod
    def poll(cls, context):
        return bool(context.selected_objects)

    def invoke(self, context, event):
        names = _selected_in_storage(context)
        if not names:
            self.report({'WARNING'}, "The selected objects are not in Storage")
            return {'CANCELLED'}
        self._names = names
        if _confirm_has_kwargs():
            return context.window_manager.invoke_confirm(
                self, event, title="Delete from Storage: " + ", ".join(names) + "?",
                message="They are removed from Storage for good. The objects in this scene stay.",
                confirm_text="Delete", icon='WARNING')
        return context.window_manager.invoke_confirm(self, event)

    def execute(self, context):
        names = getattr(self, "_names", None) or _selected_in_storage(context)
        for n in names:
            storage_delete(n)
        storage_refresh_list(context.window_manager)
        self.report({'INFO'}, "Deleted from Storage: " + ", ".join(names))
        return {'FINISHED'}


class SCATTERER_OT_storage_import(bpy.types.Operator):
    """Add stored models to the Scatterer's collection on the selected object"""
    bl_idname = "scatterer.storage_import"
    bl_label = "Add to Scatterer"
    bl_options = {'REGISTER', 'UNDO'}

    name: StringProperty(options={'HIDDEN'},
                         description="One model to add; empty adds every ticked model")

    def execute(self, context):
        wm = context.window_manager
        names = [self.name] if self.name else [it.name for it in wm.scatterer_storage if it.checked]
        if not names:
            self.report({'WARNING'}, "Tick the models you want first")
            return {'CANCELLED'}
        target, problem = scatter_target(context)
        if target is None:
            self.report({'WARNING'}, problem)
            return {'CANCELLED'}
        mod = find_scatter_mod(target)
        upgrade_mod(context, target, mod)
        coll = models_collection(context, mod)
        added = storage_import(context, names, coll)
        refresh_scatter(context, target, mod)
        if self.name == "":
            for it in wm.scatterer_storage:
                it.checked = False
        if added:
            self.report({'INFO'}, f'Added {", ".join(o.name for o in added)} to the Scatterer on "{target.name}"')
        else:
            self.report({'INFO'}, f'Already in the Scatterer on "{target.name}"')
        return {'FINISHED'}


def scatter_target(context):
    """The surface to add models to: the selected one if it has a Scatterer,
    otherwise the only Scatterer surface in the scene."""
    ob = context.active_object
    if ob is not None and find_scatter_mod(ob) is not None:
        return ob, ""
    found = [o for o in context.scene.objects if find_scatter_mod(o) is not None]
    if len(found) == 1:
        return found[0], ""
    if not found:
        return None, "No Scatterer yet: select your surface and Add Modifier > Scatterer first"
    return None, "Several surfaces have a Scatterer: click the one you want, then add again"


class OBJECT_OT_scatterer_remove_model(bpy.types.Operator):
    """Stop painting with this model (it stays in Storage)"""
    bl_idname = "object.scatterer_remove_model"
    bl_label = "Remove Model"
    bl_options = {'REGISTER', 'UNDO'}

    name: StringProperty(options={'HIDDEN'})

    def execute(self, context):
        target = context.active_object
        mod = find_scatter_mod(target)
        coll = mod_get(mod, "Collection") if mod else None
        ob = bpy.data.objects.get(self.name)
        if coll is None or ob is None or ob.name not in coll.objects:
            return {'CANCELLED'}
        coll.objects.unlink(ob)
        if not ob.users_collection:
            if ob.get(STORAGE_COPY_TAG):
                bpy.data.objects.remove(ob)          # it was only a copy from Storage
            else:
                context.scene.collection.objects.link(ob)   # keep your own object in the scene
                try:
                    ob.hide_set(False)
                except Exception:
                    pass
        refresh_scatter(context, target, mod)
        return {'FINISHED'}


class SCATTERER_OT_storage_refresh(bpy.types.Operator):
    """Reload the list of stored models and make any missing pictures"""
    bl_idname = "scatterer.storage_refresh"
    bl_label = "Reload Storage"

    def execute(self, context):
        made = make_missing_thumbnails()
        storage_refresh_list(context.window_manager)
        if made:
            self.report({'INFO'}, f"Made {made} picture(s)")
        return {'FINISHED'}


class SCATTERER_OT_storage_open(bpy.types.Operator):
    """Open the Storage folder"""
    bl_idname = "scatterer.storage_open"
    bl_label = "Open Storage Folder"

    def execute(self, context):
        bpy.ops.wm.path_open(filepath=storage_dir())
        return {'FINISHED'}


def _confirm_has_kwargs():
    try:
        params = bpy.types.WindowManager.bl_rna.functions["invoke_confirm"].parameters
        return "title" in params and "confirm_text" in params
    except Exception:
        return False


class SCATTERER_UL_storage(bpy.types.UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index=0):
        row = layout.row(align=True)
        row.prop(item, "checked", text="")
        row.label(text=item.name, icon='MESH_DATA')
        op = row.operator(SCATTERER_OT_storage_import.bl_idname, text="", icon='IMPORT')
        op.name = item.name
        op = row.operator(SCATTERER_OT_storage_remove.bl_idname, text="", icon='X')
        op.name = item.name


class SCATTERER_MT_storage_pick(bpy.types.Menu):
    bl_label = "Add from Storage"

    def draw(self, context):
        layout = self.layout
        items = context.window_manager.scatterer_storage
        if not len(items):
            layout.label(text="Storage is empty", icon='INFO')
            layout.label(text="Storage tab > Put in Storage")
            return
        for it in items:
            icon_id = thumb_icon(it.name)
            if icon_id:
                op = layout.operator(SCATTERER_OT_storage_import.bl_idname, text=it.name, icon_value=icon_id)
            else:
                op = layout.operator(SCATTERER_OT_storage_import.bl_idname, text=it.name, icon='MESH_DATA')
            op.name = it.name


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------

def _prop(layout, mod, name, text=None):
    owner, path = mod_input(mod, name)
    if owner is not None:
        layout.prop(owner, path, text=text or name)


def draw_storage_ui(layout, context):
    wm = context.window_manager
    row = layout.row()
    row.scale_y = 1.4
    row.operator(SCATTERER_OT_storage_add.bl_idname, text="Put Selected in Storage", icon='PACKAGE')

    if not len(wm.scatterer_storage):
        layout.label(text="Nothing stored yet", icon='INFO')
    else:
        grid = layout.grid_flow(row_major=True, columns=2, even_columns=True,
                                even_rows=True, align=False)
        for it in wm.scatterer_storage:
            cell = grid.box().column(align=True)
            icon_id = thumb_icon(it.name)
            if icon_id:
                cell.template_icon(icon_value=icon_id, scale=5.0)
            else:
                pic = cell.column()
                pic.scale_y = 2.0
                pic.label(text="(no picture)", icon='MESH_DATA')
            cell.prop(it, "checked", text=it.name)
            row = cell.row(align=True)
            row.operator(SCATTERER_OT_storage_import.bl_idname, text="Add", icon='IMPORT').name = it.name
            row.operator(SCATTERER_OT_storage_remove.bl_idname, text="", icon='X').name = it.name

    any_checked = any(it.checked for it in wm.scatterer_storage)
    row = layout.row()
    row.scale_y = 1.3
    row.enabled = any_checked
    row.operator(SCATTERER_OT_storage_import.bl_idname, text="Add Ticked to Scatterer",
                 icon='IMPORT').name = ""
    row = layout.row(align=True)
    row.operator(SCATTERER_OT_storage_refresh.bl_idname, text="Reload", icon='FILE_REFRESH')
    row.operator(SCATTERER_OT_storage_open.bl_idname, text="Folder", icon='FILE_FOLDER')

    col = layout.column(align=True)
    col.scale_y = 0.8
    col.label(text="Stored models work in every project.")
    col.label(text="Tick models > Add Ticked to Scatterer,")
    col.label(text="or Paint tab > Add Model from Storage.")
    col.label(text="Tip: rename an object (F2) before")
    col.label(text="storing so it's easy to find.")
    col.label(text="X deletes from Storage. Reload makes")
    col.label(text="pictures for models without one.")


def draw_footer(layout):
    layout.separator()
    box = layout.box()
    row = box.row(align=True)
    row.label(text=f"Scatterer {_ver_text(current_version())}")
    new = newest_update()
    if new is not None and new[0] > current_version():
        row.alert = True
        row.operator(SCATTERER_OT_update.bl_idname, text=f"Update to {_ver_text(new[0])}",
                     icon='FILE_REFRESH')
    else:
        row.operator(SCATTERER_OT_update.bl_idname, text="Update Add-on", icon='FILE_REFRESH')
    draw_github_box(box)


def draw_github_box(layout):
    col = layout.column(align=True)
    sha = installed_sha()
    p = _addon_prefs()
    row = col.row(align=True)
    if p is not None:
        row.prop(p, "auto_update", text="Auto-update from GitHub")
    else:
        row.label(text="Auto-update from GitHub")
    row.operator(SCATTERER_OT_github_check.bl_idname, text="", icon='URL')
    if not online_allowed():
        r = col.row()
        r.alert = True
        r.label(text="Blender is set to offline", icon='ERROR')
        col.operator(SCATTERER_OT_allow_online.bl_idname, icon='WORLD')
        return
    if p is not None and not p.auto_update:
        col.label(text="Off: use the button to check by hand", icon='INFO')
    icons = {"checking": 'SORTTIME', "ready": 'IMPORT', "installing": 'IMPORT',
             "error": 'ERROR', "ok": 'CHECKMARK'}
    if _gh["msg"]:
        col.label(text=_gh["msg"], icon=icons.get(_gh["state"], 'INFO'))
    if sha:
        col.label(text=f"Installed build: {sha[:7]}", icon='FILE_SCRIPT')


def _scatter_count(context, ob):
    """How many objects the modifier makes right now."""
    try:
        deps = context.evaluated_depsgraph_get()
        ev = ob.evaluated_get(deps)
        n = 0
        for inst in deps.object_instances:
            if inst.is_instance and inst.parent is not None and inst.parent.original == ob:
                n += 1
        return n
    except Exception:
        return None


def draw_scatter_ui(layout, context):
    s = context.scene.scatterer
    row = layout.row(align=True)
    row.prop(s, "tab", expand=True)
    layout.separator()
    if s.tab == 'STORAGE':
        draw_storage_ui(layout, context)
        return

    ob = context.active_object
    if ob is None or ob.type != 'MESH':
        layout.label(text="Select a mesh to paint on", icon='INFO')
        return
    mod = find_scatter_mod(ob)
    if mod is None:
        layout.operator(OBJECT_OT_scatterer_add.bl_idname, text="Add Scatterer Modifier", icon='ADD')
        return
    if mod.node_group.get(GROUP_TAG) != GROUP_VERSION:
        layout.label(text="Painted with an older version", icon='INFO')
        row = layout.row()
        row.scale_y = 1.4
        row.operator(OBJECT_OT_scatterer_refresh.bl_idname,
                     text="Upgrade (keeps your paint)", icon='FILE_REFRESH')
        return

    box = layout.box()
    box.label(text="Models to paint", icon='OUTLINER_COLLECTION')
    coll = mod_get(mod, "Collection")
    models = sorted(coll.objects, key=lambda o: o.name.lower()) if coll is not None else []
    if models:
        col = box.column(align=True)
        for m in models:
            row = col.row(align=True)
            from_storage = bool(m.get(STORAGE_COPY_TAG))
            row.label(text=m.get(STORAGE_TAG) if from_storage else m.name,
                      icon='PACKAGE' if from_storage else 'OBJECT_DATA')
            row.operator(OBJECT_OT_scatterer_remove_model.bl_idname, text="", icon='X').name = m.name
    else:
        box.label(text="No models yet", icon='ERROR')
    row = box.row()
    row.scale_y = 1.3
    row.menu(SCATTERER_MT_storage_pick.__name__, text="Add Model from Storage", icon='PACKAGE')
    owner, path = mod_input(mod, "Collection")
    if owner is not None:
        row = box.row(align=True)
        row.label(text="Collection:")
        if path == "value":
            row.prop(owner, path, text="")
        else:
            row.prop_search(owner, path, bpy.data, "collections", text="")

    box = layout.box()
    box.label(text="Brush", icon='BRUSH_DATA')
    box.prop(s, "radius")
    box.prop(s, "back_sides")

    box = layout.box()
    box.label(text="Scatter  (changes update live)", icon='PARTICLES')
    c = box.column(align=True)
    _prop(c, mod, "Density", "Density (per m²)")
    _prop(c, mod, "Spacing", "Spacing")
    _prop(box, mod, "Seed", "Shuffle (Seed)")
    _prop(box, mod, "Align to Surface", "Align to Surface")
    c = box.column(align=True)
    _prop(c, mod, "Random Rotation", "Random Rotation")
    _prop(c, mod, "Random Tilt", "Random Tilt")

    box = layout.box()
    box.label(text="Size  (changes update live)", icon='FULLSCREEN_ENTER')
    c = box.column(align=True)
    _prop(c, mod, "Scale", "Overall Size")
    _prop(c, mod, "Scale Random", "Overall Random")
    c = box.column(align=True)
    _prop(c, mod, "Width", "Width (X/Y)")
    _prop(c, mod, "Width Random", "Width Random")
    c = box.column(align=True)
    _prop(c, mod, "Height", "Height (Z)")
    _prop(c, mod, "Height Random", "Height Random")
    _prop(box, mod, "Z Offset", "Up / Down")

    count = _scatter_count(context, ob)
    if count is not None:
        layout.label(text=f"Objects: {count}")

    row = layout.row()
    row.scale_y = 1.6
    row.operator(OBJECT_OT_scatterer_paint.bl_idname, text="Paint", icon='BRUSH_DATA')
    row = layout.row(align=True)
    row.operator(OBJECT_OT_scatterer_refresh.bl_idname, icon='FILE_REFRESH')
    row.operator(OBJECT_OT_scatterer_clear.bl_idname, icon='TRASH')
    col = layout.column(align=True)
    col.scale_y = 0.8
    col.label(text="LMB paint  ·  Ctrl+LMB erase")
    col.label(text="[ ]  or  Ctrl+Wheel = brush size")
    col.label(text="Shift+Wheel = density  ·  Esc = done")

class VIEW3D_PT_scatterer(bpy.types.Panel):
    bl_label = "Scatterer"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "Scatterer"

    def draw(self, context):
        draw_scatter_ui(self.layout, context)
        draw_footer(self.layout)


def draw_modifier_menu(self, context):
    layout = self.layout
    layout.separator()
    layout.operator(OBJECT_OT_scatterer_add.bl_idname, text="Scatterer", icon='PARTICLES')


def draw_object_context_menu(self, context):
    layout = self.layout
    layout.separator()
    layout.operator(SCATTERER_OT_storage_add.bl_idname,
                    text="Scatterer: Put in Storage", icon='PACKAGE')
    names = {it.name for it in context.window_manager.scatterer_storage}
    if any(storage_name_for(o) in names for o in context.selected_objects):
        layout.operator(SCATTERER_OT_storage_remove_selected.bl_idname,
                        text="Scatterer: Delete from Storage", icon='TRASH')


classes = (
    ScattererSettings,
    ScattererStorageItem,
    OBJECT_OT_scatterer_add,
    OBJECT_OT_scatterer_clear,
    OBJECT_OT_scatterer_refresh,
    OBJECT_OT_scatterer_paint,
    OBJECT_OT_scatterer_remove_model,
    SCATTERER_OT_storage_add,
    SCATTERER_OT_storage_remove,
    SCATTERER_OT_storage_remove_selected,
    SCATTERER_OT_storage_import,
    SCATTERER_OT_storage_refresh,
    SCATTERER_OT_storage_open,
    SCATTERER_OT_update,
    SCATTERER_OT_github_check,
    SCATTERER_OT_allow_online,
    ScattererPreferences,
    SCATTERER_UL_storage,
    SCATTERER_MT_storage_pick,
    VIEW3D_PT_scatterer,
)

_MENUS = (("OBJECT_MT_modifier_add", draw_modifier_menu),
          ("VIEW3D_MT_object_context_menu", draw_object_context_menu))


def register():
    for c in classes:
        bpy.utils.register_class(c)
    bpy.types.Scene.scatterer = PointerProperty(type=ScattererSettings)
    bpy.types.WindowManager.scatterer_storage = CollectionProperty(type=ScattererStorageItem)
    bpy.types.WindowManager.scatterer_storage_index = IntProperty(default=0)
    for menu_name, fn in _MENUS:
        menu = getattr(bpy.types, menu_name, None)
        if menu is not None:
            menu.append(fn)
    global _previews
    _previews = bpy.utils.previews.new()
    bpy.app.handlers.load_post.append(_storage_on_load)
    bpy.app.handlers.depsgraph_update_post.append(_watch_models)
    bpy.app.timers.register(_storage_first_refresh, first_interval=0.2)
    if not bpy.app.background:
        bpy.app.timers.register(_thumbs_at_start, first_interval=2.0)
        bpy.app.timers.register(_gh_timer, first_interval=3.0, persistent=True)


def unregister():
    for menu_name, fn in _MENUS:
        menu = getattr(bpy.types, menu_name, None)
        if menu is not None:
            try:
                menu.remove(fn)
            except Exception:
                pass
    if _storage_on_load in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.remove(_storage_on_load)
    if _watch_models in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.remove(_watch_models)
    _painting[0] = False
    for t in (_storage_first_refresh, _thumbs_at_start, _apply_models, _gh_timer):
        if bpy.app.timers.is_registered(t):
            bpy.app.timers.unregister(t)
    global _previews
    if _previews is not None:
        bpy.utils.previews.remove(_previews)
        _previews = None
    del bpy.types.WindowManager.scatterer_storage_index
    del bpy.types.WindowManager.scatterer_storage
    del bpy.types.Scene.scatterer
    for c in reversed(classes):
        bpy.utils.unregister_class(c)
