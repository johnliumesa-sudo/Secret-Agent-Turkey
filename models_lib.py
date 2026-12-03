"""
models_lib - the MODELING DEPARTMENT's character upgrade for films 3-6 (and every film that uses the kit).

Every character in the films is built the same way: a sculpt made of ellipsoids (tm.add_blob) and
tapered tubes (tm.add_limb) is fused into one skin by tm.fuse_skin, rigged, and given rigid "props"
(tm.Parts: eyes, beaks, hats ...). The old fuse was a hard voxel union, so every character read as
a pile of spheres, and the props were low-poly spheres and flat-ended cylinders.

install() swaps in, without changing any signature, part name, bone, pivot or origin:
  * fuse_skin  -> a signed-distance sculpt with SMOOTH unions (necks melt into heads, limbs taper into
                  torsos, fingers and toes keep their shape), meshed as clean all-quad topology
                  (surface nets) and relaxed; identical sculpts are cached, so crowds stay fast.
  * Parts.limb -> round-capped tapered tubes (no flat discs), Parts.blob -> smoother ellipsoids.
  * Parts.to_object -> same-colour pieces on the same bone are melted into one shape, so beaks, bills,
                  snouts, horns, hands, claws and hair built from several pieces read as one modelled form.
  * eyes()     -> modelled eyes (sclera, iris and pupil shaped onto the eyeball, catch-light), for every
                  film module that has an eyes() helper.
  * per-character feature upgrades (proper bills, hooked beaks, horns, ears, hands) - see MAP.

Use:  import models_lib; models_lib.install(module1, module2, ...)   (call once, before building shots)
"""

import math

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector

import turkey_model as tm

VERSION = 5
GRID = 0.0095            # skin voxel size in metres (before the character's object scale)
RELAX = 4                # smoothing passes on the finished skin
_STATE = {"installed": False, "rec": [], "mute": 0}
_CACHE = {}
ORIG = {}


# =========================================================== distance fields ==
def _ellipsoid_sdf(P, loc, scale, rot_inv):
    q = (P - loc) @ rot_inv.T
    r = np.asarray(scale, dtype=np.float32)
    k0 = np.linalg.norm(q / r, axis=-1)
    k1 = np.linalg.norm(q / (r * r), axis=-1)
    return np.where(k1 > 1e-9, k0 * (k0 - 1.0) / np.maximum(k1, 1e-9), -min(scale))


def _roundcone_sdf(P, a, b, r1, r2):
    """Exact distance to the hull of two spheres (Inigo Quilez's round cone)."""
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    ba = b - a
    l2 = float(ba @ ba)
    rr = r1 - r2
    a2 = l2 - rr * rr
    if l2 < 1e-10 or a2 <= 1e-10:                     # one sphere swallows the other
        return np.minimum(np.linalg.norm(P - a, axis=-1) - r1, np.linalg.norm(P - b, axis=-1) - r2)
    il2 = 1.0 / l2
    pa = P - a
    y = pa @ ba
    z = y - l2
    w = pa * l2 - y[..., None] * ba
    x2 = np.einsum("...i,...i->...", w, w)
    y2 = y * y * l2
    z2 = z * z * l2
    k = math.copysign(1.0, rr) * rr * rr * x2
    d_end = np.sqrt(x2 + z2) * il2 - r2
    d_start = np.sqrt(x2 + y2) * il2 - r1
    d_mid = (np.sqrt(np.maximum(x2 * a2 * il2, 0.0)) + y * rr) * il2 - r1
    return np.where(np.sign(z) * a2 * z2 > k, d_end, np.where(np.sign(y) * a2 * y2 < k, d_start, d_mid))


def _smin(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0.0, 1.0)
    return b * (1 - h) + a * h - k * h * (1 - h)


def _prim_bounds(p):
    if p[0] == "blob":
        _, loc, scale, rot = p
        r = max(scale)
        return np.array(loc) - r, np.array(loc) + r, min(scale)
    _, a, b, r1, r2 = p
    a, b = np.array(a), np.array(b)
    r = max(r1, r2)
    return np.minimum(a, b) - r, np.maximum(a, b) + r, min(r1, r2)


def _blend_radius(size, scale=1.0):
    return float(np.clip(0.40 * size, 0.004, 0.045)) * scale


def sdf_grid(prims, h=GRID, blend=1.0):
    """Evaluate the smooth union of the primitives on a grid. Returns (F, origin)."""
    los, his = zip(*[_prim_bounds(p)[:2] for p in prims])
    pad = 0.06 + 3 * h
    lo = np.min(los, axis=0) - pad
    hi = np.max(his, axis=0) + pad
    n = np.ceil((hi - lo) / h).astype(int) + 1
    F = np.full(n, 1.0, dtype=np.float32)
    for p in prims:
        plo, phi, size = _prim_bounds(p)
        k = _blend_radius(size, blend)
        i0 = np.maximum(np.floor((plo - k * 2 - lo) / h).astype(int), 0)
        i1 = np.minimum(np.ceil((phi + k * 2 - lo) / h).astype(int) + 1, n)
        ax = [lo[d] + h * np.arange(i0[d], i1[d], dtype=np.float32) for d in range(3)]
        P = np.stack(np.meshgrid(*ax, indexing="ij"), axis=-1).astype(np.float32)
        if p[0] == "blob":
            _, loc, scale, rot = p
            R = np.array(_rot_matrix(rot), dtype=np.float32)
            d = _ellipsoid_sdf(P, np.array(loc, np.float32), scale, R.T)
        else:
            _, a, b, r1, r2 = p
            d = _roundcone_sdf(P, a, b, r1, r2)
        sl = tuple(slice(i0[k_], i1[k_]) for k_ in range(3))
        F[sl] = _smin(F[sl], d.astype(np.float32), k)
    return F, lo


def _rot_matrix(rotation):
    rot = Matrix.Identity(3)
    for axis, angle in zip("XYZ", rotation):
        rot = Matrix.Rotation(math.radians(angle), 3, axis) @ rot
    return [list(r) for r in rot]


# ============================================================== meshing ==
_CORNERS = np.array([(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0), (0, 0, 1), (1, 0, 1), (0, 1, 1), (1, 1, 1)])
_EDGES = [(a, b) for a in range(8) for b in range(a + 1, 8) if np.abs(_CORNERS[a] - _CORNERS[b]).sum() == 1]


def surface_nets(F, origin, h):
    """All-quad surface of F < 0 (naive surface nets). Returns verts (N,3), quads (M,4)."""
    nx, ny, nz = F.shape
    inside = F < 0
    count = np.zeros((nx - 1, ny - 1, nz - 1), np.int8)
    for dx, dy, dz in _CORNERS:
        count += inside[dx:nx - 1 + dx, dy:ny - 1 + dy, dz:nz - 1 + dz]
    active = (count > 0) & (count < 8)
    idx = np.argwhere(active)
    vid = np.full(active.shape, -1, np.int64)
    vid[active] = np.arange(len(idx))
    acc = np.zeros((len(idx), 3))
    cnt = np.zeros(len(idx))
    for a, b in _EDGES:
        ca, cb = _CORNERS[a], _CORNERS[b]
        fa = F[idx[:, 0] + ca[0], idx[:, 1] + ca[1], idx[:, 2] + ca[2]]
        fb = F[idx[:, 0] + cb[0], idx[:, 1] + cb[1], idx[:, 2] + cb[2]]
        m = (fa < 0) != (fb < 0)
        t = np.where(m, fa / np.where(m, fa - fb, 1.0), 0.0)
        acc[m] += idx[m] + ca + t[m, None] * (cb - ca)
        cnt[m] += 1
    verts = origin + h * acc / np.maximum(cnt, 1)[:, None]
    quads = []
    for axis in range(3):
        u, v = [d for d in range(3) if d != axis]
        e = np.zeros(3, int)
        e[axis] = 1
        lo = [0, 0, 0]
        hi = [nx, ny, nz]
        hi[axis] -= 1
        lo[u] = lo[v] = 1
        hi[u] -= 1
        hi[v] -= 1
        s0 = inside[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
        s1 = inside[lo[0] + e[0]:hi[0] + e[0], lo[1] + e[1]:hi[1] + e[1], lo[2] + e[2]:hi[2] + e[2]]
        P = np.argwhere(s0 != s1) + lo
        flip = s0[tuple((P - lo).T)]
        cells = []
        for du, dv in ((0, 0), (-1, 0), (-1, -1), (0, -1)):
            c = P.copy()
            c[:, u] += du
            c[:, v] += dv
            cells.append(vid[c[:, 0], c[:, 1], c[:, 2]])
        q = np.stack(cells, axis=1)
        if axis == 1:
            flip = ~flip
        q[flip] = q[flip][:, ::-1]
        quads.append(q)
    quads = np.concatenate(quads)
    quads = quads[(quads >= 0).all(axis=1)]
    return verts, quads


def _relax(mesh, passes=RELAX, factor=0.5):
    temp = bpy.data.objects.new("_relax", mesh)
    bpy.context.collection.objects.link(temp)
    sm = temp.modifiers.new("Relax", "SMOOTH")
    sm.factor, sm.iterations = factor, passes
    dg = bpy.context.evaluated_depsgraph_get()
    out = bpy.data.meshes.new_from_object(temp.evaluated_get(dg))
    bpy.data.objects.remove(temp)
    bpy.data.meshes.remove(mesh)
    return out


def mesh_from_prims(prims, name="Skin", h=GRID, blend=1.0, relax=RELAX):
    F, origin = sdf_grid(prims, h, blend)
    verts, quads = surface_nets(F, origin, h)
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts.tolist(), [], quads.tolist())
    mesh.validate(clean_customdata=False)
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=h * 0.05)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()
    if relax:
        mesh = _relax(mesh, relax)
    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    mesh.update()
    return mesh



# ============================================================ anatomy pass ==
# Recognises the standard biped parts in a T-pose sculpt (the farmer skeleton every character shares)
# and models them properly: shoulders, deltoids, biceps, forearms, real hands with fingers and a thumb,
# thighs, calves, and shaped shoes or feet. Extents stay where they were, so the paint and props still fit.

def _hand(out, cx, cy, cz, sx, sy, sz, s):
    """A chunky cartoon hand: a padded palm, three thick rounded fingers and a thumb (no thin digits)."""
    k = (sx + sy + sz) / 3 / 0.065
    out.append(("limb", (0.0, cy - sy * 0.95 * s, cz), (0.0, cy - 0.01 * k * s, cz), 0.036 * k, 0.040 * k))     # wrist
    out.append(("blob", (0.0, cy - 0.002 * k * s, cz), (0.056 * k, 0.050 * k, 0.034 * k), (0, 0, 0)))            # palm
    knuckle = cy + 0.034 * k * s
    for dx, ln in ((0.026, 0.050), (0.0, 0.056), (-0.026, 0.048)):
        a = (dx * k, knuckle, cz + 0.002 * k)
        m = (dx * 1.05 * k, knuckle + ln * 0.55 * k * s, cz - 0.004 * k)
        t = (dx * 1.08 * k, knuckle + ln * k * s, cz - 0.014 * k)
        out.append(("limb", a, m, 0.021 * k, 0.020 * k))
        out.append(("limb", m, t, 0.020 * k, 0.018 * k))
    a = (0.030 * k, cy - 0.024 * k * s, cz - 0.004 * k)
    m = (0.058 * k, cy + 0.004 * k * s, cz - 0.010 * k)
    t = (0.068 * k, cy + 0.026 * k * s, cz - 0.014 * k)
    out.append(("limb", a, m, 0.022 * k, 0.019 * k))
    out.append(("limb", m, t, 0.019 * k, 0.017 * k))


def _paw(out, cx, cy, cz, sx, sy, sz, s):
    """A big furry paw: a padded palm, four short thick toes and a thumb pad (claws stay as props)."""
    out.append(("blob", (cx, cy - 0.01 * s, cz), (sx * 0.92, sy * 0.80, sz * 0.78), (0, 0, 0)))
    for dx in (0.55, 0.19, -0.19, -0.55):
        a = (cx + dx * sx * 0.85, cy + sy * 0.35 * s, cz + 0.002)
        b = (cx + dx * sx * 0.95, cy + sy * 0.80 * s, cz - sz * 0.25)
        out.append(("limb", a, b, sz * 0.36, sz * 0.31))
    out.append(("limb", (cx + sx * 0.6, cy - sy * 0.3 * s, cz - sz * 0.1), (cx + sx * 1.0, cy + sy * 0.15 * s, cz - sz * 0.25), sz * 0.36, sz * 0.30))


def _shoe(out, cx, cy, cz, sx, sy, sz):
    bottom = cz - sz
    out.append(("blob", (cx - 0.52 * sx, cy, bottom + 0.95 * sz), (0.46 * sx, 0.84 * sy, 0.95 * sz), (0, 0, 0)))   # heel
    out.append(("blob", (cx + 0.22 * sx, cy, bottom + 0.80 * sz), (0.76 * sx, 0.98 * sy, 0.80 * sz), (0, 0, 0)))   # toe box
    out.append(("blob", (cx + 0.62 * sx, cy, bottom + 0.70 * sz), (0.36 * sx, 0.82 * sy, 0.66 * sz), (0, -8, 0)))  # rounded toe, a little spring
    out.append(("limb", (cx - 0.45 * sx, cy, bottom + 1.35 * sz), (cx + 0.05 * sx, cy, bottom + 1.05 * sz), 0.62 * sy, 0.55 * sy))  # instep
    out.append(("blob", (cx - 0.05 * sx, cy, bottom + 0.20 * sz), (0.98 * sx, 0.95 * sy, 0.20 * sz), (0, 0, 0)))  # sole


def anatomy_pass(prims):
    blobs = [p for p in prims if p[0] == "blob"]
    limbs = [p for p in prims if p[0] == "limb"]
    arms = []
    for p in limbs:
        _, a, b, r1, r2 = p
        if abs(a[2] - b[2]) < 0.03 and abs(a[0]) < 0.05 and abs(b[0]) < 0.05 and abs(a[1]) > 0.12 and abs(b[1]) > abs(a[1]) + 0.12 \
                and abs(b[1]) < 0.80 and r1 > 0.04 and r2 <= r1 * 1.05:
            arms.append(p)
    if not arms:
        return prims                                              # not a biped (the turkey, props)
    out = list(prims)
    drop = set()
    arm_z = {}
    for _, a, b, r1, r2 in arms:
        s = 1 if b[1] > 0 else -1
        z = (a[2] + b[2]) / 2
        L = abs(b[1] - a[1])
        mid = (a[1] + b[1]) / 2
        if abs(a[1]) < 0.34:                                      # upper arm: deltoid + biceps
            out.append(("blob", (0.0, a[1] + 0.035 * s, z - 0.004), (r1 * 1.12, r1 * 1.15, r1 * 0.98), (0, 0, 0)))
            out.append(("blob", (0.008, mid, z + 0.004), (r1 * 0.95, L * 0.36, r1 * 1.0), (0, 0, 0)))
            arm_z[s] = (z, a[1], r1)
        else:                                                     # forearm: muscle near the elbow
            out.append(("blob", (0.0, a[1] + L * 0.28 * s, z + 0.003), (r1 * 1.0, L * 0.30, r1 * 0.95), (0, 0, 0)))
    for p in blobs:                                               # mitten hands -> hands with fingers
        _, (cx, cy, cz), (sx, sy, sz), rot = p
        s = 1 if cy > 0 else -1
        if s in arm_z and abs(cz - arm_z[s][0]) < 0.03 and abs(cx) < 0.03 and 0.69 < abs(cy) < 0.83 \
                and max(sx, sy, sz) / min(sx, sy, sz) < 1.7 and 0.035 < sx < 0.11 and rot == (0.0, 0.0, 0.0):
            drop.add(p)
            if sx >= 0.085:
                _paw(out, cx, cy, cz, sx, sy, sz, s)
            else:
                _hand(out, cx, cy, cz, sx, sy, sz, s)
    for p in limbs:                                               # legs: thigh and calf masses
        _, a, b, r1, r2 = p
        if abs(a[0] - b[0]) < 0.05 and abs(a[1] - b[1]) < 0.03 and 0.05 < abs(a[1]) < 0.2 and a[2] - b[2] > 0.25 \
                and r1 >= 0.055 and r2 <= r1 * 1.1 and b[2] < 0.95:
            L = a[2] - b[2]
            y = (a[1] + b[1]) / 2
            if b[2] > 0.3:                                        # thigh
                out.append(("blob", (0.012, y, a[2] - L * 0.42), (r1 * 1.0, r1 * 0.97, L * 0.36), (0, 0, 0)))
            else:                                                 # shin: calf
                out.append(("blob", (-0.014, y, a[2] - L * 0.30), (r1 * 1.06, r1 * 1.0, L * 0.30), (0, 0, 0)))
    for p in blobs:                                               # blob feet -> shoes
        _, (cx, cy, cz), (sx, sy, sz), rot = p
        if cz < 0.11 and 0.0 < cx < 0.13 and 0.06 < abs(cy) < 0.17 and sx > sy * 1.3 and sz > 0.035 and rot == (0.0, 0.0, 0.0):
            drop.add(p)
            _shoe(out, cx, cy, cz, sx, sy, sz)
    for p in limbs:                                               # trapezius: a neck that flows into the shoulders
        _, a, b, r1, r2 = p
        if abs(a[1]) < 0.02 and abs(b[1]) < 0.02 and 1.0 < a[2] < 1.45 and b[2] > a[2] + 0.05 and r1 < 0.16:
            for s, (z, y0, ra) in arm_z.items():
                if z > a[2] - 0.12:
                    rt = min(r1 * 0.8, ra * 0.95)
                    out.append(("limb", (a[0] - 0.02, 0.0, a[2] - 0.3 * rt), (0.0, (abs(y0) + 0.02) * s, z + 0.005), rt, ra * 0.92))
            break
    return [p for p in out if p not in drop]


# ================================================== sculpt recording hooks ==
def add_blob(bm, location, scale, rotation=(0, 0, 0)):
    if not _STATE["mute"]:
        _STATE["rec"].append(("blob", tuple(map(float, location)), tuple(map(float, scale)), tuple(map(float, rotation))))


def add_limb(bm, start, end, r_start, r_end):
    _STATE["rec"].append(("limb", tuple(map(float, start)), tuple(map(float, end)), float(r_start), float(r_end)))



FINE = 0.03            # pieces thinner than this (fingers, claws, ear tips) get their own finer grid
CACHE_DIR = None


def _clusters(prims):
    boxes = [_prim_bounds(p) for p in prims]
    parent = list(range(len(prims)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i in range(len(prims)):
        for j in range(i + 1, len(prims)):
            (alo, ahi, _), (blo, bhi, _) = boxes[i], boxes[j]
            if np.all(alo <= bhi + 0.004) and np.all(blo <= ahi + 0.004):
                parent[find(i)] = find(j)
    groups = {}
    for i in range(len(prims)):
        groups.setdefault(find(i), []).append(prims[i])
    return list(groups.values())


def _arrays(mesh):
    co = np.empty(len(mesh.vertices) * 3, np.float32)
    mesh.vertices.foreach_get("co", co)
    loops = np.empty(len(mesh.loops), np.int32)
    mesh.loops.foreach_get("vertex_index", loops)
    starts = np.empty(len(mesh.polygons), np.int32)
    mesh.polygons.foreach_get("loop_start", starts)
    sizes = np.empty(len(mesh.polygons), np.int32)
    mesh.polygons.foreach_get("loop_total", sizes)
    return co.reshape(-1, 3), loops, starts, sizes


def _from_arrays(name, co, loops, starts, sizes):
    mesh = bpy.data.meshes.new(name)
    mesh.vertices.add(len(co))
    mesh.vertices.foreach_set("co", co.ravel())
    mesh.loops.add(len(loops))
    mesh.loops.foreach_set("vertex_index", loops)
    mesh.polygons.add(len(starts))
    mesh.polygons.foreach_set("loop_start", starts)
    mesh.polygons.foreach_set("loop_total", sizes)
    mesh.update()
    mesh.validate(clean_customdata=False)
    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    return mesh


def skin_arrays(prims):
    """Coarse grid for the body, fine grids for the small pieces; returns mesh arrays (cached on disk)."""
    import hashlib, os, pickle
    global CACHE_DIR
    if CACHE_DIR is None:
        CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".models_cache")
        os.makedirs(CACHE_DIR, exist_ok=True)
    digest = hashlib.sha1(pickle.dumps((VERSION, prims))).hexdigest()
    path = os.path.join(CACHE_DIR, digest + ".npz")
    if os.path.isfile(path):
        d = np.load(path)
        return d["co"], d["loops"], d["starts"], d["sizes"]
    prims = anatomy_pass(prims)
    fine = [p for p in prims if _prim_bounds(p)[2] < FINE]
    coarse = [p for p in prims if _prim_bounds(p)[2] >= FINE]
    parts = []
    if coarse:
        parts.append(mesh_from_prims(coarse, "SkinBody", h=GRID))
    for group in _clusters(fine):
        small = min(_prim_bounds(p)[2] for p in group)
        parts.append(mesh_from_prims(group, "SkinFine", h=float(np.clip(small / 2.4, 0.0028, GRID)), blend=0.8, relax=2))
    cos, loops, starts, sizes = [], [], [], []
    nv = nl = 0
    for m in parts:
        c, l, st, sz = _arrays(m)
        cos.append(c)
        loops.append(l + nv)
        starts.append(st + nl)
        sizes.append(sz)
        nv += len(c)
        nl += len(l)
        bpy.data.meshes.remove(m)
    out = (np.concatenate(cos), np.concatenate(loops), np.concatenate(starts), np.concatenate(sizes))
    tmp = path + ".tmp.npz"
    np.savez(tmp, co=out[0], loops=out[1], starts=out[2], sizes=out[3])
    os.replace(tmp, path)
    return out


def fuse_skin(sculpt_mesh):
    """Drop-in for tm.fuse_skin: smooth-union SDF skin with quad topology (falls back to the old fuse)."""
    prims, _STATE["rec"] = _STATE["rec"], []
    if not prims:
        return ORIG["fuse_skin"](sculpt_mesh)
    bpy.data.meshes.remove(sculpt_mesh)
    return _from_arrays("TurkeyBody", *skin_arrays(tuple(prims)))


# ======================================================== better props ==
def _ring_points(n):
    return [(math.cos(2 * math.pi * i / n), math.sin(2 * math.pi * i / n)) for i in range(n)]


def parts_limb(self, start, end, r_start, r_end, colour, weights):
    """Round-capped tapered tube (a smooth capsule) instead of a flat-ended cylinder."""
    a, b = Vector(start), Vector(end)
    axis = b - a
    length = axis.length
    if length < 1e-6:
        return self.blob(start, (r_start,) * 3, colour, weights)
    d = axis / length
    rot = d.to_track_quat("Z", "Y").to_matrix()
    seg = 16 if max(r_start, r_end) > 0.012 else 10
    ring = _ring_points(seg)
    rows = []                                  # (centre along axis, radius, u)
    cap = 4
    for i in range(cap, 0, -1):                # start cap
        ang = (math.pi / 2) * i / cap
        rows.append((-r_start * math.sin(ang), r_start * math.cos(ang), 0.0))
    for i in range(0, 5):
        t = i / 4
        rows.append((length * t, r_start + (r_end - r_start) * t, t))
    for i in range(1, cap + 1):                # end cap
        ang = (math.pi / 2) * i / cap
        rows.append((length + r_end * math.sin(ang), r_end * math.cos(ang), 1.0))
    base = len(self.verts)
    pole0 = a + d * (-r_start)
    pole1 = a + d * (length + r_end)
    pts = [(pole0, 0.0)]
    for z, r, u in rows:
        for cx, cy in ring:
            pts.append((a + rot @ Vector((cx * r, cy * r, z)), u))
    pts.append((pole1, 1.0))
    for co, u in pts:
        self.verts.append(co)
        self.colours.extend(colour(min(max(u, 0.0), 1.0)) if callable(colour) else colour)
        self.weights.append(weights(co) if callable(weights) else weights)
    nr = len(rows)
    for j in range(seg):                       # fans at the poles, quads between rings
        self.faces.append([base, base + 1 + (j + 1) % seg, base + 1 + j])
        last = base + 1 + (nr - 1) * seg
        self.faces.append([base + len(pts) - 1, last + j, last + (j + 1) % seg])
    for i in range(nr - 1):
        r0, r1 = base + 1 + i * seg, base + 1 + (i + 1) * seg
        for j in range(seg):
            self.faces.append([r0 + j, r0 + (j + 1) % seg, r1 + (j + 1) % seg, r1 + j])


def parts_blob(self, location, scale, colour, weights, rotation=(0, 0, 0)):
    big = max(scale)
    seg, rings = (24, 14) if big > 0.05 else (16, 10)
    self._sphere(tm.blob_matrix(location, scale, rotation), colour, weights, segments=seg, rings=rings)


def _as_prim(kind, args):
    if kind == "blob":
        loc, scale, rot = args
        return ("blob", tuple(map(float, loc)), tuple(map(float, scale)), tuple(map(float, rot)))
    a, b, r1, r2 = args
    return ("limb", tuple(map(float, a)), tuple(map(float, b)), float(r1), float(r2))


class _Recorder:
    """Wraps Parts so blob/limb calls are recorded as primitives as well as stamped."""


def _parts_init(self):
    ORIG["Parts.__init__"](self)
    self.prims = []                            # (prim, colour, weights, first_vert, last_vert)


def _rec_blob(self, location, scale, colour, weights, rotation=(0, 0, 0)):
    v0 = len(self.verts)
    parts_blob(self, location, scale, colour, weights, rotation)
    if not callable(colour) and not callable(weights):
        self.prims.append((_as_prim("blob", (location, scale, rotation)), tuple(colour), tuple(sorted(weights.items())), v0, len(self.verts), len(self.faces)))


def _rec_limb(self, start, end, r_start, r_end, colour, weights):
    v0 = len(self.verts)
    parts_limb(self, start, end, r_start, r_end, colour, weights)
    if not callable(colour) and not callable(weights):
        self.prims.append((_as_prim("limb", (start, end, r_start, r_end)), tuple(colour), tuple(sorted(weights.items())), v0, len(self.verts), len(self.faces)))


def _melt_groups(self):
    """Same-colour pieces on the same bone that touch are re-meshed as one smooth form."""
    prims = getattr(self, "prims", [])
    groups = {}
    for p, col, w, v0, v1, f1 in prims:
        groups.setdefault((col, w), []).append((p, v0, v1))
    drop = set()
    new = []
    for (col, w), items in groups.items():
        if len(items) < 2:
            continue
        # cluster the pieces that overlap (or nearly touch)
        boxes = [(_prim_bounds(p)) for p, _, _ in items]
        n = len(items)
        parent = list(range(n))

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i
        for i in range(n):
            for j in range(i + 1, n):
                (alo, ahi, _), (blo, bhi, _) = boxes[i], boxes[j]
                if np.all(alo <= bhi + 0.002) and np.all(blo <= ahi + 0.002):
                    parent[find(i)] = find(j)
        clusters = {}
        for i in range(n):
            clusters.setdefault(find(i), []).append(i)
        for members in clusters.values():
            if len(members) < 2 or len(members) > 160:
                continue
            ps = [items[i][0] for i in members]
            size = min(_prim_bounds(p)[2] for p in ps)
            extent = max(np.max(_prim_bounds(p)[1] - _prim_bounds(p)[0]) for p in ps)
            h = float(np.clip(size / 2.5, 0.0018, 0.006))
            if extent / h > 420:                       # rails, nets, long trims: leave as pieces
                continue
            new.append((ps, col, dict(w), h, size))
            for i in members:
                drop.add((items[i][1], items[i][2]))
    if not new:
        return
    # rebuild vertex/face lists without the melted pieces
    keep = np.ones(len(self.verts), bool)
    for v0, v1 in drop:
        keep[v0:v1] = False
    remap = np.cumsum(keep) - 1
    verts = [v for v, k in zip(self.verts, keep) if k]
    colours = []
    for i, k in enumerate(keep):
        if k:
            colours.extend(self.colours[4 * i:4 * i + 4])
    weights = [w for w, k in zip(self.weights, keep) if k]
    faces = [[int(remap[i]) for i in f] for f in self.faces if all(keep[i] for i in f)]
    self.verts, self.colours, self.weights, self.faces = verts, colours, weights, faces
    for ps, col, w, h, size in new:
        key = ("melt", tuple(ps), h)
        if key not in _CACHE:
            _CACHE[key] = mesh_from_prims(ps, "PropCache", h=h, blend=0.6, relax=2)
            _CACHE[key].use_fake_user = True
        mesh = _CACHE[key]
        base = len(self.verts)
        for v in mesh.vertices:
            self.verts.append(v.co.copy())
            self.colours.extend(col)
            self.weights.append(w)
        for poly in mesh.polygons:
            self.faces.append([base + i for i in poly.vertices])


def parts_to_object(self, name, arm, mat):
    try:
        _melt_groups(self)
    except Exception as exc:                  # never lose a character over a melt
        print("models_lib: melt skipped for", name, exc)
    return ORIG["Parts.to_object"](self, name, arm, mat)


# ================================================================= eyes ==
PAPER = (0.97, 0.96, 0.93, 1.0)
INK = (0.02, 0.02, 0.025, 1.0)
GLINT = (1.0, 1.0, 1.0, 1.0)


def eyes(kit, x, y, z, size, iris, w):
    """Modelled eyes, same call as the films' eyes(): an eyeball sunk into the face, an iris and pupil
    shaped as shallow caps on its front, and a catch-light."""
    for side in (1, -1):
        c = Vector((x, y * side, z))
        kit.blob(tuple(c), (size * 0.62, size, size * 1.02), PAPER, w)
        front = c + Vector((size * 0.50, 0, 0))
        kit.blob(tuple(front), (size * 0.16, size * 0.56, size * 0.60), iris, w)
        kit.blob(tuple(front + Vector((size * 0.07, 0, 0))), (size * 0.11, size * 0.30, size * 0.33), INK, w)
        kit.blob(tuple(front + Vector((size * 0.12, size * 0.14 * side, size * 0.20))), (size * 0.03, size * 0.075, size * 0.075), GLINT, w)


# ============================================================== install ==
def install(*modules):
    """Patch the shared builders (once) and the eyes() helper of each module given."""
    global tm
    if not _STATE["installed"]:
        found = [m.tm for m in modules if hasattr(m, "tm")]
        if not found:
            import ice_kit
            found = [ice_kit.tm]
        tm = found[0]                          # the films load turkey_model by path: patch THAT copy
        ORIG["add_blob"], ORIG["add_limb"], ORIG["fuse_skin"] = tm.add_blob, tm.add_limb, tm.fuse_skin
        ORIG["Parts.__init__"], ORIG["Parts.to_object"] = tm.Parts.__init__, tm.Parts.to_object
        tm.add_blob, tm.add_limb, tm.fuse_skin = add_blob, add_limb, fuse_skin
        tm.Parts.__init__ = _parts_init
        tm.Parts.blob = _rec_blob
        tm.Parts.limb = _rec_limb
        tm.Parts.to_object = parts_to_object
        ORIG["sculpt_body"] = tm.sculpt_body
        tm.sculpt_body = turkey_sculpt
        _STATE["installed"] = True
    import sys
    kit = sys.modules.get("ice_kit")
    if kit is not None and kit not in modules:
        modules = (kit,) + tuple(modules)
    for m in modules:
        if getattr(m, "_models_lib_done", False):
            continue
        m._models_lib_done = True
        if hasattr(m, "eyes"):
            m.eyes = eyes
        upgrade = UPGRADES.get(getattr(m, "__name__", ""))
        if upgrade:
            upgrade(m)




# ===================================================== per-character upgrades ==
# Each film module keeps its own colours, paint and props; these replace the sculpt (anatomy) and wrap
# the props (filter out the sphere-built features, add modelled ones). Part names, bones, pivots unchanged.

class PropFilter:
    """Pass-through Parts proxy that drops the pieces `skip(kind, args, colour, weights)` matches."""
    def __init__(self, kit, skip):
        self.kit, self.skip = kit, skip

    def blob(self, location, scale, colour, weights, rotation=(0, 0, 0)):
        if not self.skip("blob", (location, scale, rotation), colour, weights):
            self.kit.blob(location, scale, colour, weights, rotation)

    def limb(self, start, end, r_start, r_end, colour, weights):
        if not self.skip("limb", (start, end, r_start, r_end), colour, weights):
            self.kit.limb(start, end, r_start, r_end, colour, weights)

    def __getattr__(self, name):
        return getattr(self.kit, name)


def wrap_props(orig, skip=None, add=None):
    def props(kit):
        orig(PropFilter(kit, skip) if skip else kit)
        if add:
            add(kit)
    return props


def arm_weights(side_name, y_split=(0.46, 0.70)):
    def w(co):
        ay = abs(co[1])
        if ay < y_split[0]:
            return {"UpperArm_" + side_name: 1.0}
        if ay < y_split[1]:
            return {"ForeArm_" + side_name: 1.0}
        return {"Hand_" + side_name: 1.0}
    return w


def feather_wing(kit, z, y0, y1, chord, covert, secondary, primary, accent=None, accent_band=None, prim_len=None, split=(0.46, 0.70)):
    """A spread bird wing of layered feathers along a T-posed arm (+Y is the left side): coverts on top,
    secondaries trailing back (-X), primaries fanning from the hand like fingers."""
    for side, name in ((1, "L"), (-1, "R")):
        w = arm_weights(name, split)
        n = 9
        for i in range(n):                                     # secondaries
            t = i / (n - 1)
            y = (y0 + (y1 - y0) * (0.12 + 0.70 * t)) * side
            col = secondary
            if accent and accent_band and accent_band[0] <= abs(y) <= accent_band[1]:
                col = accent
            root = (0.01, y, z - 0.005)
            kit.feather(root, (-1.0, 0.18 * side * t, -0.12), (0.12, 0, 1), chord * (0.95 + 0.15 * t), chord * 0.32, col, w(root))
        for i in range(8):                                     # coverts: a shorter row on top
            t = i / 7
            y = (y0 + (y1 - y0) * (0.08 + 0.80 * t)) * side
            root = (0.03, y, z + 0.012)
            kit.feather(root, (-1.0, 0.10 * side * t, -0.05), (0.1, 0, 1), chord * 0.55, chord * 0.30, covert, w(root))
        pl = prim_len or chord * 1.25
        for i in range(5):                                     # primaries: the finger feathers at the tip
            t = i / 4
            root = (0.0, (y1 - 0.02 - 0.05 * (1 - t)) * side, z)
            d = (-0.85 + 0.75 * t, side * (0.55 + 0.45 * t), -0.04)
            kit.feather(root, d, (0, 0, 1), pl * (0.80 + 0.25 * t), chord * 0.26, primary, w((0, y1 * side + 0.01 * side, z)))


def _near(a, b, tol=0.03):
    return all(abs(p - q) <= tol for p, q in zip(a, b))


# ------------------------------------------------------------------ film 4 --
def _film4(m):
    SIDES, SZ = m.SIDES, m.SZ
    ORANGE, BLACK, TRIM_WHITE = m.ORANGE, m.BLACK, m.TRIM_WHITE
    DS = m.DUCK_SHOULDER

    def duck_sculpt(blob, limb):
        blob((-0.03, 0, 0.84), (0.29, 0.27, 0.27))                 # belly
        blob((0.07, 0, 1.00), (0.22, 0.245, 0.22))                 # full breast
        blob((-0.12, 0, 1.00), (0.22, 0.235, 0.17))                # back
        limb((-0.18, 0, 0.92), (-0.33, 0, 1.00), 0.13, 0.06)       # rump narrowing into the tail
        blob((-0.37, 0, 1.03), (0.08, 0.10, 0.028), (0, -28, 0))   # tail fan
        limb((0.04, 0, 1.12), (0.075, 0, 1.27), 0.105, 0.075)      # S-curved neck
        limb((0.075, 0, 1.27), (0.055, 0, 1.37), 0.075, 0.085)
        blob((0.05, 0, 1.475), (0.15, 0.13, 0.135))                # crown
        blob((0.10, 0, 1.425), (0.12, 0.118, 0.095))               # cheeks and jowl
        limb((0.12, 0, 1.49), (0.20, 0, 1.45), 0.085, 0.052)       # forehead sloping into the bill
        for side, _ in SIDES:
            limb((0, 0.17 * side, DS), (0, 0.40 * side, DS), 0.065, 0.048)       # wing arm
            limb((0, 0.40 * side, DS), (0, 0.60 * side, DS), 0.048, 0.030)
            y = 0.10 * side
            limb((0, y, 0.70), (0, y, 0.45), 0.058, 0.042)                        # drumstick
            limb((0, y, 0.42), (0, y, 0.10), 0.042, 0.034)                        # shank
            blob((0.03, y, 0.045), (0.07, 0.05, 0.03))                            # foot pad
            for dy in (-0.075, 0.0, 0.075):
                limb((0.03, y, 0.04), (0.22, y + dy, 0.025), 0.021, 0.014)        # toes
            for dy in (-0.04, 0.04):
                blob((0.14, y + dy, 0.028), (0.08, 0.045, 0.008), (0, 0, dy / abs(dy) * 22 * side))   # webbing

    def duck_skip(kind, args, colour, w):
        if tuple(colour) == tuple(ORANGE) and ("Head" in w or "Jaw" in w):
            return True                                             # the old disc bill
        return kind == "blob" and _near(args[0], (0.36, 0, 1.445))  # its nail

    def duck_add(kit):
        head, jaw = {"Head": 1.0}, {"Jaw": 1.0}
        for x, wy, zz, th in ((0.19, 0.060, 1.452, 0.032), (0.25, 0.068, 1.446, 0.026), (0.31, 0.074, 1.440, 0.020)):
            kit.blob((x, 0, zz), (0.055, wy, th), ORANGE, head, rotation=(0, 6, 0))     # broad flat bill, wider at the tip
        kit.limb((0.18, 0, 1.47), (0.30, 0, 1.452), 0.022, 0.012, ORANGE, head)          # culmen ridge
        kit.blob((0.355, 0, 1.438), (0.022, 0.035, 0.012), BLACK, head)                  # nail
        for side in (1, -1):
            kit.blob((0.215, 0.022 * side, 1.468), (0.012, 0.005, 0.004), BLACK, head)  # nostrils
        for x, wy in ((0.20, 0.052), (0.27, 0.060)):
            kit.blob((x, 0, 1.408), (0.06, wy, 0.016), ORANGE, jaw)                       # lower bill
        feather_wing(kit, DS, 0.20, 0.60, 0.17, (0.46, 0.44, 0.40, 1), (0.40, 0.38, 0.35, 1), (0.30, 0.28, 0.26, 1),
                     accent=m.SPECULUM, accent_band=(0.40, 0.52), split=(0.40, 0.60))

    m._duck_sculpt = duck_sculpt
    m._duck_props = wrap_props(m._duck_props, duck_skip, duck_add)

    honk_orig = m._honk_sculpt

    def honk_sculpt(blob, limb):
        Z = SZ - 0.18
        blob((-0.02, 0, 0.92), (0.30, 0.27, 0.24))
        blob((0.07, 0, 1.10), (0.26, 0.26, 0.23))                  # breast
        blob((-0.14, 0, 1.06), (0.22, 0.25, 0.16))                 # back
        limb((-0.20, 0, 0.98), (-0.36, 0, 1.03), 0.12, 0.05)       # tail
        limb((0.04, 0, 1.22), (0.10, 0, 1.50), 0.10, 0.065)        # long neck with a gentle S
        limb((0.10, 0, 1.50), (0.08, 0, 1.76), 0.065, 0.06)
        blob((0.09, 0, 1.845), (0.115, 0.08, 0.08))                # head
        limb((0.13, 0, 1.86), (0.19, 0, 1.84), 0.06, 0.045)        # forehead into the bill
        blob((0.12, 0, 1.80), (0.08, 0.07, 0.05))                  # cheek
        for side, _ in SIDES:
            limb((0, 0.20 * side, Z), (0, 0.46 * side, Z), 0.075, 0.055)
            limb((0, 0.46 * side, Z), (0, 0.70 * side, Z), 0.055, 0.035)
            y = 0.11 * side
            limb((0, y, 0.80), (0, y, 0.45), 0.05, 0.04)
            limb((0, y, 0.45), (0, y, 0.10), 0.04, 0.034)
            blob((0.03, y, 0.045), (0.07, 0.05, 0.03))
            for dy in (-0.075, 0.0, 0.075):
                limb((0.03, y, 0.04), (0.22, y + dy, 0.025), 0.022, 0.014)
            for dy in (-0.04, 0.04):
                blob((0.14, y + dy, 0.028), (0.08, 0.045, 0.008), (0, 0, dy / abs(dy) * 22 * side))

    def honk_add(kit):
        feather_wing(kit, SZ - 0.18, 0.22, 0.70, 0.20, (0.36, 0.30, 0.24, 1), (0.30, 0.25, 0.20, 1), (0.10, 0.09, 0.08, 1))

    def honk_sculpt2(blob, limb):
        honk_sculpt(blob, limb)
        _feather_hand(blob, limb, SZ - 0.18, y0=0.70, length=0.18, r=0.04, n=3, spread=0.05)

    m._honk_sculpt = honk_sculpt2
    m._honk_props = wrap_props(m._honk_props, None, None)




def webbed_feet(blob, limb, y, side, k=1.0):
    blob((0.03 * k, y, 0.045 * k), (0.07 * k, 0.05 * k, 0.03 * k))
    for dy in (-0.075, 0.0, 0.075):
        limb((0.03 * k, y, 0.04 * k), (0.22 * k, y + dy * k, 0.025 * k), 0.021 * k, 0.014 * k)
    for dy in (-0.04, 0.04):
        blob((0.14 * k, y + dy * k, 0.028 * k), (0.08 * k, 0.045 * k, 0.008), (0, 0, dy / abs(dy) * 22 * side))


def talons(limb, y, k=1.0, r=0.035):
    for dy in (-0.045, 0.0, 0.045):
        limb((0.0, y, 0.06 * k), (0.08 * k, y + 1.3 * dy * k, 0.05 * k), r * k, r * 0.8 * k)              # toe
        limb((0.08 * k, y + 1.3 * dy * k, 0.05 * k), (0.15 * k, y + 1.7 * dy * k, 0.02 * k), r * 0.8 * k, r * 0.35 * k)   # curved claw
    limb((0.0, y, 0.06 * k), (-0.10 * k, y, 0.035 * k), r * 0.9 * k, r * 0.4 * k)


# ------------------------------------------------- the turkey ("Dog") ------
def turkey_sculpt():
    """The hero's body: a keeled breast, a back that slopes to the rump, thighs, an S-curved neck and a
    head with a brow and a beak base. Same landmarks as before (paint regions, rig, feathers)."""
    bm = bmesh.new()
    a, l = tm.add_blob, tm.add_limb
    a(bm, (-0.02, 0, 1.00), (0.34, 0.25, 0.25))            # body
    a(bm, (0.17, 0, 0.94), (0.25, 0.225, 0.24))            # deep breast
    a(bm, (0.26, 0, 0.88), (0.13, 0.15, 0.16))             # the keel pushing forward
    a(bm, (-0.10, 0, 1.12), (0.26, 0.22, 0.12))            # back
    a(bm, (-0.28, 0, 1.03), (0.16, 0.16, 0.14))            # rump
    l(bm, (0.24, 0, 1.06), (0.40, 0, 1.17), 0.11, 0.075)   # neck, curving up and forward
    l(bm, (0.40, 0, 1.17), (0.52, 0, 1.25), 0.075, 0.060)
    l(bm, (0.52, 0, 1.25), (0.60, 0, 1.29), 0.060, 0.058)
    a(bm, (0.67, 0, 1.31), (0.090, 0.070, 0.074))          # head
    a(bm, (0.71, 0, 1.345), (0.055, 0.060, 0.030))         # brow
    l(bm, (0.70, 0, 1.31), (0.76, 0, 1.30), 0.05, 0.035)   # beak base
    for side, _ in SIDES_:
        a(bm, (0.08, 0.19 * side, 1.09), (0.13, 0.09, 0.075))         # shoulder
        y = 0.11 * side
        l(bm, (-0.04, y, 0.88), (-0.19, y, 0.71), 0.10, 0.052)        # thigh
        a(bm, (-0.08, y * 1.1, 0.83), (0.12, 0.07, 0.10))             # drumstick
    mesh = bpy.data.meshes.new("TurkeySculpt")
    bm.to_mesh(mesh)
    bm.free()
    return mesh


SIDES_ = ((1, "L"), (-1, "R"))


# --------------------------------------------------- film 3 kit (ice_kit) ---
def _kit(m):
    PS, SIDES = m.PEN_SHOULDER, m.SIDES

    def penguin_sculpt(blob, limb):
        blob((0, 0, 0.80), (0.27, 0.285, 0.44))                 # body
        blob((0.04, 0, 0.72), (0.26, 0.27, 0.33))               # full belly
        blob((0.02, 0, 1.12), (0.20, 0.23, 0.16))               # shoulders
        limb((0.01, 0, 1.18), (0.02, 0, 1.36), 0.17, 0.15)      # short thick neck
        blob((0.02, 0, 1.445), (0.16, 0.155, 0.155))            # crown
        blob((0.08, 0, 1.41), (0.10, 0.12, 0.10))               # cheeks
        limb((0.10, 0, 1.46), (0.16, 0, 1.43), 0.07, 0.045)     # forehead into the beak
        limb((-0.20, 0, 0.52), (-0.31, 0, 0.36), 0.08, 0.03)    # tail
        blob((-0.30, 0, 0.37), (0.06, 0.08, 0.02), (0, -40, 0))
        for side, _ in SIDES:
            for i in range(9):                                                                   # one smooth tapering flipper
                t = i / 8
                y = 0.22 + 0.54 * t
                blob((-0.01 - 0.03 * t, y * side, PS - 0.03 * t), (0.105 - 0.045 * t, 0.075, 0.058 - 0.026 * t))
            y = 0.11 * side
            limb((0, y, 0.42), (0.03, y, 0.10), 0.085, 0.07)                                     # stubby leg
            blob((0.0, y, 0.06), (0.08, 0.07, 0.06))                                             # heel
            for dy in (-0.06, 0.0, 0.06):
                limb((0.02, y, 0.05), (0.21, y + dy, 0.035), 0.04, 0.03)                         # three broad toes
            blob((0.12, y, 0.035), (0.09, 0.09, 0.025))                                          # web

    m._penguin_sculpt = penguin_sculpt


# ------------------------------------------------------------------ film 5 --
def _film5(m):
    SIDES, MS = m.SIDES, m.MAG_SHOULDER
    BLACK, PAPER, INK = m.BLACK, m.PAPER, m.INK

    def magpie_sculpt(blob, limb):
        blob((-0.02, 0, 0.88), (0.23, 0.21, 0.23))              # body
        blob((0.06, 0, 1.03), (0.19, 0.20, 0.18))               # breast
        blob((-0.08, 0, 1.06), (0.18, 0.19, 0.13))              # back
        limb((0.03, 0, 1.17), (0.06, 0, 1.30), 0.10, 0.075)     # neck
        limb((0.06, 0, 1.30), (0.06, 0, 1.38), 0.075, 0.085)
        blob((0.05, 0, 1.45), (0.14, 0.12, 0.125))              # crown
        blob((0.09, 0, 1.42), (0.10, 0.105, 0.085))             # cheeks
        limb((0.11, 0, 1.46), (0.18, 0, 1.445), 0.07, 0.04)     # forehead into the beak
        limb((-0.18, 0, 0.92), (-0.40, 0, 0.76), 0.08, 0.04)    # tail root
        for i, dy in enumerate((-0.05, 0.0, 0.05)):             # long graduated tail feathers
            blob((-0.56 - 0.02 * (i == 1), dy, 0.65), (0.20 + 0.03 * (i == 1), 0.035, 0.012), (0, -33, 0))
        for side, _ in SIDES:
            limb((0, 0.17 * side, MS), (0, 0.38 * side, MS), 0.06, 0.045)                       # wing arm
            limb((0, 0.38 * side, MS), (0, 0.56 * side, MS), 0.045, 0.028)
            y = 0.09 * side
            limb((0, y, 0.70), (0, y, 0.40), 0.05, 0.036)
            limb((0, y, 0.40), (0, y, 0.10), 0.032, 0.028)
            talons(limb, y, 0.85, 0.028)

    def magpie_add(kit):
        sheen = m.MAGPIE_SHEEN
        feather_wing(kit, MS, 0.20, 0.56, 0.15, BLACK, sheen, PAPER, split=(0.38, 0.56))

    m._magpie_sculpt = magpie_sculpt
    m._magpie_props = wrap_props(m._magpie_props, None, magpie_add)

    def make_bull(seed=0):
        """The fiesta bull as one modelled mesh (same name, size and pivot as the old ball-and-stick bull)."""
        B, MZ, IV = m.BULL, m.BULL_MUZZLE, m.IVORY
        prims = []          # (prim, colour)
        P = lambda *a, c=B: prims.append((a, c))
        P("blob", (-0.25, 0, 1.0), (0.62, 0.38, 0.40), (0, 0, 0))                   # barrel
        P("blob", (-0.62, 0, 1.02), (0.30, 0.34, 0.34), (0, 0, 0))                  # haunch
        P("blob", (0.38, 0, 1.12), (0.42, 0.42, 0.46), (0, 0, 0))                   # massive shoulders
        P("blob", (0.30, 0, 1.45), (0.30, 0.24, 0.16), (0, 0, 0))                   # the morrillo hump
        P("limb", (0.55, 0, 1.25), (0.88, 0, 1.12), 0.30, 0.19)                     # thick neck
        P("blob", (0.95, 0, 1.12), (0.22, 0.19, 0.21), (0, 0, 0))                   # head
        P("limb", (0.98, 0, 1.10), (1.16, 0, 1.00), 0.15, 0.12, c=MZ)               # muzzle
        P("blob", (0.88, 0, 0.95), (0.14, 0.12, 0.08), (0, 0, 0))                   # dewlap
        for side in (-1, 1):
            P("limb", (0.95, 0.12 * side, 1.25), (1.0, 0.36 * side, 1.31), 0.05, 0.034, c=IV)        # horns
            P("limb", (1.0, 0.36 * side, 1.31), (1.14, 0.41 * side, 1.48), 0.034, 0.009, c=IV)
            P("blob", (0.86, 0.17 * side, 1.25), (0.05, 0.08, 0.03), (side * 30, 0, 0))              # ears
            for x, r in ((-0.55, 0.11), (0.45, 0.12)):
                P("limb", (x, 0.20 * side, 0.95), (x + 0.04, 0.21 * side, 0.52), r * 1.15, r * 0.62)  # upper leg
                P("limb", (x + 0.04, 0.21 * side, 0.52), (x + 0.07, 0.22 * side, 0.13), r * 0.55, r * 0.45)
                P("blob", (x + 0.1, 0.22 * side, 0.06), (0.09, 0.07, 0.06), (0, 0, 0), c=m.BLACK)    # hoof
        P("limb", (-0.85, 0, 1.18), (-1.0, 0, 0.62), 0.035, 0.02)                   # tail
        P("blob", (-1.01, 0, 0.58), (0.04, 0.04, 0.07), (0, 0, 0), c=m.BLACK)
        P("blob", (0.45, -0.40, 1.42), (0.05, 0.08, 0.08), (0, 0, 0), c=m.FLAMENCO)  # rosette
        shape = [(p[0],) + tuple(tuple(map(float, v)) if isinstance(v, tuple) else float(v) for v in p[1:]) for p, _ in prims]
        co, loops, starts, sizes = skin_arrays(tuple(shape))
        mesh = _from_arrays(f"Bull{seed}", co, loops, starts, sizes)
        # colour each vertex by the nearest piece
        d = np.stack([_prim_dist(pr, co) for pr in shape], axis=1)
        cols = np.array([c for _, c in prims], np.float32)[np.argmin(d, axis=1)]
        cols[:, 3] = 1.0
        for i, (_, c) in enumerate(prims):
            if c == IV:
                pass
        eye = []
        attr = mesh.color_attributes.new("Paint", "FLOAT_COLOR", "POINT")
        attr.data.foreach_set("color", cols.ravel())
        mesh.color_attributes.active_color = attr
        mesh.color_attributes.render_color_index = 0
        mesh.materials.append(m.fs.paint_material())
        obj = bpy.data.objects.new(f"Bull{seed}", mesh)
        bpy.context.collection.objects.link(obj)
        kit = m.tm.Parts()                                                           # eyes on top
        for side in (-1, 1):
            kit.blob((1.10, 0.13 * side, 1.17), (0.03, 0.035, 0.035), PAPER, {})
            kit.blob((1.125, 0.135 * side, 1.17), (0.012, 0.02, 0.022), INK, {})
        eyes_mesh = bpy.data.meshes.new("BullEyes")
        eyes_mesh.from_pydata(kit.verts, [], kit.faces)
        attr = eyes_mesh.color_attributes.new("Paint", "FLOAT_COLOR", "POINT")
        attr.data.foreach_set("color", kit.colours)
        eyes_mesh.color_attributes.active_color = attr
        eyes_mesh.polygons.foreach_set("use_smooth", [True] * len(eyes_mesh.polygons))
        eyes_mesh.materials.append(m.fs.paint_material())
        bm = bmesh.new()
        bm.from_mesh(mesh)
        bm.from_mesh(eyes_mesh)
        bm.to_mesh(mesh)
        bm.free()
        bpy.data.meshes.remove(eyes_mesh)
        return obj

    m.make_bull = make_bull


def _prim_dist(p, co):
    co = np.asarray(co, np.float32)
    if p[0] == "blob":
        _, loc, scale, rot = p
        R = np.array(_rot_matrix(rot), dtype=np.float32)
        return _ellipsoid_sdf(co, np.array(loc, np.float32), scale, R.T)
    _, a, b, r1, r2 = p
    return _roundcone_sdf(co, a, b, r1, r2)


UPGRADES = {"film4_shots": _film4, "film5_shots": _film5, "ice_kit": _kit}


# ================================================================ ROUND 2 ==
# Custom silhouettes for every main character: real torsos (ribcage, waist, pelvis), heads with brows,
# cheeks, chins and snouts, clothing with shape (skirts, sleeves, lapels, ruffs), chunky cartoon hands and
# wing-hands built from broad rounded feathers. Head centres, eye positions, bones and pivots are unchanged.

def _sides():
    return (1, -1)


def _arms(blob, limb, z, r=0.07, y0=0.20, hand=(0.055, 0.06, 0.045), taper=(0.88, 0.72)):
    for s in _sides():
        limb((0, y0 * s, z), (0, 0.48 * s, z), r, r * taper[0])
        limb((0, 0.48 * s, z), (0, 0.70 * s, z), r * taper[0], r * taper[1])
        if hand:
            blob((0, 0.76 * s, z), hand)


def _legs(blob, limb, r=0.09, y=0.10, top=0.88, foot=(0.14, 0.08, 0.055), knee=True, ankle=0.62):
    for s in _sides():
        yy = y * s
        limb((0, yy, top), (0, yy, 0.50), r, r * 0.82)
        limb((0, yy, 0.50), (0, yy, 0.13), r * 0.80, r * ankle)
        if knee:
            blob((0.015, yy, 0.50), (r * 0.80, r * 0.80, r * 0.85))
        if foot:
            blob((0.07, yy, 0.06), foot)


def _ruff(blob, c, rx, ry, n, size, droop=0.0, front_gap=0.0):
    """A ring of soft lobes round a neck or a collar."""
    for i in range(n):
        a = 2 * math.pi * i / n
        if front_gap and math.cos(a) > 1 - front_gap:
            continue
        blob((c[0] + rx * math.cos(a), c[1] + ry * math.sin(a), c[2] - droop * (1 + math.cos(a)) / 2), size)


def _feather_hand(blob, limb, z, y0=0.72, length=0.20, r=0.045, n=3, spread=0.06):
    """A wing-hand of broad rounded primaries: a padded base and n thick fingers with rounded ends."""
    for s in _sides():
        blob((0, (y0 + 0.04) * s, z), (0.07, 0.07, 0.045))
        for i in range(n):
            dx = (i - (n - 1) / 2) * spread
            a = (dx * 0.5, (y0 + 0.06) * s, z)
            b = (dx * 1.2, (y0 + 0.06 + length * (1 - 0.12 * abs(i - (n - 1) / 2))) * s, z - 0.012 * abs(i - (n - 1) / 2))
            limb(a, b, r, r * 0.70)


# ------------------------------------------------------------------ film 6 --
def _film6(m):
    SZ = m.SZ
    S = m.MEI_SHOULDER
    RUST, CREAM, PANDA_DARK, BLACK, WHITE = m.RUST, m.CREAM, m.PANDA_DARK, m.BLACK, m.WHITE
    AMBER, TAIL_BROWN, GOLD = m.AMBER, m.TAIL_BROWN, m.GOLD

    def mei_sculpt(blob, limb):
        blob((-0.03, 0, 0.74), (0.24, 0.24, 0.21))                 # round seat
        blob((0.05, 0, 0.84), (0.20, 0.21, 0.17))                  # tummy
        blob((0.0, 0, 0.98), (0.17, 0.20, 0.14))                   # chest
        blob((-0.03, 0, 1.06), (0.13, 0.22, 0.09))                 # shoulders
        limb((0.02, 0, 1.08), (0.04, 0, 1.24), 0.11, 0.11)         # thick fluffy neck
        blob((0.05, 0, 1.38), (0.18, 0.21, 0.17))                  # wide round head (unchanged)
        blob((-0.03, 0, 1.40), (0.15, 0.19, 0.15))                 # back of the skull
        limb((0.14, 0, 1.345), (0.255, 0, 1.335), 0.08, 0.05)       # short tapered muzzle
        blob((0.17, 0, 1.285), (0.06, 0.065, 0.035))                # chin
        for s in _sides():
            blob((0.10, 0.155 * s, 1.31), (0.09, 0.075, 0.085))     # white cheek fluff
            blob((0.04, 0.20 * s, 1.27), (0.06, 0.05, 0.06))        # ruff points
            limb((-0.01, 0.13 * s, 1.49), (-0.03, 0.19 * s, 1.61), 0.065, 0.02)   # pointed rounded ears
            blob((0.17, 0.075 * s, 1.475), (0.04, 0.055, 0.02))      # brow pads above the eyes
            limb((0, 0.16 * s, S), (0, 0.36 * s, S), 0.072, 0.062)
            limb((0, 0.36 * s, S), (0, 0.52 * s, S), 0.062, 0.052)
            blob((0.01, 0.575 * s, S), (0.058, 0.062, 0.05))         # mitten paw
            blob((0.05, 0.55 * s, S - 0.01), (0.03, 0.03, 0.028))   # thumb pad
            y = 0.10 * s
            limb((0, y, 0.66), (0, y, 0.40), 0.088, 0.072)          # chubby thigh
            limb((0, y, 0.40), (0, y, 0.12), 0.07, 0.058)
            blob((0.07, y, 0.05), (0.12, 0.075, 0.05))

    def mei_skip(kind, args, colour, w):
        return "Hips" in w and kind == "blob" and args[0][0] < -0.2      # the old bead tail

    def mei_add(kit):
        hips = {"Hips": 1.0}
        p = lambda u: (-0.22 - 0.42 * u, 0.0, 0.62 + 0.04 * u + 0.36 * u * u)
        n = 16
        for i in range(n):                                     # one smooth bushy tail (melts to a single form)
            u = i / (n - 1)
            r = 0.11 * (1 - 0.35 * u) * (0.9 + 0.25 * math.sin(math.pi * min(u * 1.3, 1)))
            kit.blob(p(u), (r * 0.9, r, r), RUST, hips)
        for u in (0.22, 0.44, 0.66):                           # cream rings
            r = 0.11 * (1 - 0.35 * u) * (0.9 + 0.25 * math.sin(math.pi * min(u * 1.3, 1))) + 0.01
            q, q2 = p(u), p(u + 0.02)
            d = Vector(q2) - Vector(q)
            ang = math.degrees(math.atan2(d.z, -d.x))
            kit.blob(q, (0.035, r, r), CREAM, hips, rotation=(0, -ang, 0))
        kit.blob(p(1.0), (0.075, 0.08, 0.08), PANDA_DARK, hips)   # dark tip

    m._mei_sculpt = mei_sculpt
    m._mei_props = wrap_props(m._mei_props, mei_skip, mei_add)

    def hong_sculpt(blob, limb):
        blob((0, 0, 0.86), (0.21, 0.23, 0.14))                     # hips under the robe
        blob((0.0, 0, 0.97), (0.17, 0.20, 0.08))                   # sash waist
        blob((0.04, 0, 1.12), (0.19, 0.22, 0.18))                  # ribcage
        blob((0.11, 0, 1.15), (0.13, 0.16, 0.14))                  # proud breast
        blob((0.0, 0, 1.29), (0.14, 0.25, 0.09))                   # shoulders
        limb((0, 0, 0.88), (0, 0, 0.62), 0.22, 0.29)               # flared robe skirt
        blob((0, 0, 0.60), (0.30, 0.31, 0.05))                     # rolled hem
        limb((0.04, 0, 1.30), (0.12, 0, 1.45), 0.072, 0.055)       # long S neck
        limb((0.12, 0, 1.45), (0.08, 0, 1.61), 0.055, 0.050)
        limb((0.08, 0, 1.61), (0.10, 0, 1.73), 0.050, 0.052)
        blob((0.10, 0, 1.79), (0.115, 0.09, 0.09))                 # head (unchanged)
        blob((0.15, 0, 1.765), (0.06, 0.065, 0.045))               # cheeks into the beak
        blob((0.13, 0, 1.85), (0.07, 0.075, 0.025))                # brow ridge (above the eyes)
        blob((0.03, 0, 1.79), (0.06, 0.06, 0.06))                  # back of the head
        for s in _sides():
            limb((0, 0.20 * s, SZ), (0, 0.46 * s, SZ), 0.085, 0.11)       # bell sleeves widening out
            limb((0, 0.46 * s, SZ), (0, 0.64 * s, SZ), 0.11, 0.15)
            blob((0, 0.64 * s, SZ), (0.15, 0.035, 0.15))                  # sleeve opening rim
        _feather_hand(blob, limb, SZ, y0=0.66, length=0.18, r=0.040, n=3, spread=0.055)
        for s in _sides():
            y = 0.09 * s
            limb((0, y, 0.62), (0, y, 0.40), 0.04, 0.032)                 # long thin legs
            blob((0.0, y, 0.40), (0.04, 0.04, 0.045))                     # the backward 'knee'
            limb((0, y, 0.40), (0, y, 0.08), 0.032, 0.026)
            for dy in (-0.05, 0.0, 0.05):
                limb((0, y, 0.05), (0.16, y + 1.5 * dy, 0.03), 0.024, 0.016)
            limb((0, y, 0.05), (-0.08, y, 0.03), 0.02, 0.014)

    m._hong_sculpt = hong_sculpt

    def bao_sculpt(blob, limb):
        blob((-0.02, 0, 0.86), (0.33, 0.37, 0.30))                 # wide pear hips
        blob((0.09, 0, 1.04), (0.32, 0.34, 0.27))                  # round belly
        blob((0.05, 0, 1.24), (0.24, 0.32, 0.15))                  # bosom
        blob((-0.06, 0, 1.33), (0.20, 0.34, 0.12))                 # rounded shoulders
        limb((0.02, 0, 1.38), (0.05, 0, 1.46), 0.16, 0.16)
        blob((0.06, 0, 1.58), (0.22, 0.24, 0.20))                  # head (unchanged)
        blob((-0.04, 0, 1.60), (0.18, 0.21, 0.17))
        limb((0.17, 0, 1.535), (0.255, 0, 1.52), 0.088, 0.072)     # short muzzle
        blob((0.20, 0, 1.465), (0.07, 0.08, 0.04))                 # chin
        for s in _sides():
            blob((0.15, 0.13 * s, 1.52), (0.10, 0.09, 0.08))        # round cheeks
            blob((0.23, 0.08 * s, 1.675), (0.035, 0.06, 0.02))      # brows
            limb((0, 0.22 * s, SZ), (0, 0.48 * s, SZ), 0.115, 0.10)
            limb((0, 0.48 * s, SZ), (0, 0.70 * s, SZ), 0.10, 0.09)
            blob((0, 0.76 * s, SZ), (0.09, 0.09, 0.08))             # paw
            y = 0.13 * s
            limb((0, y, 0.80), (0, y, 0.45), 0.14, 0.12)            # short thick legs
            limb((0, y, 0.45), (0, y, 0.13), 0.12, 0.105)
            blob((0.08, y, 0.06), (0.17, 0.10, 0.06))

    def bao_skip(kind, args, colour, w):
        return kind == "blob" and _near(args[0], (0.0, 0, 1.80))                # the bun: the toque replaces it

    def bao_add(kit):
        head, chest, spine, hips = {"Head": 1.0}, {"Chest": 1.0}, {"Spine": 1.0}, {"Hips": 1.0}
        TOQUE = (0.97, 0.97, 0.95, 1)
        kit.limb((0.0, 0, 1.74), (-0.01, 0, 1.86), 0.15, 0.155, TOQUE, head)        # chef's toque: band
        kit.blob((-0.01, 0, 1.92), (0.17, 0.17, 0.09), TOQUE, head)                  # puffed top
        for i in range(8):
            a = 2 * math.pi * i / 8
            kit.blob((-0.01 + 0.12 * math.cos(a), 0.12 * math.sin(a), 1.92), (0.08, 0.08, 0.085), TOQUE, head)   # pleats
        m.ring(kit, (0.05, 0, 0.99), 0.39, 0.35, 0.016, m.APRON_RED, spine, 20)        # apron waist tie
        kit.blob((-0.34, 0, 0.99), (0.04, 0.10, 0.05), m.APRON_RED, spine)          # bow at the back
        for sd in (1, -1):
            kit.limb((0.12, 0.16 * sd, 1.30), (-0.02, 0.10 * sd, 1.43), 0.014, 0.014, m.APRON_RED, chest)   # neck strap
            kit.blob((-0.38, 0.08 * sd, 0.94), (0.03, 0.05, 0.09), m.APRON_RED, spine, rotation=(25 * sd, 0, 0))
        kit.blob((0.405, 0, 0.86), (0.03, 0.13, 0.08), (0.62, 0.06, 0.06, 1), hips)  # apron pocket

    m._bao_sculpt = bao_sculpt
    m._bao_props = wrap_props(m._bao_props, bao_skip, bao_add)

    def jin_sculpt(blob, limb):
        blob((0, 0, 0.86), (0.17, 0.21, 0.14))                     # hips
        blob((0.02, 0, 1.01), (0.12, 0.15, 0.09))                  # fitted waist
        blob((0.02, 0, 1.16), (0.14, 0.19, 0.12))                  # ribcage
        blob((0.08, 0, 1.17), (0.09, 0.15, 0.08))                  # bust
        blob((-0.02, 0, 1.33), (0.17, 0.27, 0.09))                 # the barred tippet cape over the shoulders
        for i in range(11):                                        # its scalloped lower edge, round the back
            a = math.pi * (0.35 + 1.3 * i / 10)
            blob((0.16 * math.cos(a) - 0.03, 0.26 * math.sin(a), 1.26 - 0.02 * (1 + math.cos(a))), (0.06, 0.06, 0.05))
        limb((0, 0, 0.86), (0, 0, 0.46), 0.19, 0.14)               # qipao skirt narrowing to the knee
        limb((0, 0, 0.46), (0, 0, 0.31), 0.14, 0.17)               # small flare at the hem
        limb((0.02, 0, 1.34), (0.05, 0, 1.48), 0.06, 0.055)        # long slim neck, mandarin collar painted
        blob((0.04, 0, 1.40), (0.08, 0.075, 0.05))                 # high collar
        blob((0.07, 0, 1.57), (0.12, 0.10, 0.11))                  # head (unchanged)
        blob((0.12, 0, 1.53), (0.06, 0.07, 0.05))                  # cheeks into the beak
        blob((0.13, 0.0, 1.645), (0.05, 0.085, 0.02))              # brow
        for s in _sides():
            limb((0, 0.20 * s, SZ), (0, 0.46 * s, SZ), 0.06, 0.055)
            limb((0, 0.46 * s, SZ), (0, 0.66 * s, SZ), 0.055, 0.045)
            blob((0.0, 0.71 * s, SZ), (0.048, 0.05, 0.04))
            y = 0.09 * s
            limb((0, y, 0.42), (0, y, 0.12), 0.042, 0.035)
            blob((0.08, y, 0.05), (0.12, 0.06, 0.04))

    def jin_skip(kind, args, colour, w):
        return kind == "limb" and "Hips" in w and args[0][0] < -0.15            # the old stick tail

    def jin_add(kit):
        hips = {"Hips": 1.0}
        for k, (yaw, ln) in enumerate(((-14, 0.95), (-6, 1.10), (0, 1.20), (6, 1.10), (14, 0.95))):   # long tail fan
            yr = math.radians(yaw)
            p = lambda u: (-0.18 - ln * u * math.cos(yr), -ln * u * math.sin(yr), 0.93 - 0.70 * u + 0.10 * math.sin(math.pi * u))
            n = 9
            for i in range(n - 1):
                u0, u1 = i / (n - 1), (i + 1) / (n - 1)
                kit.limb(p(u0), p(u1), 0.038 * (1 - 0.6 * u0) + 0.01, 0.038 * (1 - 0.6 * u1) + 0.01, TAIL_BROWN, hips)
            for u in (0.2, 0.38, 0.56, 0.74, 0.9):
                q0, q1 = p(u - 0.012), p(u + 0.012)
                kit.limb(q0, q1, 0.038 * (1 - 0.6 * u) + 0.016, 0.038 * (1 - 0.6 * u) + 0.016, BLACK, hips)

    m._jin_sculpt = jin_sculpt
    m._jin_props = wrap_props(m._jin_props, jin_skip, jin_add)

    def weasel_sculpt(blob, limb):
        blob((-0.01, 0, 0.82), (0.17, 0.18, 0.14))                 # narrow hips
        limb((0, 0, 0.84), (0.05, 0, 1.24), 0.15, 0.15)            # long bendy body
        blob((0.07, 0, 1.18), (0.15, 0.17, 0.12))                  # chest
        blob((0.02, 0, 1.02), (0.12, 0.14, 0.10))                  # lean waist
        blob((0.0, 0, 1.29), (0.11, 0.21, 0.07))                   # shoulders
        limb((0.04, 0, 1.28), (0.08, 0, 1.43), 0.085, 0.075)       # long neck
        blob((0.07, 0, 1.50), (0.14, 0.12, 0.12))                  # head (unchanged)
        limb((0.14, 0, 1.49), (0.31, 0, 1.465), 0.075, 0.025)      # long pointed snout
        blob((0.15, 0, 1.44), (0.06, 0.06, 0.035))                 # jaw line
        for s in _sides():
            blob((0.10, 0.08 * s, 1.46), (0.05, 0.05, 0.04))        # cheeks
            blob((0.03, 0.10 * s, 1.61), (0.035, 0.045, 0.04))      # round ears
        _arms(blob, limb, SZ, r=0.06, hand=(0.05, 0.05, 0.045))
        for s in _sides():
            y = 0.09 * s
            limb((0, y, 0.84), (0.02, y, 0.50), 0.075, 0.06)
            limb((0.02, y, 0.50), (0, y, 0.13), 0.055, 0.04)
            blob((0.07, y, 0.06), (0.15, 0.08, 0.055))

    m._weasel_sculpt = weasel_sculpt

    def rabbit_sculpt(blob, limb):
        blob((0, 0, 0.84), (0.23, 0.24, 0.22))                     # round seat
        blob((0.07, 0, 0.98), (0.20, 0.22, 0.18))                  # round tummy
        blob((0.02, 0, 1.14), (0.16, 0.21, 0.12))                  # chest
        blob((-0.02, 0, 1.26), (0.12, 0.22, 0.07))
        limb((0.02, 0, 1.24), (0.04, 0, 1.32), 0.09, 0.09)
        blob((0.06, 0, 1.42), (0.15, 0.14, 0.15))                  # head (unchanged)
        blob((-0.03, 0, 1.44), (0.12, 0.12, 0.12))
        blob((0.18, 0, 1.38), (0.07, 0.08, 0.06))                  # muzzle
        blob((0.15, 0, 1.33), (0.05, 0.06, 0.035))                 # chin
        for s in _sides():
            blob((0.14, 0.075 * s, 1.36), (0.065, 0.06, 0.055))     # puffy cheeks
            limb((-0.01, 0.06 * s, 1.53), (-0.04, 0.09 * s, 1.72), 0.045, 0.058)   # long paddle ears
            limb((-0.04, 0.09 * s, 1.72), (-0.05, 0.12 * s, 1.90), 0.058, 0.035)
        _arms(blob, limb, SZ, r=0.062, hand=(0.05, 0.05, 0.05))
        for s in _sides():
            y = 0.10 * s
            limb((0, y, 0.86), (0, y, 0.50), 0.10, 0.075)          # strong hind thighs
            limb((0, y, 0.50), (0, y, 0.13), 0.07, 0.055)
            blob((0.11, y, 0.055), (0.21, 0.09, 0.055))            # big rabbit feet

    m._rabbit_sculpt = rabbit_sculpt


UPGRADES["film6_shots"] = _film6


# ------------------------------------------------------- character surface ---
_CHAR_MAT = {}


def character_material():
    """The vertex paint with a soft plush surface: fine fur/fabric micro-bump, a sheen on the edges and a
    gentle colour breakup, so bodies read as felt and feathers instead of smooth plastic."""
    mat = _CHAR_MAT.get("mat")
    if mat is not None:
        try:
            if bpy.data.materials.get(mat.name) == mat:
                return mat
        except ReferenceError:      # freed when a previous shot's data was removed
            pass
        _CHAR_MAT.clear()
    mat = bpy.data.materials.new("Character_Paint")
    mat.use_nodes = True
    t = mat.node_tree
    N, L = t.nodes, t.links
    bsdf = N.get("Principled BSDF")
    bsdf.inputs["Roughness"].default_value = 0.72
    for key, val in (("Sheen Weight", 0.55), ("Sheen Roughness", 0.35), ("Specular IOR Level", 0.35)):
        if key in bsdf.inputs:
            bsdf.inputs[key].default_value = val
    vc = N.new("ShaderNodeVertexColor"); vc.layer_name = "Paint"
    tc = N.new("ShaderNodeTexCoord")
    fine = N.new("ShaderNodeTexNoise"); fine.inputs["Scale"].default_value = 260.0; fine.inputs["Detail"].default_value = 3.0
    L.new(tc.outputs["Object"], fine.inputs["Vector"])
    streak = N.new("ShaderNodeMapping"); streak.inputs["Scale"].default_value = (60.0, 60.0, 260.0)
    L.new(tc.outputs["Object"], streak.inputs["Vector"])
    hair = N.new("ShaderNodeTexNoise"); hair.inputs["Scale"].default_value = 3.0; hair.inputs["Detail"].default_value = 2.0
    L.new(streak.outputs["Vector"], hair.inputs["Vector"])
    mix_h = N.new("ShaderNodeMath"); mix_h.operation = "ADD"
    L.new(fine.outputs["Fac"], mix_h.inputs[0]); L.new(hair.outputs["Fac"], mix_h.inputs[1])
    bump = N.new("ShaderNodeBump"); bump.inputs["Strength"].default_value = 0.22; bump.inputs["Distance"].default_value = 0.004
    L.new(mix_h.outputs[0], bump.inputs["Height"])
    L.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    big = N.new("ShaderNodeTexNoise"); big.inputs["Scale"].default_value = 9.0; big.inputs["Detail"].default_value = 2.0
    L.new(tc.outputs["Object"], big.inputs["Vector"])
    ramp = N.new("ShaderNodeMapRange")
    ramp.inputs["To Min"].default_value = 0.86; ramp.inputs["To Max"].default_value = 1.08
    L.new(big.outputs["Fac"], ramp.inputs["Value"])
    mul = N.new("ShaderNodeMix"); mul.data_type = "RGBA"; mul.blend_type = "MULTIPLY"
    mul.inputs["Factor"].default_value = 1.0
    L.new(vc.outputs["Color"], mul.inputs[6])
    comb = N.new("ShaderNodeCombineColor")
    for k in range(3):
        L.new(ramp.outputs["Result"], comb.inputs[k])
    L.new(comb.outputs["Color"], mul.inputs[7])
    L.new(mul.outputs[2], bsdf.inputs["Base Color"])
    _CHAR_MAT["mat"] = mat
    return mat


def _wrap_build_person(orig):
    if getattr(orig, "_models_lib", False):
        return orig

    def build_person(*a, **k):
        arm = orig(*a, **k)
        cm = character_material()
        for ob in arm.children:
            if ob.type == "MESH":
                for i, slot in enumerate(ob.material_slots):
                    if slot.material and slot.material.name.startswith(("Set_Paint", "Turkey_Paint")):
                        ob.material_slots[i].material = cm
        return arm
    build_person._models_lib = True
    return build_person


_install_r1 = install


def install(*modules):
    _install_r1(*modules)
    import sys
    for m in [sys.modules.get("ice_kit")] + list(modules):
        if m is not None and hasattr(m, "build_person"):
            m.build_person = _wrap_build_person(m.build_person)


# ------------------------------------------------------------- film 5, r2 ---
def _film5_r2(m):
    _film5(m)
    SZ = m.SZ
    FLAMENCO, PAPER, INK = m.FLAMENCO, m.PAPER, m.INK

    def ines_sculpt(blob, limb):
        blob((0, 0, 0.92), (0.15, 0.18, 0.12))                     # pelvis
        blob((0.02, 0, 1.05), (0.10, 0.13, 0.09))                  # dancer's waist
        blob((0.02, 0, 1.17), (0.12, 0.16, 0.11))                  # ribcage
        blob((0.08, 0, 1.17), (0.08, 0.14, 0.075))                 # bust
        blob((-0.01, 0, 1.30), (0.10, 0.23, 0.065))                # slim square shoulders
        limb((0.0, 0, 1.33), (0.02, 0, 1.48), 0.052, 0.048)        # long neck
        blob((0.03, 0, 1.60), (0.14, 0.15, 0.13))                  # head (unchanged)
        blob((-0.04, 0, 1.62), (0.11, 0.13, 0.11))                 # back of the skull
        limb((0.09, 0, 1.565), (0.19, 0, 1.55), 0.07, 0.045)       # lynx muzzle
        blob((0.13, 0, 1.505), (0.05, 0.06, 0.03))                 # chin
        blob((0.13, 0, 1.705), (0.05, 0.11, 0.025))                # brow
        for s in _sides():
            for dz, dy, ln in ((0.0, 0.0, 1.0), (-0.05, 0.02, 0.85), (0.05, -0.01, 0.7)):
                limb((0.03, (0.10 + dy) * s, 1.54 + dz), (0.04, (0.21 + dy) * s, 1.47 + dz * 1.4), 0.05 * ln, 0.012)   # cheek ruff points
            limb((-0.01, 0.075 * s, 1.69), (-0.03, 0.115 * s, 1.84), 0.055, 0.012)   # tall pointed ears
            limb((0, 0.20 * s, SZ), (0, 0.48 * s, SZ), 0.05, 0.045)
            limb((0, 0.48 * s, SZ), (0, 0.70 * s, SZ), 0.045, 0.036)
            blob((0, 0.76 * s, SZ), (0.045, 0.055, 0.04))
            y = 0.095 * s
            limb((0, y, 0.88), (0, y, 0.50), 0.07, 0.055)
            limb((0, y, 0.50), (0, y, 0.13), 0.055, 0.038)
            blob((0.06, y, 0.06), (0.12, 0.06, 0.05))

    def ines_skip(kind, args, colour, w):
        return kind == "blob" and "Hips" in w and tuple(colour) == tuple(FLAMENCO) and args[0][2] < 0.95   # old skirt bell

    def ines_add(kit):
        hips = {"Hips": 1.0}
        kit.limb((0, 0, 0.92), (0, 0, 0.62), 0.17, 0.25, FLAMENCO, hips)          # fitted over the hip, then flaring
        tiers = ((0.64, 0.43, 0.25, 0.37), (0.46, 0.28, 0.33, 0.46), (0.30, 0.13, 0.41, 0.55))
        DEEP = (0.66, 0.02, 0.06, 1)
        for k, (z0, z1, r0, r1) in enumerate(tiers):                                # three tiered flounces (alternate shades
            kit.limb((0, 0, z0), (0, 0, z1), r0, r1, DEEP if k == 1 else FLAMENCO, hips)   # so each tier keeps its edge)
        for z0, z1, r0, r1 in tiers:                                                # wavy white frill at each hem
            n = 28
            pts = []
            for i in range(n + 1):
                a = 2 * math.pi * i / n
                rr = r1 + 0.045
                pts.append((rr * math.cos(a), rr * math.sin(a), z1 + 0.03 + 0.025 * math.sin(6 * a)))
            for p0, p1 in zip(pts, pts[1:]):
                kit.limb(p0, p1, 0.03, 0.03, PAPER, hips)
            for i in range(n):                                                      # the ruffle itself: a flared
                a = 2 * math.pi * (i + 0.5) / n                                    # scalloped lip above the frill
                kit.blob(((r1 + 0.02) * math.cos(a), (r1 + 0.02) * math.sin(a), z1 + 0.07), (0.06, 0.06, 0.05),
                         DEEP, hips)
        for z, r, k in ((0.75, 0.215, 9), (0.55, 0.30, 13), (0.38, 0.39, 15), (0.22, 0.48, 17)):
            for i in range(k):
                a = 2 * math.pi * (i + 0.5) / k
                kit.blob((r * math.cos(a), r * math.sin(a), z), (0.028, 0.028, 0.028), PAPER, hips)

    m._ines_sculpt = ines_sculpt
    m._ines_props = wrap_props(m._ines_props, ines_skip, ines_add)

    def toro_sculpt(blob, limb):
        blob((0, 0, 0.92), (0.25, 0.29, 0.19))                     # hips
        blob((0.10, 0, 1.06), (0.30, 0.31, 0.23))                  # proud belly
        blob((0.08, 0, 1.24), (0.27, 0.36, 0.19))                  # barrel chest
        blob((-0.02, 0, 1.31), (0.21, 0.42, 0.14))                 # massive shoulders
        blob((-0.12, 0, 1.43), (0.19, 0.27, 0.15))                 # the morrillo hump
        limb((0.02, 0, 1.36), (0.07, 0, 1.52), 0.17, 0.15)         # thick neck
        blob((0.08, 0, 1.60), (0.16, 0.17, 0.14))                  # head (unchanged)
        blob((0.25, 0, 1.53), (0.12, 0.15, 0.10))                  # broad muzzle
        blob((0.33, 0, 1.53), (0.06, 0.12, 0.08))                  # squared nose pad
        blob((0.19, 0, 1.70), (0.06, 0.16, 0.035))                 # heavy brow
        for s in _sides():
            blob((0.17, 0.12 * s, 1.50), (0.08, 0.07, 0.07))        # jowls
            blob((0.04, 0.18 * s, 1.63), (0.04, 0.08, 0.03), (0, 0, 15 * s))   # ears out sideways
        _arms(blob, limb, SZ, r=0.105, y0=0.24, hand=(0.07, 0.075, 0.065))
        _legs(blob, limb, r=0.11, y=0.12, foot=(0.14, 0.09, 0.06))

    def toro_add(kit):
        chest = {"Chest": 1.0}
        GOLD = m.GOLD
        for s, n in ((1, "L"), (-1, "R")):
            up = {"UpperArm_" + n: 1.0}
            kit.blob((0.0, 0.33 * s, SZ + 0.085), (0.12, 0.10, 0.045), m.EMERALD, up)     # hombreras: shoulder boards
            for i in range(7):                                                            # gold fringe hanging off them
                x = -0.09 + 0.03 * i
                kit.limb((x, 0.42 * s, SZ + 0.07), (x, 0.43 * s, SZ - 0.01), 0.013, 0.010, GOLD, up)
            kit.blob((0.25, 0.15 * s, 1.30), (0.03, 0.06, 0.12), m.EMERALD, chest, rotation=(18 * s, 0, 0))   # jacket lapels

    m._toro_sculpt = toro_sculpt
    m._toro_props = wrap_props(m._toro_props, None, toro_add)

    def buitre_sculpt(blob, limb):
        blob((-0.04, 0, 0.92), (0.22, 0.26, 0.18))
        blob((0.05, 0, 1.08), (0.24, 0.27, 0.22))                  # pot belly in a waistcoat
        blob((-0.12, 0, 1.28), (0.21, 0.30, 0.17))                 # hunched back
        blob((0.0, 0, 1.28), (0.17, 0.29, 0.10))                   # shoulders, rolled forward
        _ruff(blob, (-0.01, 0, 1.39), 0.15, 0.17, 12, (0.075, 0.075, 0.06), droop=0.04)   # the fluffy ruff collar
        blob((-0.01, 0, 1.38), (0.14, 0.16, 0.07))
        limb((0.04, 0, 1.40), (0.14, 0, 1.56), 0.042, 0.036)       # bare neck craned forward
        blob((0.16, 0, 1.65), (0.13, 0.10, 0.11))                  # small bald head
        blob((0.22, 0, 1.72), (0.05, 0.09, 0.025))                 # scowling brow
        blob((0.20, 0, 1.60), (0.06, 0.07, 0.04))                  # cheeks into the beak
        _arms(blob, limb, SZ, r=0.09, y0=0.22, hand=None, taper=(0.88, 0.68))
        _feather_hand(blob, limb, SZ, y0=0.70, length=0.22, r=0.045, n=4, spread=0.05)
        for s in _sides():
            y = 0.11 * s
            limb((0, y, 0.88), (0, y, 0.56), 0.085, 0.07)          # feathered 'trousers'
            blob((0.0, y, 0.56), (0.08, 0.075, 0.06))
            limb((0, y, 0.52), (0, y, 0.13), 0.04, 0.034)
            for dy in (-0.045, 0.0, 0.045):
                limb((0.0, y, 0.06), (0.15, y + 1.6 * dy, 0.04), 0.035, 0.018)

    m._buitre_sculpt = buitre_sculpt


# ------------------------------------------------------------- film 4, r2 ---
def _film4_r2(m):
    _film4(m)
    SZ, DS = m.SZ, m.DUCK_SHOULDER
    ORANGE, BLACK = m.ORANGE, m.BLACK

    duck_body = m._duck_sculpt

    def duck_sculpt(blob, limb):
        def keep_blob(loc, scale, rot=(0, 0, 0)):
            blob(loc, scale, rot)

        def keep_limb(a, b, r1, r2):
            if abs(a[2] - DS) < 0.01 and abs(b[2] - DS) < 0.01:
                return                                          # the old stick wing-arms
            limb(a, b, r1, r2)
        duck_body(keep_blob, keep_limb)
        limb((-0.12, 0, 0.92), (-0.42, 0, 1.06), 0.20, 0.05)     # teardrop: body tapering up into the tail
        blob((0.14, 0, 0.98), (0.17, 0.22, 0.19))                # plump breast pushed forward
        blob((0.14, 0, 1.545), (0.06, 0.12, 0.025))              # brow
        blob((0.0, 0, 0.78), (0.28, 0.31, 0.24))                 # pear: wide low belly
        for s in _sides():
            limb((0, 0.17 * s, DS), (0, 0.40 * s, DS), 0.08, 0.065)        # wing arm
            limb((0, 0.40 * s, DS), (0, 0.56 * s, DS), 0.065, 0.05)
            for i in range(7):                                             # the wing paddle: broad, flat, facing forward
                y = 0.27 + 0.045 * i
                h = 0.115 - 0.009 * i
                blob((-0.02, y * s, DS - h * 0.35), (0.045, 0.05, h))
            blob((-0.02, 0.60 * s, DS - 0.03), (0.04, 0.07, 0.06))         # rounded wing tip
    m._duck_sculpt = duck_sculpt
    duck_props = m._duck_props

    def duck_wing_props(kit):
        class NoWing:                      # run the round-1 props but drop the thin feather_wing feathers
            def __init__(self, k):
                self.k = k

            def feather(self, *a, **k):
                pass

            def __getattr__(self, n):
                return getattr(self.k, n)
        duck_props(NoWing(kit))
        GREY, DARK, BLUE, WHITE = (0.46, 0.44, 0.40, 1), (0.30, 0.28, 0.26, 1), m.SPECULUM, (0.97, 0.97, 0.95, 1)
        for s, n in ():
            w = arm_weights(n, (0.40, 0.58))
            for i in range(8):                                 # the wing blade hanging below the arm, facing forward
                y = (0.22 + 0.05 * i) * s
                depth = 0.20 - 0.012 * i
                kit.blob((-0.03, y, DS - depth * 0.45), (0.035, 0.05, depth * 0.55), GREY, w((0, y, DS)))
            for i in range(7):                                 # rounded feather scallops along the trailing edge
                y = (0.24 + 0.055 * i) * s
                depth = 0.20 - 0.013 * i
                kit.blob((-0.035, y, DS - depth * 0.95), (0.03, 0.035, 0.05), DARK, w((0, y, DS)))
            for i in range(3):                                 # the blue speculum band edged in white
                y = (0.40 + 0.045 * i) * s
                kit.blob((-0.0, y, DS - 0.10), (0.03, 0.03, 0.04), BLUE, w((0, y, DS)))
            m.ring(kit, (0.0, 0.445 * s, DS - 0.10), 0.032, 0.085, 0.006, WHITE, w((0, 0.445 * s, DS)), 12)
            hand = {"Hand_" + n: 1.0}
            for k, (dz, ln) in enumerate(((0.03, 0.16), (-0.01, 0.20), (-0.05, 0.17))):   # three chunky primaries at the tip
                kit.limb((0.0, 0.56 * s, DS + dz * 0.5), (-0.02, (0.56 + ln) * s, DS + dz), 0.04, 0.026, DARK, hand)

    lanyard = (0.15, 0.30, 0.85, 1)

    def duck_skip2(kind, args, colour, w):
        if tuple(colour) == lanyard and "Spine" in w:
            return True                                         # the lanyard ring (the new breast fills it)
        return "Spine" in w and kind == "blob" and args[0][0] > 0.25    # the ID card that would sink into the breast

    m._duck_props = wrap_props(duck_wing_props, duck_skip2, None)

    eagle_body = m._eagle_sculpt

    def eagle_sculpt(blob, limb):
        def keep_limb(a, b, r1, r2):
            if abs(b[1]) > 0.80:
                return                                          # the old needle primaries
            limb(a, b, r1, r2)

        def keep_blob(loc, scale, rot=(0, 0, 0)):
            if abs(loc[1]) > 0.75:
                return
            blob(loc, scale, rot)
        eagle_body(keep_blob, keep_limb)
        blob((0.03, 0, 1.00), (0.20, 0.23, 0.12))                # waist
        blob((0.12, 0, 1.20), (0.17, 0.25, 0.17))                # pecs
        blob((0.0, 0, 1.30), (0.18, 0.33, 0.12))                 # square shoulders
        blob((0.12, 0, 1.70), (0.07, 0.13, 0.035))               # heavy brow ridge
        blob((0.08, 0, 1.56), (0.09, 0.12, 0.06))                # cheeks
        for s in _sides():
            limb((-0.08, 0.04 * s, 1.63), (-0.20, 0.08 * s, 1.52), 0.06, 0.018)   # nape feathers
            limb((-0.10, 0.09 * s, 1.58), (-0.19, 0.13 * s, 1.47), 0.05, 0.015)
        _feather_hand(blob, limb, SZ, y0=0.70, length=0.20, r=0.042, n=3, spread=0.055)

    m._eagle_sculpt = eagle_sculpt

    def eagle_add(kit):
        chest = {"Chest": 1.0}
        for s in _sides():
            kit.blob((0.27, 0.12 * s, 1.24), (0.025, 0.05, 0.15), m.SUIT_BLACK, chest, rotation=(16 * s, 0, 0))   # jacket lapels
        kit.blob((0.30, -0.12, 1.30), (0.012, 0.03, 0.025), (0.97, 0.97, 0.95, 1), chest)              # pocket square

    m._eagle_props = wrap_props(m._eagle_props, None, eagle_add)

    pres_body = m._pres_sculpt

    def pres_sculpt(blob, limb):
        pres_body(blob, limb)
        blob((0.10, 0, 1.12), (0.22, 0.26, 0.2))                 # the belly over the belt
        blob((0.11, 0, 1.655), (0.04, 0.11, 0.022))              # brow
        limb((0.115, 0, 1.62), (0.155, 0, 1.575), 0.022, 0.03)   # a proper nose
        for s in _sides():
            blob((0.08, 0.08 * s, 1.535), (0.05, 0.045, 0.05))    # jowls
            blob((0.0, 0.125 * s, 1.60), (0.025, 0.02, 0.04))     # ears

    m._pres_sculpt = pres_sculpt

    def pres_add(kit):
        chest = {"Chest": 1.0}
        for s in _sides():
            kit.blob((0.25, 0.12 * s, 1.25), (0.025, 0.05, 0.16), m.NAVY, chest, rotation=(14 * s, 0, 0))   # lapels

    m._pres_props = wrap_props(m._pres_props, None, pres_add)


UPGRADES["film5_shots"] = _film5_r2
UPGRADES["film4_shots"] = _film4_r2
