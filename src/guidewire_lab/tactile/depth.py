"""TacMap-style 60x60 depth sensing against a live Newton VBD wire.

Taxel locations and frames come from the existing ten-pad WujiHand binding.
The deforming wire is queried from its live VBD centerline as a chain of capsules.
Distances are metric ray-to-wire distances; a separate hit mask distinguishes
no hit from a ray that starts on the wire surface. This is geometry sensing, not
pressure estimation.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import warp as wp


@wp.func
def _ray_sphere(ro: wp.vec3, rd: wp.vec3, center: wp.vec3, radius: float) -> float:
    oc = ro - center
    b = wp.dot(oc, rd)
    c = wp.dot(oc, oc) - radius * radius
    h = b * b - c
    if h < 0.0:
        return -1.0
    t = -b - wp.sqrt(h)
    if t < 0.0:
        t = -b + wp.sqrt(h)
    return t


@wp.func
def _ray_capsule(ro: wp.vec3, rd: wp.vec3, pa: wp.vec3, pb: wp.vec3, radius: float) -> float:
    ba = pb - pa
    baba = wp.dot(ba, ba)
    if baba < 1.0e-16:
        return _ray_sphere(ro, rd, pa, radius)

    # A ray beginning inside the capsule is a valid zero-distance contact.
    u0 = wp.clamp(wp.dot(ro - pa, ba) / baba, 0.0, 1.0)
    d0 = ro - (pa + u0 * ba)
    if wp.dot(d0, d0) <= radius * radius:
        return 0.0

    oa = ro - pa
    bard = wp.dot(ba, rd)
    baoa = wp.dot(ba, oa)
    rdoa = wp.dot(rd, oa)
    oaoa = wp.dot(oa, oa)
    aa = baba - bard * bard
    best = 1.0e30
    if aa > 1.0e-12:
        bb = baba * rdoa - baoa * bard
        cc = baba * oaoa - baoa * baoa - radius * radius * baba
        hh = bb * bb - aa * cc
        if hh >= 0.0:
            t = (-bb - wp.sqrt(hh)) / aa
            y = baoa + t * bard
            if t >= 0.0 and y >= 0.0 and y <= baba:
                best = t
    t0 = _ray_sphere(ro, rd, pa, radius)
    t1 = _ray_sphere(ro, rd, pb, radius)
    if t0 >= 0.0 and t0 < best:
        best = t0
    if t1 >= 0.0 and t1 < best:
        best = t1
    if best < 1.0e29:
        return best
    return -1.0


@wp.kernel
def _cast_capsule_chain(
    origins: wp.array(dtype=wp.vec3),
    directions: wp.array(dtype=wp.vec3),
    seg_a: wp.array(dtype=wp.vec3),
    seg_b: wp.array(dtype=wp.vec3),
    radius: float,
    max_distance: float,
    distances: wp.array(dtype=wp.float32),
    hit_mask: wp.array(dtype=wp.int32),
):
    i = wp.tid()
    ro = origins[i]
    rd = directions[i]
    best = max_distance + 1.0e-8
    for j in range(seg_a.shape[0]):
        t = _ray_capsule(ro, rd, seg_a[j], seg_b[j], radius)
        if t >= 0.0 and t <= max_distance and t < best:
            best = t
    if best <= max_distance:
        distances[i] = best
        hit_mask[i] = 1
    else:
        # TacMap-compatible no-return value; use hit_mask to distinguish it
        # from a true zero-distance contact.
        distances[i] = 0.0
        hit_mask[i] = 0


def cast_capsule_chain(origins_m, directions, segments_m, radius_m=0.000445,
                       max_distance_m=0.015, device="cuda:0"):
    """Ray-query one pad against capsule segments. Returns flat distance and hit arrays."""
    wp.init()
    origins = np.asarray(origins_m, dtype=np.float32).reshape(-1, 3)
    directions = np.asarray(directions, dtype=np.float32).reshape(-1, 3)
    segments = np.asarray(segments_m, dtype=np.float32).reshape(-1, 2, 3)
    if origins.shape != directions.shape:
        raise ValueError("origins and directions must have the same (N,3) shape")
    if not np.isfinite(origins).all() or not np.isfinite(directions).all():
        raise ValueError("non-finite taxel geometry")
    norms = np.linalg.norm(directions, axis=1)
    if np.any(norms < 1.0e-8):
        raise ValueError("taxel direction has zero length")
    directions = directions / norms[:, None]
    if len(segments) == 0:
        return np.zeros(len(origins), np.float32), np.zeros(len(origins), bool)
    if not np.isfinite(segments).all() or radius_m <= 0 or max_distance_m <= 0:
        raise ValueError("invalid wire geometry or query range")
    a = np.ascontiguousarray(segments[:, 0, :])
    b = np.ascontiguousarray(segments[:, 1, :])
    dev = str(device)
    wp_origins = wp.array(np.ascontiguousarray(origins), dtype=wp.vec3, device=dev)
    wp_dirs = wp.array(np.ascontiguousarray(directions), dtype=wp.vec3, device=dev)
    wp_a = wp.array(a, dtype=wp.vec3, device=dev)
    wp_b = wp.array(b, dtype=wp.vec3, device=dev)
    wp_dist = wp.empty(len(origins), dtype=wp.float32, device=dev)
    wp_hit = wp.empty(len(origins), dtype=wp.int32, device=dev)
    wp.launch(_cast_capsule_chain, dim=len(origins), inputs=[wp_origins, wp_dirs,
        wp_a, wp_b, float(radius_m), float(max_distance_m)], outputs=[wp_dist, wp_hit], device=dev)
    wp.synchronize_device(dev)
    return wp_dist.numpy(), wp_hit.numpy().astype(bool)


def load_pad_geometry(binding_path, surface_path, stage):
    """Load the project's ten 60x60 taxel grids and transform them to USD world space."""
    from pxr import UsdGeom
    binding = json.loads(Path(binding_path).read_text(encoding="utf-8"))
    with np.load(surface_path, allow_pickle=False) as src:
        names = src["pad_names"].astype(str)
        positions = src["positions_body_m"]
        frames = src["frames_body"]
    pads = []
    cache = UsdGeom.XformCache()
    for i, pad in enumerate(binding["pads"]):
        if names[i] != pad["name"]:
            raise ValueError(f"surface order mismatch at pad {i}: {names[i]} != {pad['name']}")
        if positions[i].shape != (3600, 3) or frames[i].shape != (3600, 3, 3):
            raise ValueError(f"expected 60x60 taxel data for {pad['name']}")
        prim = stage.GetPrimAtPath(pad["source_prim_path"])
        if not prim or not prim.IsValid():
            raise ValueError(f"missing fingertip prim: {pad['source_prim_path']}")
        T = np.asarray(cache.GetLocalToWorldTransform(prim), dtype=np.float64)
        p_local = positions[i]
        # frames are [normal, U, V] in the compiled fingertip-body frame.
        n_local = frames[i, :, 0, :]
        p_world = (np.c_[p_local, np.ones(len(p_local))] @ T)[:, :3]
        n_world = n_local @ T[:3, :3]
        n_world /= np.maximum(np.linalg.norm(n_world, axis=1, keepdims=True), 1.0e-12)
        pads.append({"name": pad["name"], "positions_world_m": p_world.astype(np.float32),
                     "normals_world": n_world.astype(np.float32),
                     "center_world_m": p_world.mean(axis=0).astype(np.float32),
                     "patch_radius_m": float(np.max(np.linalg.norm(p_world-p_world.mean(axis=0), axis=1)))})
    if len(pads) != 10:
        raise ValueError(f"expected 10 fingertip arrays, got {len(pads)}")
    return pads


class Tacmap60:
    """Ten-pad TacMap-style depth reader driven by live Newton VBD centerline points."""
    def __init__(self, pads, *, device="cuda:0", wire_radius_m=0.000445,
                 max_distance_m=0.015):
        if len(pads) != 10:
            raise ValueError("Tacmap60 requires ten pads")
        self.pads = pads
        self.device = device
        self.wire_radius_m = float(wire_radius_m)
        self.max_distance_m = float(max_distance_m)
        self.pad_names = [p["name"] for p in pads]

    def update(self, wire_points_world_m):
        """Return distance_along_normal_m and hit_mask, each shaped (10,60,60).

        wire_points_world_m must be the current VBD rod endpoints in SI meters,
        not the USD display curve or a cached trajectory.
        """
        wire = np.asarray(wire_points_world_m, dtype=np.float32).reshape(-1, 3)
        if len(wire) < 2 or not np.isfinite(wire).all():
            raise ValueError("live Newton VBD centerline must contain finite points")
        all_dist = np.zeros((10, 3600), dtype=np.float32)
        all_hit = np.zeros((10, 3600), dtype=bool)
        a_all, b_all = wire[:-1], wire[1:]
        mids = 0.5 * (a_all + b_all)
        half_lengths = 0.5 * np.linalg.norm(b_all-a_all, axis=1)
        for i, pad in enumerate(self.pads):
            center = pad["center_world_m"]
            # Conservative spatial cull: retain any segment whose capsule could
            # enter the pad's max-distance query sphere.
            keep = np.linalg.norm(mids-center[None, :], axis=1) <= (
                pad["patch_radius_m"] + self.max_distance_m + half_lengths + self.wire_radius_m)
            segs = np.stack([a_all[keep], b_all[keep]], axis=1)
            d, h = cast_capsule_chain(pad["positions_world_m"], pad["normals_world"],
                segs, radius_m=self.wire_radius_m, max_distance_m=self.max_distance_m,
                device=self.device)
            all_dist[i] = d
            all_hit[i] = h
        return {"pad_names": self.pad_names,
                "distance_along_normal_m": all_dist.reshape(10, 60, 60),
                "hit_mask": all_hit.reshape(10, 60, 60)}
