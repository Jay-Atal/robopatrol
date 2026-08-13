"""map_optimize.py — global pose-graph optimization of the tag map (offline).

The live builder chains greedily off one origin, so error accumulates and never
closes. This instead uses EVERY co-visibility as a relative-pose constraint:

    a frame that sees tags a and b  =>  measured relative  Z_ab = inv(T_cam_a) . T_cam_b
    ("where b sits relative to a"), weighted by how well each was seen.

All such measurements over the whole session are aggregated per tag-pair into one
weighted edge, then we solve for the tag poses X_i that best satisfy all edges:

    minimize  sum_edges  w * || Log( Z_ab^-1 . (X_a^-1 . X_b) ) ||^2     (SE(2))

One tag is anchored to fix the gauge. Loop closures (a pair seen again after a
traverse) tie the graph shut and redistribute drift — the thing greedy chaining
cannot do. Gauss-Newton with light damping; numeric Jacobians (only ~N tags).

Input: a sightings JSONL from tag_view --log (one line per multi-tag frame):
    {"tags": [[id, x, y, yaw, margin], ...]}     # x,y,yaw = T_cam_tag SE(2)

Usage:
  ../sentry-mvp/.venv/bin/python map_optimize.py --log sightings.jsonl --out tag_map.json
  ../sentry-mvp/.venv/bin/python map_optimize.py            # self-test (no args)
"""

from __future__ import annotations

import argparse
import itertools
import json
import math

import numpy as np

from localization import (
    TagMap, se2_matrix, se2_inv, se2_compose, se2_from_matrix, wrap_angle,
)


def quality(x, y, margin):
    """Trust of one sighting: close + centered + high-margin. Mirrors tag_view."""
    rng = math.hypot(x, y)
    bearing = abs(math.atan2(y, x))
    return min(margin / 25.0, 2.0) * (1.0 / max(rng, 0.4) ** 2) * math.cos(min(bearing, math.pi / 2)) ** 2


# --- edge aggregation -------------------------------------------------------

def build_edges(frames):
    """frames: list of [(id, x, y, yaw, margin), ...]. Returns dict (a,b)->(Z_se2, w).

    Z is the weighted-mean relative pose a->b; w the total weight. a<b canonical."""
    acc = {}   # (a,b) -> [sx, sy, ssin, scos, sw]
    for tags in frames:
        by_id = {t[0]: t for t in tags}
        for a, b in itertools.combinations(sorted(by_id), 2):
            ta, tb = by_id[a], by_id[b]
            Ta = se2_matrix(ta[1], ta[2], ta[3])
            Tb = se2_matrix(tb[1], tb[2], tb[3])
            rx, ry, ryaw = se2_from_matrix(se2_compose(se2_inv(Ta), Tb))  # a->b
            w = quality(ta[1], ta[2], ta[4]) * quality(tb[1], tb[2], tb[4])
            s = acc.setdefault((a, b), [0.0, 0.0, 0.0, 0.0, 0.0])
            s[0] += rx * w; s[1] += ry * w
            s[2] += math.sin(ryaw) * w; s[3] += math.cos(ryaw) * w; s[4] += w
    edges = {}
    for (a, b), s in acc.items():
        if s[4] <= 0:
            continue
        Z = se2_matrix(s[0] / s[4], s[1] / s[4], math.atan2(s[2], s[3]))
        edges[(a, b)] = (Z, s[4])
    return edges


# --- initialization: spanning tree from the most-connected tag --------------

def init_poses(edges, anchor):
    poses = {anchor: np.zeros(3)}
    changed = True
    while changed:
        changed = False
        for (a, b), (Z, w) in edges.items():
            if a in poses and b not in poses:
                Xb = se2_compose(se2_matrix(*poses[a]), Z)
                poses[b] = np.array(se2_from_matrix(Xb)); changed = True
            elif b in poses and a not in poses:
                Xa = se2_compose(se2_matrix(*poses[b]), se2_inv(Z))
                poses[a] = np.array(se2_from_matrix(Xa)); changed = True
    return poses


# --- Gauss-Newton -----------------------------------------------------------

def _edge_residual(pa, pb, Z):
    rel = np.array(se2_from_matrix(se2_compose(se2_inv(se2_matrix(*pa)), se2_matrix(*pb))))
    zx, zy, zyaw = se2_from_matrix(Z)
    return np.array([rel[0] - zx, rel[1] - zy, wrap_angle(rel[2] - zyaw)])


def _num_jac(f, p, eps=1e-6):
    J = np.zeros((3, 3))
    for i in range(3):
        dp = p.copy(); dp[i] += eps
        J[:, i] = (f(dp) - f(p)) / eps
    return J


def _pos_resnorm(poses, a, b, Z):
    r = _edge_residual(poses[a], poses[b], Z)
    return math.hypot(r[0], r[1])


def optimize(edges, anchor, iters=40, damping=1e-3, huber=0.15, reject_mult=3.0, reject_every=8):
    """Robust pose-graph GN: Huber kernel down-weights high-residual edges (AprilTag
    pose-ambiguity flips), and every `reject_every` iters edges with residual > reject_mult
    x median are dropped (PCM-lite) — but never the last edge of a tag, so all tags survive.
    ~5.5x more consistent than plain least-squares on ambiguity-heavy data."""
    import statistics
    edges = dict(edges)                       # working copy (rejection prunes it)
    poses = init_poses(edges, anchor)
    free = [t for t in sorted(poses) if t != anchor]
    idx = {t: k for k, t in enumerate(free)}
    n = len(free)
    if n == 0:
        return poses, 0.0, 0.0

    def total_err(es):
        e = 0.0
        for (a, b), (Z, w) in es.items():
            e += w * float(np.sum(_edge_residual(poses[a], poses[b], Z) ** 2))
        return e

    err0 = total_err(edges)
    for it in range(iters):
        # periodic outlier-edge rejection (keep >=1 edge per tag)
        if it > 0 and it % reject_every == 0 and len(edges) > n:
            norms = {k: _pos_resnorm(poses, k[0], k[1], edges[k][0]) for k in edges}
            thresh = max(reject_mult * statistics.median(norms.values()), 0.2)
            deg = {}
            for (a, b) in edges:
                deg[a] = deg.get(a, 0) + 1; deg[b] = deg.get(b, 0) + 1
            kept = {}
            for k, v in edges.items():
                a, b = k
                if norms[k] > thresh and deg[a] > 1 and deg[b] > 1:
                    deg[a] -= 1; deg[b] -= 1          # drop this outlier edge
                else:
                    kept[k] = v
            edges = kept

        H = np.zeros((3 * n, 3 * n)); g = np.zeros(3 * n)
        for (a, b), (Z, w) in edges.items():
            pa, pb = poses[a], poses[b]
            r = _edge_residual(pa, pb, Z)
            rn = math.hypot(r[0], r[1])
            wr = w * (1.0 if rn <= huber else huber / rn)    # Huber robust weight
            Ja = _num_jac(lambda p: _edge_residual(p, pb, Z), pa)
            Jb = _num_jac(lambda p: _edge_residual(pa, p, Z), pb)
            blocks = []
            if a in idx:
                blocks.append((idx[a], Ja))
            if b in idx:
                blocks.append((idx[b], Jb))
            for (i, Ji) in blocks:
                g[3 * i:3 * i + 3] += wr * Ji.T @ r
                for (j, Jj) in blocks:
                    H[3 * i:3 * i + 3, 3 * j:3 * j + 3] += wr * Ji.T @ Jj
        H += damping * np.eye(3 * n)
        try:
            dx = np.linalg.solve(H, -g)
        except np.linalg.LinAlgError:
            break
        for t in free:
            k = idx[t]
            poses[t] = poses[t] + dx[3 * k:3 * k + 3]
            poses[t][2] = wrap_angle(poses[t][2])
        if np.max(np.abs(dx)) < 1e-9:
            break
    return poses, err0, total_err(edges)


def most_connected(edges):
    deg = {}
    for (a, b) in edges:
        deg[a] = deg.get(a, 0) + 1
        deg[b] = deg.get(b, 0) + 1
    return max(deg, key=deg.get) if deg else None


def run(frames, anchor=None):
    edges = build_edges(frames)
    if not edges:
        raise SystemExit("no co-visibility edges — need frames with >=2 tags")
    if anchor is None:
        anchor = most_connected(edges)
    poses, e0, e1 = optimize(edges, anchor)
    tm = TagMap({t: (float(p[0]), float(p[1]), float(p[2])) for t, p in poses.items()})
    return tm, edges, anchor, e0, e1


# --- self-test --------------------------------------------------------------

def _selftest():
    rng = np.random.default_rng(0)
    # 4 tags in a square; a robot views pairs, incl the closing edge (loop).
    truth = {0: (0, 0, 0), 1: (2, 0, math.radians(90)),
             2: (2, 2, math.radians(180)), 3: (0, 2, math.radians(-90))}
    frames = []

    def see(robot, ids):
        Tr = se2_matrix(*robot)
        row = []
        for t in ids:
            x, y, yaw = se2_from_matrix(se2_compose(se2_inv(Tr), se2_matrix(*truth[t])))
            x += rng.normal(0, 0.01); y += rng.normal(0, 0.01)  # noise
            row.append((t, x, y, yaw + rng.normal(0, 0.01), 60.0))
        frames.append(row)

    see((1.0, -1.0, math.radians(80)), [0, 1])
    see((3.0, 1.0, math.radians(170)), [1, 2])
    see((1.0, 3.0, math.radians(-100)), [2, 3])
    see((-1.0, 1.0, math.radians(0)), [3, 0])     # loop-closing edge
    see((1.0, 1.0, math.radians(45)), [0, 2])     # diagonal, extra constraint

    tm, edges, anchor, e0, e1 = run(frames, anchor=0)
    print(f"self-test: {len(edges)} edges, anchor={anchor}, err {e0:.4f} -> {e1:.6f}")
    # recovered geometry should match truth (anchor 0 fixes the gauge)
    for t in truth:
        gx, gy, _ = tm.poses[t]
        ex, ey, _ = truth[t]
        assert math.hypot(gx - ex, gy - ey) < 0.05, (t, tm.poses[t], truth[t])
    assert e1 < e0
    print("map_optimize self-test OK — square recovered, loop closed")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", help="sightings JSONL from tag_view --log")
    ap.add_argument("--out", default="tag_map.json", help="optimized map output")
    ap.add_argument("--anchor", type=int, help="tag id to fix at origin")
    args = ap.parse_args()

    if not args.log:
        _selftest()
        return

    frames = []
    with open(args.log) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            frames.append([tuple(t) for t in json.loads(line)["tags"]])
    print(f"[opt] {len(frames)} multi-tag frames from {args.log}")
    tm, edges, anchor, e0, e1 = run(frames, anchor=args.anchor)
    print(f"[opt] {len(edges)} pair-edges, anchor={anchor}, "
          f"weighted err {e0:.3f} -> {e1:.3f}")
    print("[opt] optimized tags:", sorted(tm.poses))
    tm.save(args.out)
    print(f"[opt] wrote {args.out}  (view with map_show.py)")


if __name__ == "__main__":
    main()
