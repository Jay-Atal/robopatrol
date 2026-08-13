"""Multi-tag resection — 'rotate the camera, find tags, compute where we are.'

Each tag detected during a gimbal pan sweep gives ONE estimate of the robot base
pose in the map frame. This fuses all of them into a single robust pose + a spread
that flags disagreement (a bad tag survey or bad calibration).

Per detection at gimbal pan angle `pan`:

    T_base_cam(pan) = se2(mount_x, mount_y, pan)      # camera offset + pan rotation
    T_map_base = T_map_tag . inv(T_cam_tag) . inv(T_base_cam(pan))

The pan angle is what lets a tag off to the side still localize you: the gimbal
rotation is folded into T_base_cam. Two+ tags -> position AND heading, robust to
one bad reading. Uses the SE(2) math from localization.py (unit-tested there).

Self-tested in __main__ (no hardware): synthesize detections from a known pose,
confirm recovery.
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import numpy as np

from localization import (
    Pose2, TagMap, se2_matrix, se2_inv, se2_compose, se2_from_matrix, wrap_angle,
)


def base_pose_from_detection(
    tag_map: TagMap, tag_id: int, T_cam_tag: np.ndarray, pan: float,
    mount_xy: Tuple[float, float] = (0.0, 0.0),
) -> Optional[Pose2]:
    """One tag sighting -> one robot base pose estimate (map frame). None if tag unknown."""
    T_map_tag = tag_map.matrix(tag_id)
    if T_map_tag is None:
        return None
    T_base_cam = se2_matrix(mount_xy[0], mount_xy[1], pan)
    T_map_base = se2_compose(T_map_tag, se2_inv(T_cam_tag), se2_inv(T_base_cam))
    return se2_from_matrix(T_map_base)


def fuse_poses(poses: List[Pose2]) -> Tuple[Pose2, float]:
    """Robust fuse: median x/y, circular-mean yaw. Returns (pose, spread_m).

    spread_m = max distance of any estimate from the fused x/y — large spread means
    the estimates disagree (suspect a mis-surveyed tag or bad calibration)."""
    xs = np.array([p[0] for p in poses])
    ys = np.array([p[1] for p in poses])
    x = float(np.median(xs))
    y = float(np.median(ys))
    yaw = math.atan2(
        float(np.mean([math.sin(p[2]) for p in poses])),
        float(np.mean([math.cos(p[2]) for p in poses])),
    )
    spread = float(np.max(np.hypot(xs - x, ys - y))) if len(poses) > 1 else 0.0
    return (x, y, wrap_angle(yaw)), spread


def estimate_pose(
    tag_map: TagMap,
    detections: List[Tuple[int, np.ndarray, float]],
    mount_xy: Tuple[float, float] = (0.0, 0.0),
) -> Optional[Tuple[Pose2, float, List[Tuple[int, Pose2]]]]:
    """Fuse all known-tag detections into a base pose.

    detections: list of (tag_id, T_cam_tag_se2, gimbal_pan_rad).
    Returns (fused_pose, spread_m, per_tag_estimates) or None if no known tag.
    """
    # keep (tag_id, est_base_pose, T_cam_tag, pan) so we can also derive a reliable heading
    per: List[Tuple[int, Pose2, np.ndarray, float]] = []
    for tag_id, T_cam_tag, pan in detections:
        est = base_pose_from_detection(tag_map, tag_id, T_cam_tag, pan, mount_xy)
        if est is not None:
            per.append((tag_id, est, T_cam_tag, pan))
    if not per:
        return None
    # CONSENSUS: some tags (map errors / pose-ambiguity flips) place the robot metres
    # away from the rest. Median-averaging those in gives garbage. Find the LARGEST
    # agreeing cluster of per-tag estimates and use only that; reject the outliers.
    poses = [e[1] for e in per]
    keep = per
    if len(per) > 1:
        best_idx: List[int] = []
        for pi in poses:
            members = [j for j, pj in enumerate(poses)
                       if math.hypot(pj[0] - pi[0], pj[1] - pi[1]) <= 0.5]
            if len(members) > len(best_idx):
                best_idx = members
        keep = [per[j] for j in best_idx]
    fused, spread = fuse_poses([e[1] for e in keep])
    rx, ry = fused[0], fused[1]
    # RELIABLE heading from tag BEARINGS (the direction TO each tag is stable, unlike
    # the tag's flipping orientation): heading = map-bearing-to-tag - camera-bearing.
    ss = cs = 0.0
    for tid, _est, T, pan in keep:
        tm = tag_map.poses.get(tid)
        if tm is None:
            continue
        cam_bear = math.atan2(T[1, 2], T[0, 2]) + pan
        map_bear = math.atan2(tm[1] - ry, tm[0] - rx)
        h = map_bear - cam_bear
        ss += math.sin(h); cs += math.cos(h)
    heading = math.atan2(ss, cs) if (ss or cs) else fused[2]
    return (rx, ry, heading), spread, [(e[0], e[1]) for e in per]


# --- offline self-test ------------------------------------------------------

def _synth_detection(true_base: Pose2, tag_map: TagMap, tag_id: int,
                     mount_xy=(0.0, 0.0)) -> Tuple[int, np.ndarray, float]:
    """Given a true robot pose and a tag, produce (tag_id, T_cam_tag, pan) as if the
    gimbal panned to point straight at the tag (pan = tag bearing in the camera-mount
    frame). Inverse of base_pose_from_detection — used only to test recovery."""
    T_map_base = se2_matrix(*true_base)
    T_map_tag = tag_map.matrix(tag_id)
    # tag position in the (unpanned) camera-mount frame -> the bearing we pan to.
    T_mount = se2_compose(T_map_base, se2_matrix(mount_xy[0], mount_xy[1], 0.0))
    tx, ty, _ = se2_from_matrix(se2_compose(se2_inv(T_mount), T_map_tag))
    pan = math.atan2(ty, tx)
    # camera actually at that pan -> synthesize what it sees.
    T_base_cam = se2_matrix(mount_xy[0], mount_xy[1], pan)
    T_map_cam = se2_compose(T_map_base, T_base_cam)
    T_cam_tag = se2_compose(se2_inv(T_map_cam), T_map_tag)
    return tag_id, T_cam_tag, pan


def _selftest():
    # A small apartment-ish tag map (x, y, yaw), one origin tag + neighbors.
    tag_map = TagMap({
        0: (0.0, 0.0, math.radians(180)),      # origin, faces -x
        3: (2.0, 1.0, math.radians(-90)),
        7: (-1.5, 2.5, math.radians(90)),
        11: (3.0, -1.0, math.radians(135)),
    })
    mount = (0.12, 0.0)                          # camera 12 cm ahead of base

    true = (1.0, 0.5, math.radians(20))
    # gimbal sweep finds 3 of the tags at their respective pan angles.
    dets = [_synth_detection(true, tag_map, tid, mount) for tid in (0, 3, 7)]

    # each single detection must recover the true pose.
    for tid, T, pan in dets:
        got = base_pose_from_detection(tag_map, tid, T, pan, mount)
        assert np.allclose(got, true, atol=1e-9), (tid, got, true)

    # fused across all three. Position exact; heading (from tag bearings) within a few
    # degrees due to the camera-mount-offset approximation — plenty for nav.
    fused, spread, per_tag = estimate_pose(tag_map, dets, mount)
    assert math.hypot(fused[0] - true[0], fused[1] - true[1]) < 1e-6, (fused, true)
    assert abs(wrap_angle(fused[2] - true[2])) < math.radians(5), (fused, true)
    assert spread < 1e-9, spread

    # unknown tag is ignored; a corrupted reading inflates spread but median holds.
    bad = list(dets)
    bad.append((99, np.eye(3), 0.0))                          # unknown -> dropped
    tid, T, pan = dets[0]
    T_bad = T @ se2_matrix(0.4, 0.0, 0.0)                     # 40 cm range error on one tag
    bad.append((dets[0][0], T_bad, dets[0][2]))
    fused2, spread2, per2 = estimate_pose(tag_map, bad, mount)
    assert len(per2) == len(dets) + 1                         # 99 dropped, bad kept
    assert spread2 > 0.05, spread2                            # disagreement is flagged
    assert math.hypot(fused2[0] - true[0], fused2[1] - true[1]) < 0.25, fused2  # median robust

    print("multitag self-test OK  (single-tag recovery, fusion, robust to 1 bad tag)")


if __name__ == "__main__":
    _selftest()
