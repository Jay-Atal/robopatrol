"""tag_view.py — live AprilTag viewer + map builder + localization (the tag analog
of the old depth viewer).

Two-panel live window:
  LEFT  : rover camera with every tag outlined + id / range / bearing.
  RIGHT : top-down map — mapped tags (built live) + the resected robot pose.

Drive with the keyboard while watching. The map builds itself by TAG-TO-TAG
chaining (no odom heading needed): the first tag seen becomes the map origin, and
any two tags co-visible in one frame fix the new tag's pose from
    T_map_b = T_map_a . inv(T_cam_a) . T_cam_b.
Repeated sightings are running-averaged. Once >=1 mapped tag is in view, the robot
pose is resected (multitag) and drawn on the map.

Keys:  w/s forward/back   a/d turn left/right   space stop
       m save map -> tag_map.json    l load it    c clear    q quit

Read-only-ish: only teleop verbs + wake(). No coverage/auto-drive. You drive, you
watch, you Ctrl-C. Uses source='cloud' (rover cam), never the laptop webcam.

Usage:
  ../sentry-mvp/.venv/bin/python calib_from_specs.py     # once, makes camera.npz
  ../sentry-mvp/.venv/bin/python tag_view.py
  ../sentry-mvp/.venv/bin/python tag_view.py --sim
"""

import argparse
import contextlib
import json
import math
import os
import time

import cv2
import numpy as np
from pupil_apriltags import Detector


@contextlib.contextmanager
def silence_c_stderr():
    """Mute C-level stderr (fd 2). pupil-apriltags' pose solver spams
    'more than one new minima found' on ambiguous/far tags — harmless noise."""
    save = os.dup(2)
    devnull = os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull, 2)
    try:
        yield
    finally:
        os.dup2(save, 2)
        os.close(devnull)
        os.close(save)

import config
from localization import (
    CameraModel, TagMap, camera_from_specs, optical_pose_to_se2,
    se2_matrix, se2_inv, se2_compose, se2_from_matrix, wrap_angle,
)
import map_optimize
from multitag import estimate_pose
from rover import Rover
from undistort import Camera

DRIVE_STEP = 0.20        # m per w/s press
TURN_STEP = math.radians(15)


# --- live map built from tag-to-tag chaining --------------------------------

def sighting_quality(T_cam_tag, margin):
    """How much to trust one tag sighting for mapping. Close + high-margin + near
    frame center (low bearing) = high weight; far/edge/weak = near zero. Range is
    the least reliable fisheye dimension, so it dominates the weight."""
    x, y, _ = se2_from_matrix(T_cam_tag)
    rng = math.hypot(x, y)
    bearing = abs(math.atan2(y, x))
    w_margin = min(margin / 25.0, 2.0)
    w_range = 1.0 / max(rng, 0.4) ** 2          # closer weighs much more
    w_center = math.cos(min(bearing, math.pi / 2)) ** 2   # centered weighs more
    return w_margin * w_range * w_center


class MapBuilder:
    """Accumulates tag map-poses by quality-weighted chaining off an origin tag."""

    def __init__(self):
        self._acc = {}       # id -> [sum_x, sum_y, sum_sin, sum_cos, sum_w]
        self.poses = {}      # id -> (x, y, yaw)  weighted running mean
        self.origin = None

    def _add(self, tid, pose, weight=1.0):
        x, y, yaw = pose
        a = self._acc.setdefault(tid, [0.0, 0.0, 0.0, 0.0, 0.0])
        a[0] += x * weight; a[1] += y * weight
        a[2] += math.sin(yaw) * weight; a[3] += math.cos(yaw) * weight; a[4] += weight
        n = a[4]
        self.poses[tid] = (a[0] / n, a[1] / n, math.atan2(a[2], a[3]))

    def update(self, dets):
        """dets: list of (tag_id, T_cam_tag, margin). Quality-weighted grow/refine."""
        if not dets:
            return
        if self.origin is None:
            # anchor on the best-quality tag in the first frame that has one
            best = max(dets, key=lambda d: sighting_quality(d[1], d[2]))
            self.origin = best[0]
            self._add(self.origin, (0.0, 0.0, 0.0), weight=50.0)  # heavy anchor
        # reference = the highest-quality mapped tag visible now (not just first)
        mapped_here = [(tid, T, mg) for tid, T, mg in dets if tid in self.poses]
        if not mapped_here:
            return
        ref_id, T_cam_ref, ref_mg = max(mapped_here, key=lambda d: sighting_quality(d[1], d[2]))
        T_map_ref = se2_matrix(*self.poses[ref_id])
        q_ref = sighting_quality(T_cam_ref, ref_mg)
        for tid, T_cam_tag, mg in dets:
            if tid == ref_id:
                continue
            T_map_tag = se2_compose(T_map_ref, se2_inv(T_cam_ref), T_cam_tag)
            w = q_ref * sighting_quality(T_cam_tag, mg)      # both ends must be good
            self._add(tid, se2_from_matrix(T_map_tag), weight=w)

    def count(self, tid):
        return self._acc.get(tid, [0, 0, 0, 0, 0])[4]

    def tag_map(self):
        return TagMap(dict(self.poses))

    def save(self, path):
        self.tag_map().save(path)

    def load(self, path):
        tm = TagMap.load(path)
        self._acc.clear(); self.poses.clear()
        # modest prior weight so re-observing a tag up close can still correct it
        for tid, p in tm.poses.items():
            self._add(tid, p, weight=3.0)
        self.origin = next(iter(tm.poses), None)


# --- detection --------------------------------------------------------------

def detect(det, frame, cam_params, tag_size):
    """Return list of (id, corners, center, T_cam_tag_se2, decision_margin)."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    out = []
    with silence_c_stderr():
        results = det.detect(gray, estimate_tag_pose=True,
                             camera_params=cam_params, tag_size=tag_size)
    for r in results:
        out.append((int(r.tag_id), r.corners.astype(int), r.center,
                    optical_pose_to_se2(r.pose_R, r.pose_t), float(r.decision_margin)))
    return out


def good_pose(T, margin, margin_min=25.0, range_max=3.5):
    """A detection trustworthy enough for mapping/resection (not a jitter source)."""
    x, y, _ = se2_from_matrix(T)
    return margin >= margin_min and math.hypot(x, y) <= range_max


def ema_se2(prev, target, alpha):
    """Exponential blend of two SE(2) poses (linear x/y, circular yaw)."""
    if prev is None:
        return target
    px, py, pa = se2_from_matrix(prev)
    tx, ty, ta = se2_from_matrix(target)
    x = px + alpha * (tx - px)
    y = py + alpha * (ty - py)
    a = math.atan2((1 - alpha) * math.sin(pa) + alpha * math.sin(ta),
                   (1 - alpha) * math.cos(pa) + alpha * math.cos(ta))
    return se2_matrix(x, y, a)


# --- rendering --------------------------------------------------------------

def draw_camera(frame, dets, mapped):
    for tid, corners, center, T, margin in dets:
        x, y, yaw = se2_from_matrix(T)
        rng = math.hypot(x, y)
        brg = math.degrees(math.atan2(y, x))
        weak = not good_pose(T, margin)
        if weak:
            color = (0, 0, 200)                                   # red = too weak/far to trust
        else:
            color = (0, 255, 0) if tid in mapped else (0, 165, 255)  # green mapped / orange new
        cv2.polylines(frame, [corners], True, color, 2)
        cx, cy = int(center[0]), int(center[1])
        tag_txt = f"id{tid} {rng:.2f}m {brg:+.0f} m{margin:.0f}" + (" weak" if weak else "")
        cv2.putText(frame, tag_txt, (cx - 60, cy - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
    return frame


def draw_map(poses, robot, visible, solid=None, size=720):
    """Top-down map: tags (mapped) + robot pose. Auto-scaled to fit.
    solid = set of tag ids observed enough to trust; others drawn faint."""
    if solid is None:
        solid = set(poses)
    canvas = np.full((size, size, 3), 30, np.uint8)
    pts = [(p[0], p[1]) for p in poses.values()]
    if robot is not None:
        pts.append((robot[0], robot[1]))
    if not pts:
        cv2.putText(canvas, "no tags yet - drive until a tag is seen", (30, size // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)
        return canvas
    xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
    minx, maxx, miny, maxy = min(xs), max(xs), min(ys), max(ys)
    span = max(maxx - minx, maxy - miny, 1.0) * 1.3
    cxw, cyw = (minx + maxx) / 2, (miny + maxy) / 2
    scale = (size - 80) / span

    def to_px(wx, wy):
        # map x(forward)->up, y(left)->left; screen y down
        px = int(size / 2 - (wy - cyw) * scale)
        py = int(size / 2 - (wx - cxw) * scale)
        return px, py

    # grid meter ticks
    for m in range(int(-span), int(span) + 1):
        gx, _ = to_px(0, cyw + m); _, gy = to_px(cxw + m, 0)
        cv2.line(canvas, (gx, 0), (gx, size), (45, 45, 45), 1)
        cv2.line(canvas, (0, gy), (size, gy), (45, 45, 45), 1)

    for tid, (tx, ty, tyaw) in poses.items():
        px, py = to_px(tx, ty)
        if tid not in solid:
            col = (60, 60, 90)                       # faint: still settling
        else:
            col = (0, 255, 0) if tid in visible else (0, 140, 0)
        cv2.rectangle(canvas, (px - 8, py - 8), (px + 8, py + 8), col, -1)
        # facing tick
        fx, fy = to_px(tx + 0.3 * math.cos(tyaw), ty + 0.3 * math.sin(tyaw))
        cv2.line(canvas, (px, py), (fx, fy), col, 2)
        cv2.putText(canvas, str(tid), (px + 10, py - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    if robot is not None:
        rx, ry, ryaw = robot
        px, py = to_px(rx, ry)
        hx, hy = to_px(rx + 0.4 * math.cos(ryaw), ry + 0.4 * math.sin(ryaw))
        cv2.circle(canvas, (px, py), 9, (0, 200, 255), -1)
        cv2.arrowedLine(canvas, (px, py), (hx, hy), (0, 200, 255), 2, tipLength=0.4)
        cv2.putText(canvas, f"robot ({rx:+.2f},{ry:+.2f},{math.degrees(ryaw):+.0f})",
                    (10, size - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 255), 2)
    return canvas


def load_camera():
    if not os.path.exists(config.CALIB_PATH):
        raise SystemExit("no camera.npz — run calib_from_specs.py (quick) or "
                         "calibrate_camera.py (accurate fisheye)")
    cam = Camera(config.CALIB_PATH)
    print(f"[tag_view] calib {'FISHEYE(undistort)' if cam.fisheye else 'pinhole'} "
          f"f={cam.cam_params[0]:.0f}px")
    return cam


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", action="store_true", help="twin, not real robot")
    ap.add_argument("--load", action="store_true", help="load existing tag_map.json at start")
    ap.add_argument("--log", metavar="FILE", default="sightings.jsonl",
                    help="co-visibility log (default sightings.jsonl); 'o' optimizes it")
    args = ap.parse_args()

    camera = load_camera()
    cam_params = camera.cam_params
    det = Detector(families="tag36h11")
    mapper = MapBuilder()
    mount = (config.MOUNT_X, config.MOUNT_Y)
    if args.load and os.path.exists(config.TAG_MAP_PATH):
        mapper.load(config.TAG_MAP_PATH)
        print(f"[tag_view] loaded {sorted(mapper.poses)} from {config.TAG_MAP_PATH}")

    print(f"[tag_view] tag_size={config.TAG_SIZE_M}m")
    print("[tag_view] keys: w/s drive  a/d turn  space stop  o OPTIMIZE  m save  l load  c clear  q quit")

    rover = Rover(live=not args.sim)
    offset = None          # map<-odom SE(2) correction (EMA-smoothed); None until first tag
    logf = open(args.log, "a") if args.log else None
    if logf:
        print(f"[tag_view] logging co-visibilities -> {args.log} (feed to map_optimize.py)")

    # LIVE auto-optimize: re-run the pose-graph every few seconds so the map panel
    # shows the globally-consistent OPTIMIZED layout while you drive (not the greedy
    # chain). Seed from any existing sightings so it converges immediately.
    frames_mem = []
    if args.log and os.path.exists(args.log):
        for ln in open(args.log):
            ln = ln.strip()
            if ln:
                try:
                    frames_mem.append([tuple(t) for t in json.loads(ln)["tags"]])
                except Exception:
                    pass
    opt_poses, opt_err, last_opt = {}, None, 0.0
    AUTO_OPT_SEC = 2.5
    print("[tag_view] LIVE auto-optimize ON — map panel shows optimized layout + err; auto-saves tag_map.json")
    try:
        rover.wait_first_pose(timeout=15.0)
        while True:
            frame = rover.get_frame()
            if frame is None:
                blank = np.full((720, 1280, 3), 20, np.uint8)
                cv2.putText(blank, "no rover frame (cloud) - is the rover online?",
                            (40, 360), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
                cv2.imshow("tag_view", blank)
                if cv2.waitKey(200) & 0xFF == ord("q"):
                    break
                continue

            frame = camera.undistort(frame)      # rectify fisheye before detection
            dets = detect(det, frame, cam_params, config.TAG_SIZE_M)
            # only trust strong, near detections for mapping + localization
            strong = [(tid, T, m) for tid, _, _, T, m in dets if good_pose(T, m)]
            mapper.update(strong)
            # log every multi-tag frame as a co-visibility constraint for offline optimize
            if len(strong) >= 2:
                row = [[tid, *[round(v, 5) for v in se2_from_matrix(T)], round(m, 1)]
                       for tid, T, m in strong]
                frames_mem.append([tuple(r) for r in row])
                if logf:
                    logf.write(json.dumps({"tags": row}) + "\n")
                    logf.flush()

            # periodically re-optimize the whole graph -> live optimized map + auto-save
            if time.time() - last_opt > AUTO_OPT_SEC and len(frames_mem) >= 4:
                try:
                    tm, _e, _anch, _e0, e1 = map_optimize.run(frames_mem)
                    opt_poses, opt_err = tm.poses, e1
                    tm.save(config.TAG_MAP_PATH)
                except Exception:
                    pass
                last_opt = time.time()

            # read odom (smooth, drifty). Build the fused robot pose:
            ox, oy = rover.xy()
            odom = se2_matrix(ox, oy, 0.0)
            disp_map = TagMap(dict(opt_poses)) if opt_poses else mapper.tag_map()
            known = [(tid, T, 0.0) for tid, T, m in strong if tid in disp_map.poses]
            if known:
                res = estimate_pose(disp_map, known, mount_xy=mount)
                if res is not None:
                    # target correction so that offset . odom == resected base pose
                    T_base = se2_matrix(*res[0])
                    target_offset = se2_compose(T_base, se2_inv(odom))
                    # EMA re-anchor: gentle when a tag is seen (no teleport jitter)
                    offset = ema_se2(offset, target_offset, alpha=0.30)
            # between tags: offset holds, odom slides the marker smoothly
            robot = se2_from_matrix(se2_compose(offset, odom)) if offset is not None else None

            visible = {tid for tid, _, _, _, _ in dets}
            disp_poses = opt_poses if opt_poses else mapper.poses
            solid = set(disp_poses) if opt_poses else {t for t in mapper.poses if mapper.count(t) >= 3}
            cam_panel = draw_camera(frame.copy(), dets, set(disp_poses))
            cam_panel = cv2.resize(cam_panel, (720 * frame.shape[1] // frame.shape[0], 720))
            map_panel = draw_map(disp_poses, robot, visible, solid=solid)
            view = np.hstack([cam_panel, map_panel])
            errtxt = f"OPTIMIZED err:{opt_err:.1f}" if opt_err is not None else "optimizing..."
            hud = f"[{errtxt}] tags:{len(disp_poses)} view:{sorted(visible)}"
            cv2.putText(view, hud, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.imshow("tag_view", view)

            k = cv2.waitKey(30) & 0xFF
            if k == ord("q"):
                break
            elif k == ord("w"):
                print(f"  forward -> moved {rover.step_forward(DRIVE_STEP):.3f}m")
            elif k == ord("s"):
                print(f"  back -> moved {rover.step_backward(0.15):.3f}m")
            elif k == ord("a"):
                rover.turn(TURN_STEP)
            elif k == ord("d"):
                rover.turn(-TURN_STEP)
            elif k == ord(" "):
                rover.stop()
            elif k == ord("m"):
                mapper.save(config.TAG_MAP_PATH)
                print(f"  saved map {sorted(mapper.poses)} -> {config.TAG_MAP_PATH}")
            elif k == ord("l") and os.path.exists(config.TAG_MAP_PATH):
                mapper.load(config.TAG_MAP_PATH)
                print(f"  loaded {sorted(mapper.poses)}")
            elif k == ord("c"):
                mapper = MapBuilder()
                print("  cleared map")
            elif k == ord("o"):
                # optimize the logged co-visibilities -> globally consistent map, reload it
                if logf:
                    logf.flush()
                if not (args.log and os.path.exists(args.log)):
                    print("  no sightings log yet — drive past tag pairs first")
                else:
                    frames = []
                    with open(args.log) as fh:
                        for ln in fh:
                            ln = ln.strip()
                            if ln:
                                frames.append([tuple(t) for t in json.loads(ln)["tags"]])
                    try:
                        tm, edges, anchor, e0, e1 = map_optimize.run(frames)
                        tm.save(config.TAG_MAP_PATH)
                        mapper.load(config.TAG_MAP_PATH)
                        print(f"  OPTIMIZED: {len(edges)} edges anchor={anchor} "
                              f"err {e0:.3f}->{e1:.3f}; reloaded {sorted(mapper.poses)}")
                    except SystemExit as e:
                        print(f"  optimize skipped: {e}")
    finally:
        if logf:
            logf.close()
        cv2.destroyAllWindows()
        rover.disconnect()


if __name__ == "__main__":
    main()
