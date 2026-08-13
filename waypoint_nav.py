"""waypoint_nav.py — place named waypoints on the map, click one, drive to it.

Tags are just LOCALIZATION anchors (resection gives robot pose). Waypoints are the
goals you place. Driving uses the vision-based heading-from-motion controller
(NavController): probe a step, see how the resected position moved = heading, steer
to the waypoint. Lag-safe (waits for a fresh frame after each move), self-cals turn
sign, capped/bounded. Gimbal kept centered (out of the loop).

Map panel:
  * left-click a waypoint  -> select it
  * right-click open space -> add a waypoint there
  * n = save waypoints.json   g = GO to selected   space = stop   q = quit
  * w/x fwd/back, a/d turn (manual)

Requires tag_map.json + camera.npz. Waypoints persist in waypoints.json.

Usage:
  ../sentry-mvp/venv/bin/python waypoint_nav.py
"""

import argparse
import json
import math
import os
import threading
import time

import cv2
import numpy as np

import config
from localization import TagMap, se2_matrix, se2_from_matrix
from multitag import estimate_pose
from controller import NavController, ARRIVE_TOL
from sessionlog import SessionLogger, VideoRecorder
from rover import Rover
from tag_view import detect, good_pose, load_camera
from pupil_apriltags import Detector

PANEL = 640
WP_PATH = "waypoints.json"


class FrameGrabber(threading.Thread):
    """Pulls cloud frames on a background thread so the ~1-2s fetch never blocks the
    UI or compute. Everything else reads the latest UNDISTORTED frame (+ a sequence
    number so we can tell when a genuinely new frame has arrived)."""

    def __init__(self, rover, camera):
        super().__init__(daemon=True)
        self.rover = rover
        self.camera = camera
        self._lock = threading.Lock()
        self._frame = None
        self._seq = 0
        self._run = True

    def run(self):
        while self._run:
            try:
                f = self.rover.get_frame()
            except Exception:
                f = None
            if f is not None:
                u = self.camera.undistort(f)
                with self._lock:
                    self._frame = u
                    self._seq += 1
            else:
                time.sleep(0.03)

    def latest(self):
        with self._lock:
            return self._frame, self._seq

    def stop(self):
        self._run = False


class MapView:
    def __init__(self, tag_poses, waypoints, size=PANEL):
        self.tag_poses = tag_poses
        pts = [(p[0], p[1]) for p in tag_poses.values()] + [(w["x"], w["y"]) for w in waypoints]
        if not pts:
            pts = [(0, 0)]
        xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
        self.span = max(max(xs) - min(xs), max(ys) - min(ys), 1.0) * 1.5
        self.cx = (min(xs) + max(xs)) / 2; self.cy = (min(ys) + max(ys)) / 2
        self.scale = (size - 100) / self.span
        self.size = size

    def to_px(self, wx, wy):
        return (int(self.size / 2 - (wy - self.cy) * self.scale),
                int(self.size / 2 - (wx - self.cx) * self.scale))

    def from_px(self, px, py):
        return (self.cx - (py - self.size / 2) / self.scale,
                self.cy - (px - self.size / 2) / self.scale)

    def render(self, waypoints, sel, robot, state):
        c = np.full((self.size, self.size, 3), 30, np.uint8)
        for m in range(int(-self.span), int(self.span) + 1):
            gx, _ = self.to_px(0, self.cy + m); _, gy = self.to_px(self.cx + m, 0)
            cv2.line(c, (gx, 0), (gx, self.size), (45, 45, 45), 1)
            cv2.line(c, (0, gy), (self.size, gy), (45, 45, 45), 1)
        for tid, (tx, ty, _) in self.tag_poses.items():   # tags = faint anchors
            px, py = self.to_px(tx, ty)
            cv2.rectangle(c, (px - 4, py - 4), (px + 4, py + 4), (90, 90, 90), -1)
        for i, w in enumerate(waypoints):                 # waypoints = cyan diamonds
            px, py = self.to_px(w["x"], w["y"])
            col = (0, 230, 230)
            if i == sel:
                cv2.circle(c, (px, py), 16, (0, 215, 255), 2)
            cv2.drawMarker(c, (px, py), col, cv2.MARKER_DIAMOND, 16, 2)
            cv2.putText(c, w["name"], (px + 10, py - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)
        if robot is not None:
            rx, ry, ryaw = robot
            px, py = self.to_px(rx, ry)
            hx, hy = self.to_px(rx + 0.4 * math.cos(ryaw), ry + 0.4 * math.sin(ryaw))
            cv2.circle(c, (px, py), 8, (0, 200, 255), -1)
            cv2.arrowedLine(c, (px, py), (hx, hy), (0, 200, 255), 2, tipLength=0.4)
        cv2.putText(c, state, (10, self.size - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 215, 255), 2)
        return c


def load_wp():
    if os.path.exists(WP_PATH):
        return json.load(open(WP_PATH))
    return []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", action="store_true")
    args = ap.parse_args()

    tag_map = TagMap.load(config.TAG_MAP_PATH)
    waypoints = load_wp()
    camera = load_camera()
    cam_params = camera.cam_params
    mount = (config.MOUNT_X, config.MOUNT_Y)
    det = Detector(families="tag36h11")
    print(f"[wp] tags {sorted(tag_map.poses)}, waypoints {[w['name'] for w in waypoints]}")
    print("[wp] L-click wp=select, R-click=add wp, n save, g GO, space stop, w/x/a/d manual, q quit")

    ui = {"cam_w": 0, "sel": None, "lclick": None, "rclick": None}

    def on_mouse(event, x, y, flags, _):
        if x < ui["cam_w"]:
            return
        if event == cv2.EVENT_LBUTTONDOWN:
            ui["lclick"] = (x - ui["cam_w"], y)
        elif event == cv2.EVENT_RBUTTONDOWN:
            ui["rclick"] = (x - ui["cam_w"], y)

    cv2.namedWindow("waypoint_nav")
    cv2.setMouseCallback("waypoint_nav", on_mouse)

    rover = Rover(live=not args.sim)
    # Resection below correctly uses pan=0 only if the camera is physically at
    # its saved center pose. Do this before accepting the first localization.
    if rover.recenter():
        print("[wp] camera recentered")
    else:
        print("[wp] WARNING: camera recenter unavailable; verify camera is centered")
    rover.use_stream()                      # live WebRTC feed (real-time) if available
    grabber = FrameGrabber(rover, camera)   # background thread: pull frames off the stream
    grabber.start()
    nav = NavController()
    driving = False
    logger = SessionLogger(meta={"tag_map": {str(k): v for k, v in tag_map.poses.items()},
                                 "waypoints": waypoints})
    rec = VideoRecorder(logger.dir)   # raw / tags / map / composed -> mp4 on exit

    import collections
    pose_buf = collections.deque(maxlen=10)  # rolling median over recent DISTINCT frames
    last_seq = [-1]
    reject_streak = [0]
    MAX_JUMP = 1.2         # m; rover moves <=~0.45m/step, so a bigger jump is ALWAYS a bad
                          # resection (map flip), never real motion -> reject it, hold the cluster
    MAX_REJECTS = 10 ** 9  # effectively NEVER auto-reseed: a >1.2m jump mid-drive is always a
                          # flip, not motion. Hold the cluster; if truly lost -> recovery. Use
                          # the 'r' key to re-seed after physically moving the rover.

    def _buf_pose():
        if not pose_buf:
            return None
        xs = sorted(p[0] for p in pose_buf); ys = sorted(p[1] for p in pose_buf)
        n = len(pose_buf)
        ss = sum(math.sin(p[2]) for p in pose_buf); cs = sum(math.cos(p[2]) for p in pose_buf)
        return (xs[n // 2], ys[n // 2], math.atan2(ss, cs))

    def clear_pose():
        pose_buf.clear(); last_seq[0] = -1; reject_streak[0] = 0

    def pose_confident():
        """Localization is trustworthy only when the recent poses agree tightly. Often
        just 1 tag is visible (no cross-check), so wait for a steady cluster before
        acting — don't turn/drive on an uncertain single-frame fix."""
        m = _buf_pose()
        if m is None or len(pose_buf) < 5:
            return False
        return max(math.hypot(p[0] - m[0], p[1] - m[1]) for p in pose_buf) < 0.3

    def resect():
        """Freshest frame (from the grabber thread) folded into a rolling median buffer
        -> smooth pose, no cloud block. Jump-gated against the buffer; self-heals."""
        f, seq = grabber.latest()
        if f is not None and seq != last_seq[0]:     # only a genuinely new frame
            last_seq[0] = seq
            kn = [(tid, T, 0.0) for tid, _, _, T, m in detect(det, f, cam_params, config.TAG_SIZE_M)
                  if tid in tag_map.poses and good_pose(T, m)]
            if kn:
                r = estimate_pose(tag_map, kn, mount_xy=mount)
                if r is not None:
                    p = r[0]
                    anchor = _buf_pose()
                    if anchor is not None and math.hypot(p[0] - anchor[0], p[1] - anchor[1]) > MAX_JUMP:
                        reject_streak[0] += 1
                        if reject_streak[0] >= MAX_REJECTS:   # anchor stale -> re-seed
                            clear_pose(); pose_buf.append(p)
                    else:
                        reject_streak[0] = 0; pose_buf.append(p)
        m = _buf_pose()
        return (m, "ok") if m is not None else (None, "lost")

    last_ref = [None]

    def snap():
        f, _ = grabber.latest()
        last_ref[0] = None if f is None else cv2.resize(
            cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (64, 36)).astype(int)

    def recover():
        """Stuck/lost -> scan by turning the body (gimbal stays centered) to re-find a
        mapped tag. Returns True once localization comes back."""
        print("[wp] lost -> recovering (looking around)...")
        for i in range(10):                      # ~full circle in ~36deg (30%-effective) steps
            rover.turn(math.radians(70)); rover.turn(math.radians(70))
            snap()
            _settle_short()
            p, _ = resect()
            if p is not None:
                print(f"[wp] reacquired a tag after {i+1} scan turns")
                return True
        return False

    def _settle_short():
        time.sleep(1.0)

    def can_step():
        """Wall/obstacle guard: tags are on walls, so a tag close ahead = wall ahead.
        Returns False if any tag is within 0.6m in the forward ~35deg cone."""
        f, _ = grabber.latest()
        if f is None:
            return True
        for tid, _, _, T, m in detect(det, f, cam_params, config.TAG_SIZE_M):
            if good_pose(T, m):
                x, y, _ = se2_from_matrix(T)
                if math.hypot(x, y) < 0.6 and abs(math.atan2(y, x)) < math.radians(35):
                    return False
        return True

    def settle(timeout=3.0, min_wait=0.8, need_new=4):
        """RESYNC after a move: wait out the physical move, then roll several fresh
        POST-move frames into the pose buffer (which is NOT cleared — the gate holds
        the correct cluster; the rolling median just catches up to the new position).
        Real-time stream -> this is fast."""
        _, seq0 = grabber.latest()
        time.sleep(min_wait)                       # physical move settle
        t = time.time()
        seen = set()
        while time.time() - t < timeout:
            f, seq = grabber.latest()
            if f is not None and seq > seq0 and seq not in seen:
                seen.add(seq)
                resect()                           # roll this fresh frame into the buffer
                if len(seen) >= need_new:
                    return
            time.sleep(0.04)

    try:
        rover.wait_first_pose(timeout=15.0)
        view = None
        while True:
            frame, _ = grabber.latest()      # freshest undistorted frame from the thread
            robot = None
            pose, _ = resect() if frame is not None else (None, "")
            if pose is not None:
                robot = pose

            mapview = MapView(tag_map.poses, waypoints)
            # clicks
            if ui["rclick"] is not None:
                wx, wy = mapview.from_px(*ui["rclick"]); ui["rclick"] = None
                waypoints.append({"name": f"wp{len(waypoints)+1}", "x": round(wx, 3), "y": round(wy, 3)})
                print(f"[wp] added {waypoints[-1]}")
            if ui["lclick"] is not None:
                mx, my = ui["lclick"]; ui["lclick"] = None
                best, bd = None, 1e9
                for i, w in enumerate(waypoints):
                    px, py = mapview.to_px(w["x"], w["y"])
                    dd = math.hypot(px - mx, py - my)
                    if dd < bd:
                        best, bd = i, dd
                if best is not None and bd < 25:
                    ui["sel"] = best; driving = False
                    print(f"[wp] selected {waypoints[best]['name']}")

            state = "IDLE"
            if driving and ui["sel"] is not None and not pose_confident():
                state = "GOTO (waiting for a confident fix...)"   # don't act on shaky localization
            elif driving and ui["sel"] is not None:
                w = waypoints[ui["sel"]]
                snap()
                st, p = nav.drive(resect, rover, w["x"], w["y"], settle=settle, can_step=can_step)
                dist = math.hypot(w["x"] - robot[0], w["y"] - robot[1]) if robot else None
                state = f"GOTO {w['name']} [{st}]" + (f" {dist:.2f}m" if dist else "")
                logger.event("nav", wp=w["name"], st=st,
                             pose=[round(v, 3) for v in p] if p else None, dist=round(dist, 3) if dist else None)
                if st == "lost":
                    clear_pose()                 # let the buffer re-seed after the scan
                    if recover():
                        state = "RECOVERED, resuming"
                    else:
                        driving = False
                        print(f"[wp] recover failed — no tag found. stopped ({w['name']})")
                elif st in ("arrived", "cap", "blocked"):
                    driving = False
                    print(f"[wp] {st} -> {w['name']}")
            elif ui["sel"] is not None:
                state = f"SELECTED {waypoints[ui['sel']]['name']} (press g)"

            # render — annotate the tag-reading view with detected tags
            raw = frame
            if frame is not None:
                anno = frame.copy()          # grabber already undistorted; copy so we don't
                                             # draw on the shared frame other threads read
                for tid, corners, center, T, m in detect(det, anno, cam_params, config.TAG_SIZE_M):
                    col = (0, 255, 0) if good_pose(T, m) else (0, 0, 200)
                    cv2.polylines(anno, [corners], True, col, 2)
                    tx, ty, _ = se2_from_matrix(T)
                    cv2.putText(anno, f"{tid} {math.hypot(tx, ty):.1f}m",
                                (int(center[0]) - 20, int(center[1]) - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2)
                cam = cv2.resize(anno, (PANEL * anno.shape[1] // anno.shape[0], PANEL))
            else:
                anno = None
                cam = np.full((PANEL, PANEL, 3), 20, np.uint8)
            ui["cam_w"] = cam.shape[1]
            mp = mapview.render(waypoints, ui["sel"], robot, state)
            view = np.hstack([cam, mp])
            cv2.putText(view, f"{'LOCALIZED' if robot else 'no-fix'}", (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0) if robot else (0, 0, 255), 2)
            cv2.imshow("waypoint_nav", view)
            logger.event("tick", robot=[round(v, 3) for v in robot] if robot else None,
                         sel=ui["sel"], driving=driving, state=state)
            logger.maybe_frame(view)
            # record video streams (finalized on exit / Ctrl-C)
            rec.add("raw", raw)
            rec.add("tags", anno)
            rec.add("map", mp)
            rec.add("composed", view)

            k = cv2.waitKey(30) & 0xFF
            if k == ord("q"):
                break
            elif k == ord("g"):
                if ui["sel"] is None:
                    print("[wp] no waypoint selected")
                elif robot is None:
                    print("[wp] no localization — get a mapped tag in view")
                else:
                    driving = True; nav.reset()
                    logger.event("go", wp=waypoints[ui["sel"]]["name"])
                    print(f"[wp] GO -> {waypoints[ui['sel']]['name']}")
            elif k == ord("n"):
                json.dump(waypoints, open(WP_PATH, "w"), indent=2)
                print(f"[wp] saved {len(waypoints)} waypoints -> {WP_PATH}")
            elif k == ord(" "):
                rover.stop(); driving = False; print("[wp] STOP")
            elif k == ord("r"):
                clear_pose(); driving = False
                print("[wp] localization gate reset (use after physically moving the rover)")
            elif k == ord("]"):
                nav.arrive_tol = min(0.8, nav.arrive_tol + 0.05)
                print(f"[wp] arrival tolerance -> {nav.arrive_tol:.2f}m")
            elif k == ord("["):
                nav.arrive_tol = max(0.2, nav.arrive_tol - 0.05)
                print(f"[wp] arrival tolerance -> {nav.arrive_tol:.2f}m")
            elif not driving and k == ord("w"):
                rover.step_forward(0.12)
            elif not driving and k == ord("x"):
                rover.step_backward(0.12)
            elif not driving and k == ord("a"):
                rover.turn(math.radians(15))
            elif not driving and k == ord("d"):
                rover.turn(-math.radians(15))
    finally:
        grabber.stop()
        rec.close(); logger.close()      # finalize videos first, before the rover teardown
        print(f"[wp] videos saved -> {logger.dir}/ (raw/tags/map/composed.mp4)")
        try:
            rover.stop()
        except Exception:
            pass
        cv2.destroyAllWindows(); rover.disconnect()


if __name__ == "__main__":
    main()
