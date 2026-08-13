"""Laptop-webcam AprilTag sanity test — no rover, no Cyberwave.

Opens your laptop camera, detects tag36h11 live, overlays id + outline + estimated
range/bearing. Point it at a printed tag or a tag shown on your phone (gen_tag.py).

Proves the detection + pose convention pipeline (same pupil-apriltags + SE(2) math
the rover uses) before touching hardware. Range is APPROXIMATE: the laptop cam is
not the fisheye and this uses a guessed FOV. ID + detection + bearing are the point.

Tag size: pass --tag-size = the real BLACK-square edge in meters (measure it, or for
a phone-screen tag measure it on the screen). Wrong size only scales range, not ID.

Usage:
  ../sentry-mvp/.venv/bin/python laptop_tag_test.py --tag-size 0.16
  ../sentry-mvp/.venv/bin/python laptop_tag_test.py --cam 1 --hfov 65
  press q to quit
"""

import argparse
import math

import cv2
import numpy as np
from pupil_apriltags import Detector

import config
from localization import optical_pose_to_se2, se2_from_matrix


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cam", type=int, default=0, help="webcam index")
    ap.add_argument("--tag-size", type=float, default=config.TAG_SIZE_M, help="black-square edge (m)")
    ap.add_argument("--hfov", type=float, default=65.0, help="guessed webcam horiz FOV (deg)")
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.cam)
    if not cap.isOpened():
        raise SystemExit(f"cannot open webcam index {args.cam}")

    ok, frame = cap.read()
    if not ok:
        raise SystemExit("webcam opened but returned no frame")
    h, w = frame.shape[:2]
    fx = (w / 2.0) / math.tan(math.radians(args.hfov) / 2.0)   # rough pinhole (normal lens)
    fy = fx
    cx, cy = w / 2.0, h / 2.0
    cam_params = (fx, fy, cx, cy)
    print(f"[laptop] {w}x{h}, hfov~{args.hfov}deg -> fx~{fx:.0f} px, tag_size={args.tag_size} m")
    print("[laptop] show a tag36h11 to the camera. q to quit.")

    det = Detector(families="tag36h11")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        results = det.detect(gray, estimate_tag_pose=True,
                             camera_params=cam_params, tag_size=args.tag_size)
        for r in results:
            pts = r.corners.astype(int)
            cv2.polylines(frame, [pts], True, (0, 255, 0), 2)
            T = optical_pose_to_se2(r.pose_R, r.pose_t)
            x, y, yaw = se2_from_matrix(T)
            rng = math.hypot(x, y)
            bearing = math.degrees(math.atan2(y, x))
            cx_i, cy_i = int(r.center[0]), int(r.center[1])
            cv2.putText(frame, f"id={r.tag_id} r~{rng:.2f}m brg={bearing:+.0f}",
                        (cx_i - 60, cy_i), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (0, 255, 255), 2, cv2.LINE_AA)
            print(f"  id={r.tag_id:>3}  range~{rng:.2f}m  bearing={bearing:+.1f}  "
                  f"yaw={math.degrees(yaw):+.0f}deg")
        cv2.putText(frame, f"tags: {len(results)}  (q=quit)", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.imshow("laptop apriltag test", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
