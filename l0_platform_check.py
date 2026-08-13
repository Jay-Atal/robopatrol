"""L0 — Platform baseline check (READ-ONLY, no autonomous motion).

Proves Cyberwave is delivering what every later rung depends on:
  * physical twin selected,
  * cloud camera frame is current (shape + non-stale),
  * odometry x/y publishes live (movement-gated, so we wake() it),
  * (optional) a single gimbal nudge to eyeball actuation.

The only commands issued are wake() zero-distance moves (odom kick) and, if you
pass --gimbal, one look() nudge. No forward/turn travel. Run this first, watch
the rover in the Cyberwave dashboard, keep a hand on the stop.

Usage:
  ./.venv/bin/python l0_platform_check.py                # camera + odom, 60 s
  ./.venv/bin/python l0_platform_check.py --gimbal       # also nudge gimbal
  ./.venv/bin/python l0_platform_check.py --secs 30 --sim
"""

import argparse
import time

import config
from rover import Rover


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--secs", type=float, default=60.0, help="observation window")
    ap.add_argument("--sim", action="store_true", help="drive the twin (simulation), not real robot")
    ap.add_argument("--gimbal", action="store_true", help="issue one gimbal nudge to check actuation")
    args = ap.parse_args()

    config.require(need_robot=True)
    print(f"[L0] twin={config.TWIN_ID}  env={config.ENVIRONMENT_ID}  "
          f"target={'SIMULATION' if args.sim else 'REAL-WORLD'}")

    rover = Rover(live=not args.sim)
    try:
        # --- odom: first sample ---
        print("[L0] waiting for first odom sample (waking movement-gated publisher)...")
        rover.wait_first_pose(timeout=15.0)
        x0, y0 = rover.xy()
        print(f"[L0] first odom xy = ({x0:+.3f}, {y0:+.3f})")

        # --- camera: first frame ---
        frame = rover.get_frame()
        if frame is None:
            print("[L0] CAMERA: no cloud frame yet — will keep polling in the loop")
        else:
            print(f"[L0] camera frame OK shape={frame.shape} dtype={frame.dtype}")

        # --- optional gimbal probe ---
        if args.gimbal:
            print("[L0] gimbal: nudging pan=+0.4 rad, watch the camera view rotate...")
            rover.look(pan=0.4)
            time.sleep(1.5)
            rover.look_center()
            print("[L0] gimbal: returned to center (verify visually — actuation UNVERIFIED)")

        # --- observation window: confirm both stay live ---
        print(f"[L0] observing for {args.secs:.0f}s (odom kicked each tick)...")
        t_end = time.time() + args.secs
        ticks = frames_ok = odom_moves = 0
        last_xy = rover.xy()
        while time.time() < t_end:
            ticks += 1
            rover.wake()                       # keep movement-gated odom alive
            time.sleep(1.0)
            xy = rover.xy()
            f = rover.get_frame()
            frame_state = "None" if f is None else f"{f.shape[1]}x{f.shape[0]}"
            if f is not None:
                frames_ok += 1
            if xy != last_xy:
                odom_moves += 1
            print(f"  t{ticks:>3}  xy=({xy[0]:+.3f},{xy[1]:+.3f})  frame={frame_state}")
            last_xy = xy

        print(f"\n[L0] SUMMARY: {ticks} ticks, camera-frame-present {frames_ok}/{ticks}, "
              f"odom-updates {odom_moves}")
        cam_pass = frames_ok >= ticks * 0.8
        print(f"[L0] camera live: {'PASS' if cam_pass else 'FAIL'}  "
              f"(need >=80% ticks with a frame)")
        print("[L0] odom live: PASS (first pose received)" if rover._got.is_set() else "[L0] odom FAIL")
        print("[L0] REMINDER: verify dashboard video + emergency-stop manually before any motion rung.")
    finally:
        rover.disconnect()


if __name__ == "__main__":
    main()
