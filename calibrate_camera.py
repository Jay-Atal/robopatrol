"""calibrate_camera.py — real fisheye calibration of the rover cam (kills map noise).

Spec calib (calib_from_specs) guesses f and assumes zero distortion; on a 153 deg
lens that badly warps off-center tags -> noisy pose -> noisy map. This captures a
printed checkerboard from the rover cloud cam and computes a true cv2.fisheye model
(K + distortion), so frames can be undistorted before tag detection.

Steps:
  1. Make + print a board:
       python calibrate_camera.py --make-board            # writes board.png
     Print it, tape FLAT to stiff card, measure one square edge in meters.
  2. Capture (rover live): hold/prop the board in view; press SPACE when the green
     corners lock on. Get ~15+ views: near/far, tilted, and board in the CORNERS of
     the frame (that is where distortion lives). q when done.
       python calibrate_camera.py --cols 9 --rows 6 --square 0.024
  3. It calibrates, prints RMS reproj error, saves camera.npz (fisheye format).

RMS < ~1.0 px is good. Then re-run tag_view — detection auto-undistorts.

Usage:
  ../sentry-mvp/.venv/bin/python calibrate_camera.py --make-board
  ../sentry-mvp/.venv/bin/python calibrate_camera.py --cols 9 --rows 6 --square 0.024
  ../sentry-mvp/.venv/bin/python calibrate_camera.py --from caps --cols 9 --rows 6 --square 0.024
"""

import argparse
import glob
import os

import cv2
import numpy as np

import config


def make_board(cols=9, rows=6, sq_px=120, path="board.png"):
    """Printable checkerboard with (cols x rows) INTERNAL corners = (cols+1)x(rows+1) squares."""
    W, H = (cols + 1) * sq_px, (rows + 1) * sq_px
    img = np.zeros((H, W), np.uint8)
    for r in range(rows + 1):
        for c in range(cols + 1):
            if (r + c) % 2 == 0:
                img[r * sq_px:(r + 1) * sq_px, c * sq_px:(c + 1) * sq_px] = 255
    img = cv2.copyMakeBorder(img, 60, 60, 60, 60, cv2.BORDER_CONSTANT, value=255)
    cv2.putText(img, f"{cols}x{rows} internal corners - print flat, measure one square (m)",
                (60, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 0, 2)
    cv2.imwrite(path, img)
    print(f"wrote {path} — print, tape flat, measure a square edge -> --square")


def find_corners(gray, pattern):
    ok, corners = cv2.findChessboardCorners(
        gray, pattern,
        cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE + cv2.CALIB_CB_FAST_CHECK)
    if ok:
        crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.1)
        corners = cv2.cornerSubPix(gray, corners, (5, 5), (-1, -1), crit)
    return ok, corners


def calibrate(objpoints, imgpoints, size, target_rms=0.8, min_views=8):
    """Pinhole + rational distortion model (handles a wide lens over the region the
    board actually covers), with iterative worst-view pruning. The fisheye model
    needs board coverage at the true frame edges; the rational pinhole model fits
    the central operating region well and is far more forgiving of partial coverage."""
    op = [o.copy() for o in objpoints]
    ip = [c.copy() for c in imgpoints]
    flags = cv2.CALIB_RATIONAL_MODEL
    while True:
        rms, K, dist, rv, tv = cv2.calibrateCamera(op, ip, size, None, None, flags=flags)
        errs = []
        for i in range(len(op)):
            proj, _ = cv2.projectPoints(op[i], rv[i], tv[i], K, dist)
            errs.append(float(np.sqrt(((proj.reshape(-1, 2) - ip[i].reshape(-1, 2)) ** 2).sum(1)).mean()))
        worst = int(np.argmax(errs))
        print(f"  views={len(op)} rms={rms:.2f}px worst={errs[worst]:.1f}px")
        if rms < target_rms or len(op) <= min_views:
            return rms, K, dist, len(op)
        del op[worst]; del ip[worst]


def save_calib(K, dist, size, alpha=0.0):
    """Save pinhole+distortion + the undistort target matrix. alpha=0 crops to all-valid."""
    w, h = size
    K_new, _ = cv2.getOptimalNewCameraMatrix(K, dist, (w, h), alpha, (w, h))
    np.savez(config.CALIB_PATH, K=K, dist=dist, K_new=K_new,
             size=np.array([w, h]), model="pinhole_dist")
    print(f"saved {config.CALIB_PATH} (pinhole+dist). K_new f=({K_new[0,0]:.0f},{K_new[1,1]:.0f})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--make-board", action="store_true")
    ap.add_argument("--cols", type=int, default=9, help="internal corners across")
    ap.add_argument("--rows", type=int, default=6, help="internal corners down")
    ap.add_argument("--square", type=float, default=0.024, help="square edge in meters")
    ap.add_argument("--from", dest="src", help="calibrate from a dir of saved JPGs instead of live")
    ap.add_argument("--sim", action="store_true")
    ap.add_argument("--min", type=int, default=12, help="min good views before calibrating")
    args = ap.parse_args()

    if args.make_board:
        make_board(args.cols, args.rows)
        return

    pattern = (args.cols, args.rows)
    objp = np.zeros((1, args.cols * args.rows, 3), np.float32)
    objp[0, :, :2] = np.mgrid[0:args.cols, 0:args.rows].T.reshape(-1, 2) * args.square
    objpoints, imgpoints = [], []
    size = None

    if args.src:  # offline from saved images
        for p in sorted(glob.glob(os.path.join(args.src, "*.jpg"))):
            g = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2GRAY)
            size = g.shape[::-1]
            ok, corners = find_corners(g, pattern)
            print(f"  {p}: {'OK' if ok else 'no board'}")
            if ok:
                objpoints.append(objp); imgpoints.append(corners)
    else:         # live capture from the rover
        from rover import Rover
        os.makedirs("caps", exist_ok=True)
        rover = Rover(live=not args.sim)
        try:
            rover.wait_first_pose(timeout=15.0)
            print("[calib] SPACE=grab when corners lock, q=finish. Vary pose; fill the frame corners.")
            while True:
                frame = rover.get_frame()
                if frame is None:
                    continue
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                size = gray.shape[::-1]
                ok, corners = find_corners(gray, pattern)
                disp = frame.copy()
                if ok:
                    cv2.drawChessboardCorners(disp, pattern, corners, ok)
                cv2.putText(disp, f"grabs:{len(objpoints)} board:{'YES' if ok else 'no'} "
                            "(SPACE grab, q done)", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0) if ok else (0, 0, 255), 2)
                cv2.imshow("calibrate", disp)
                k = cv2.waitKey(30) & 0xFF
                if k == ord("q"):
                    break
                if k == ord(" ") and ok:
                    objpoints.append(objp); imgpoints.append(corners)
                    cv2.imwrite(f"caps/cap_{len(objpoints):02d}.jpg", frame)
                    print(f"  grabbed {len(objpoints)}")
        finally:
            cv2.destroyAllWindows()
            rover.disconnect()

    if len(objpoints) < args.min:
        raise SystemExit(f"only {len(objpoints)} good views (need >= {args.min}). "
                         "Capture more, varied angles/positions.")
    print(f"[calib] calibrating on {len(objpoints)} views (pruning worst)...")
    rms, K, dist, nviews = calibrate(objpoints, imgpoints, size)
    print(f"[calib] FINAL RMS = {rms:.3f} px on {nviews} views  (want < ~1.0)")
    save_calib(K, dist, size)
    print("[calib] done — re-run tag_view; detection now undistorts automatically.")


if __name__ == "__main__":
    main()
