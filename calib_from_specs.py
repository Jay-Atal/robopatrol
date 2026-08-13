"""L2-lite — derive a CameraModel from the KNOWN camera specs, no checkerboard.

The UGV Beast cam is RGB 640x480, 153.5 deg DIAGONAL FOV, fisheye-ish
(CYBERWAVE_UGV_RESEARCH.md:242,332). A 153 deg lens does NOT obey the rectilinear
pinhole formula f=(w/2)/tan(fov/2) — at this FOV tan blows up and gives f~93 px,
wrong by ~3x even for a centered tag. A fisheye projects r = f*theta (equidistant),
so we derive f from the half-diagonal pixel radius over the half-FOV angle instead.

This is good enough for tag ID + bearing + rough range, and much better when the
tag is centered in frame (least distortion — pan the gimbal to center it, see
l1_tag_scan.py). For metric off-axis accuracy, replace with a real checkerboard
calibration (localization.calibrate_from_images) later.

Writes camera.npz (config.CALIB_PATH) loadable by localization.CameraModel.load.
"""

import math

import numpy as np

import config
from localization import CameraModel


def camera_from_fisheye_specs(width=1280, height=720, diag_fov_deg=153.5):
    """Equidistant-fisheye pinhole approximation. f = r_max_px / theta_max_rad."""
    r_max = math.hypot(width, height) / 2.0            # half-diagonal in pixels
    theta_max = math.radians(diag_fov_deg) / 2.0        # half-FOV in radians
    f = r_max / theta_max
    K = np.array([[f, 0, width / 2.0],
                  [0, f, height / 2.0],
                  [0, 0, 1.0]])
    # dist=0: pure equidistant assumption (no checkerboard to estimate real coeffs).
    return CameraModel(K=K, dist=np.zeros(5)), f, r_max, theta_max


def main():
    cam, f, r_max, theta_max = camera_from_fisheye_specs()
    # what the naive rectilinear formula WOULD have given, for contrast
    f_naive = r_max / math.tan(theta_max)
    print("[L2-lite] specs: 1280x720 (measured from actual cloud frame), 153.5 deg diag FOV, fisheye")
    print(f"[L2-lite] half-diag r_max = {r_max:.1f} px, half-FOV = {math.degrees(theta_max):.2f} deg")
    print(f"[L2-lite] equidistant f = {f:.1f} px   (correct for this lens)")
    print(f"[L2-lite] naive pinhole f = {f_naive:.1f} px   (WRONG ~{f/f_naive:.1f}x off — do not use)")
    print(f"[L2-lite] K =\n{cam.K}")
    cam.save(config.CALIB_PATH)
    print(f"[L2-lite] wrote {config.CALIB_PATH}  (load with CameraModel.load)")
    print("[L2-lite] NOTE: accurate only near frame center — center tags via gimbal pan.")


if __name__ == "__main__":
    main()
