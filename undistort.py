"""undistort.py — Camera loader that yields tag-detection params + an undistort step.

Two calibration formats live in camera.npz:
  * pinhole (from calib_from_specs.py): keys K, dist  -> no real undistort (identity).
  * fisheye (from calibrate_camera.py):  keys fisheye_K, fisheye_D, K_new, size
        -> remaps each frame to a rectilinear image so AprilTag pose is read through
           corrected geometry (removes the 153 deg distortion that dominates map noise).

detect(...) always runs on Camera.undistort(frame) with Camera.cam_params.
"""

import cv2
import numpy as np


class Camera:
    def __init__(self, npz_path):
        d = np.load(npz_path)
        keys = set(d.files)
        self.rectify = False
        if "fisheye_D" in keys:                      # real fisheye calibration
            self.rectify = True
            K = d["fisheye_K"]; D = d["fisheye_D"]; K_new = d["K_new"]
            w, h = int(d["size"][0]), int(d["size"][1])
            self._map1, self._map2 = cv2.fisheye.initUndistortRectifyMap(
                K, D, np.eye(3), K_new, (w, h), cv2.CV_16SC2)
            Kp = K_new
        elif "K_new" in keys:                         # pinhole + distortion calibration
            self.rectify = True
            K = d["K"]; dist = d["dist"]; K_new = d["K_new"]
            w, h = int(d["size"][0]), int(d["size"][1])
            self._map1, self._map2 = cv2.initUndistortRectifyMap(
                K, dist, None, K_new, (w, h), cv2.CV_16SC2)
            Kp = K_new
        else:                                         # spec pinhole (dist=0): no rectify
            Kp = d["K"]
        self.fisheye = self.rectify   # kept for the existing print in tag_view
        self.cam_params = (float(Kp[0, 0]), float(Kp[1, 1]), float(Kp[0, 2]), float(Kp[1, 2]))

    def undistort(self, frame):
        if not self.rectify:
            return frame
        return cv2.remap(frame, self._map1, self._map2, cv2.INTER_LINEAR)
