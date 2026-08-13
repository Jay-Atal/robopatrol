"""AprilTag localization layer for the UGV Beast (step 1 of the backend spine).

Odom drifts and native Nav2/goto doesn't run on the bare rover, so metric
point-to-point relies on re-anchoring the drifting odom frame to an absolute
``map`` frame using AprilTags at known, fixed poses. Cloud pose-injection is
blocked (twin.pose.set == NotImplementedError), so the correction is kept
CLIENT-SIDE here: we maintain a running ``T_map_odom`` offset and re-zero it
whenever a tag is seen.

Frames (all reduced to SE(2) on the floor plane — x, y, yaw):
  map   : fixed environment frame; waypoints live here.
  odom  : drifting wheel-odom frame from subscribe_position.
  base  : robot base_link.
  cam   : camera optical frame.
  tag_i : each tag, fixed in map.

Correction per detection:
  T_map_base = T_map_tag[i] . inv(T_cam_tag) . inv(T_base_cam)
  T_map_odom = T_map_base   . inv(T_odom_base)      # snap the offset
corrected odom pose used by drive_to:
  T_map_base_est = T_map_odom . T_odom_base         # continuous, re-zeroed at tags

The SE(2) algebra + Localizer + tag-map config are pure-numpy and unit-tested
in __main__ (no hardware). The pieces that need the real robot are marked
HARDWARE TODO: (a) camera intrinsics from a checkerboard, (b) the optical->base
projection sign check, (c) T_base_cam mount extrinsic.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np


# --- SE(2) core -------------------------------------------------------------
# A pose is (x, y, yaw). Its homogeneous matrix is 3x3. These are exact and
# fully testable offline — the load-bearing algebra of the whole layer.

Pose2 = Tuple[float, float, float]


def se2_matrix(x: float, y: float, yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, x], [s, c, y], [0.0, 0.0, 1.0]])


def se2_from_matrix(m: np.ndarray) -> Pose2:
    return float(m[0, 2]), float(m[1, 2]), math.atan2(m[1, 0], m[0, 0])


def se2_inv(m: np.ndarray) -> np.ndarray:
    R = m[:2, :2]
    t = m[:2, 2]
    Ri = R.T
    ti = -Ri @ t
    out = np.eye(3)
    out[:2, :2] = Ri
    out[:2, 2] = ti
    return out


def se2_compose(*mats: np.ndarray) -> np.ndarray:
    out = np.eye(3)
    for m in mats:
        out = out @ m
    return out


def wrap_angle(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


# --- Tag map ----------------------------------------------------------------

@dataclass
class TagMap:
    """tag_id -> fixed pose (x, y, yaw) in the map frame. Meters, radians.

    Source of truth for where each tag physically is. Persist to JSON, or (later)
    mirror into Cyberwave waypoint metadata so it's shared server-side.
    """

    poses: Dict[int, Pose2] = field(default_factory=dict)

    def matrix(self, tag_id: int) -> Optional[np.ndarray]:
        p = self.poses.get(tag_id)
        return se2_matrix(*p) if p is not None else None

    def save(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump({str(k): list(v) for k, v in self.poses.items()}, f, indent=2)

    @classmethod
    def load(cls, path: str) -> "TagMap":
        with open(path) as f:
            raw = json.load(f)
        return cls({int(k): tuple(v) for k, v in raw.items()})


# --- Camera model -----------------------------------------------------------

@dataclass
class CameraModel:
    """Pinhole intrinsics K (3x3) + distortion. HARDWARE TODO: fill via
    calibrate_from_images(). The 640x480 / 153.5deg lens is very wide — must
    be calibrated, not assumed."""

    K: np.ndarray
    dist: np.ndarray

    def save(self, path: str) -> None:
        np.savez(path, K=self.K, dist=self.dist)

    @classmethod
    def load(cls, path: str) -> "CameraModel":
        d = np.load(path)
        return cls(K=d["K"], dist=d["dist"])


def camera_from_specs(width=1280, height=720, hfov_deg=90.0, vfov_deg=60.0):
    """Approximate pinhole K from the UGV Beast camera's published FOV.

    NOTE: assumes zero lens distortion — this rover's lens is very wide (~150deg
    diagonal) so this is only good enough for VO feasibility / rough tag pose.
    For accuracy, replace with a real checkerboard calibration (camera.npz).
    """
    fx = (width / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
    fy = (height / 2.0) / math.tan(math.radians(vfov_deg) / 2.0)
    K = np.array([[fx, 0, width / 2.0], [0, fy, height / 2.0], [0, 0, 1.0]])
    return CameraModel(K=K, dist=np.zeros(5))


def calibrate_from_images(image_paths, board=(9, 6), square_m=0.025):
    """Standard checkerboard calibration -> CameraModel. Offline (needs saved
    images of a printed board). Returns (CameraModel, rms_reproj_error)."""
    import cv2

    objp = np.zeros((board[0] * board[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:board[0], 0:board[1]].T.reshape(-1, 2) * square_m
    objpoints, imgpoints, shape = [], [], None
    for p in image_paths:
        img = cv2.imread(p)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        shape = gray.shape[::-1]
        ok, corners = cv2.findChessboardCorners(gray, board, None)
        if ok:
            objpoints.append(objp)
            imgpoints.append(corners)
    if len(objpoints) < 5:
        raise RuntimeError(f"Only {len(objpoints)} usable board views; need >=5")
    rms, K, dist, _, _ = cv2.calibrateCamera(objpoints, imgpoints, shape, None, None)
    return CameraModel(K=K, dist=dist), float(rms)


# --- Tag detection ----------------------------------------------------------

def optical_pose_to_se2(pose_R: np.ndarray, pose_t: np.ndarray) -> np.ndarray:
    """Convert a 3D tag pose in the camera OPTICAL frame to T_cam_tag in SE(2).

    Optical convention (OpenCV / pupil-apriltags): x=right, y=down, z=forward.
    Base/plane convention (REP-103): x=forward, y=left. Camera assumed mounted
    level and facing forward.

        plane_x (forward) =  t_z
        plane_y (left)    = -t_x
        yaw               =  atan2(-R[0,2], R[2,2])   # tag heading about vertical

    HARDWARE TODO: verify these signs once on the real rover — put a tag dead
    ahead and confirm x>0, y~0, yaw~0. This one function is the only place
    mount/optical conventions live.
    """
    t = np.asarray(pose_t, dtype=float).reshape(-1)   # (3,1) -> (3,)
    R = np.asarray(pose_R, dtype=float)
    x = float(t[2])
    y = float(-t[0])
    yaw = math.atan2(-R[0, 2], R[2, 2])
    return se2_matrix(x, y, yaw)


class TagDetector:
    """Wraps pupil-apriltags to detect tag36h11 and estimate T_cam_tag (SE2)."""

    def __init__(self, camera: CameraModel, tag_size_m: float, family="tag36h11"):
        from pupil_apriltags import Detector

        self.camera = camera
        self.tag_size = tag_size_m
        self._det = Detector(families=family)
        # pupil-apriltags wants (fx, fy, cx, cy)
        K = camera.K
        self._cam_params = (K[0, 0], K[1, 1], K[0, 2], K[1, 2])

    def detect(self, frame_bgr: np.ndarray) -> List[Tuple[int, np.ndarray]]:
        """Return [(tag_id, T_cam_tag_se2), ...] for every tag in the frame."""
        import cv2

        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        results = self._det.detect(
            gray, estimate_tag_pose=True,
            camera_params=self._cam_params, tag_size=self.tag_size,
        )
        out = []
        for r in results:
            out.append((int(r.tag_id), optical_pose_to_se2(r.pose_R, r.pose_t)))
        return out


# --- Localizer --------------------------------------------------------------

class Localizer:
    """Holds the client-side map<-odom correction and applies it to odom poses.

    Feed it odom poses continuously and tag detections opportunistically; ask it
    for the corrected map-frame pose that drive_to should steer on.
    """

    def __init__(self, tag_map: TagMap, T_base_cam: np.ndarray):
        self.tag_map = tag_map
        self.T_base_cam = T_base_cam           # camera mount on base (SE2)
        self.T_map_odom = np.eye(3)            # correction; identity until first tag
        self.anchored = False
        self.last_tag_id: Optional[int] = None

    def update_from_detection(
        self, tag_id: int, T_cam_tag: np.ndarray, odom_pose: Pose2
    ) -> bool:
        """Snap the map<-odom offset from one tag sighting. Returns True if the
        tag is known and the correction was applied."""
        T_map_tag = self.tag_map.matrix(tag_id)
        if T_map_tag is None:
            return False
        T_odom_base = se2_matrix(*odom_pose)
        # T_map_base = T_map_tag . inv(T_cam_tag) . inv(T_base_cam)
        T_map_base = se2_compose(T_map_tag, se2_inv(T_cam_tag), se2_inv(self.T_base_cam))
        self.T_map_odom = se2_compose(T_map_base, se2_inv(T_odom_base))
        self.anchored = True
        self.last_tag_id = tag_id
        return True

    def correct(self, odom_pose: Pose2) -> Pose2:
        """Corrected map-frame pose = T_map_odom . T_odom_base."""
        return se2_from_matrix(se2_compose(self.T_map_odom, se2_matrix(*odom_pose)))


# --- Offline self-test ------------------------------------------------------

def _selftest():
    # Round-trip and inverse.
    for p in [(0, 0, 0), (1.5, -2.0, 0.7), (-3, 4, -2.9)]:
        m = se2_matrix(*p)
        assert np.allclose(se2_compose(m, se2_inv(m)), np.eye(3), atol=1e-9)
        assert np.allclose(se2_from_matrix(m), p, atol=1e-9)

    # Localizer: place a tag at a known map pose, put the robot at a known map
    # pose, synthesize the odom + camera observation, and check correct()
    # recovers the true map pose regardless of odom drift offset.
    tag_map = TagMap({7: (5.0, 1.0, math.pi / 2)})
    T_base_cam = se2_matrix(0.10, 0.0, 0.0)     # cam 10cm ahead of base, level
    loc = Localizer(tag_map, T_base_cam)

    true_map_base = (4.0, 1.0, 0.0)             # ground truth robot pose in map
    # Odom is drifted: same physical motion, arbitrary offset O.
    O = se2_matrix(12.3, -7.7, 1.1)             # unknown drift T_map_odom_true^-1-ish
    T_odom_base = se2_compose(se2_inv(O), se2_matrix(*true_map_base))
    odom_pose = se2_from_matrix(T_odom_base)

    # Synthesize what the camera would see: T_cam_tag = inv(T_map_cam) . T_map_tag
    T_map_cam = se2_compose(se2_matrix(*true_map_base), T_base_cam)
    T_cam_tag = se2_compose(se2_inv(T_map_cam), tag_map.matrix(7))

    assert loc.update_from_detection(7, T_cam_tag, odom_pose)
    got = loc.correct(odom_pose)
    assert np.allclose(got, true_map_base, atol=1e-9), got

    # Unknown tag id is ignored.
    assert not loc.update_from_detection(99, np.eye(3), odom_pose)
    print("localization self-test OK")


if __name__ == "__main__":
    _selftest()
