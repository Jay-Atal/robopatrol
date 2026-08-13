"""Central config for the nav project — loads .env once, fails fast on missing keys.

Trimmed to what the tag-anchored A->B nav spine needs. Perception/coverage/depth
tuning from the old prototype is intentionally dropped; add back per-rung as needed.
"""

import os
from dotenv import load_dotenv

load_dotenv()  # nav/.env -> symlink to ../sentry-mvp/.env

# --- Cyberwave platform ---
CYBERWAVE_API_KEY = os.getenv("CYBERWAVE_API_KEY")
ENVIRONMENT_ID = os.getenv("CYBERWAVE_ENVIRONMENT_ID")
TWIN_ID = os.getenv("CYBERWAVE_TWIN_ID")
ASSET = os.getenv("CYBERWAVE_ASSET", "waveshare/ugv-beast")

# --- Motion primitives (open-loop teleop verbs) ---
STEP_DIST = float(os.getenv("STEP_DIST", "0.15"))   # meters per forward step
BACKUP_DIST = float(os.getenv("BACKUP_DIST", "0.15"))
SETTLE = float(os.getenv("SETTLE", "1.4"))          # seconds after a verb for motion + odom

# --- Tags / localization ---
# tag36h11 physical edge length in meters (black square). MEASURE your printed tag.
TAG_SIZE_M = float(os.getenv("TAG_SIZE_M", "0.10"))
CALIB_PATH = os.getenv("CALIB_PATH", "camera.npz")   # checkerboard calibration (L2)
TAG_MAP_PATH = os.getenv("TAG_MAP_PATH", "tag_map.json")
# Camera mount offset ahead of the base center (m), on the pan axis. Rough is fine.
MOUNT_X = float(os.getenv("MOUNT_X", "0.12"))
MOUNT_Y = float(os.getenv("MOUNT_Y", "0.0"))


def require(*, need_robot=True):
    """Raise with a clear message if a required credential is missing."""
    missing = []
    if need_robot:
        if not CYBERWAVE_API_KEY:
            missing.append("CYBERWAVE_API_KEY")
        if not ENVIRONMENT_ID:
            missing.append("CYBERWAVE_ENVIRONMENT_ID")
        if not TWIN_ID:
            missing.append("CYBERWAVE_TWIN_ID")
    if missing:
        raise RuntimeError(
            "Missing required config (set in .env): " + ", ".join(missing)
        )
