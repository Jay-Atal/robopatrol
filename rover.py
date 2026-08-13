"""Cyberwave rover interface — teleop, odometry, camera, gimbal. Salvaged verbatim
behavior from sentry-mvp/robot.py (the verified real-rover core), trimmed of the
random-wander helper the old reactive roamer used.

Verified real-rover facts this wraps:
  * Only teleop verbs drive the bare UGV Beast (move_forward / turn_left / turn_right).
    navigation.goto is silently dropped (no SLAM map). Movement is open-loop verbs.
  * Odometry publishes POSITION (x,y) only and is MOVEMENT-GATED: an idle rover emits
    nothing, so send a zero-distance move to wake() the publisher before reading.
  * Rotation telemetry is a stub (always identity) -> we never trust a native heading.
  * Camera frames come from the CLOUD stream, not the host webcam.
  * Gimbal look()/camera_move() publish straight to MQTT (bypass has_joints gate);
    actuation on this twin is UNVERIFIED (L1/L7 test), so never depend on it.
"""

import time
import math
import threading

from cyberwave import Cyberwave

import config


class Rover:
    def __init__(self, live=True):
        config.require(need_robot=True)
        self.cw = Cyberwave()  # picks up CYBERWAVE_API_KEY from env
        # "real-world" -> physical robot; "simulation" -> twin only.
        self.cw.affect("real-world" if live else "simulation")
        self.twin = self.cw.twin(
            config.ASSET, twin_id=config.TWIN_ID, environment_id=config.ENVIRONMENT_ID
        )
        self._ensure_mqtt()

        self._pos = {"x": 0.0, "y": 0.0, "z": 0.0}
        self._got = threading.Event()
        self._video = None                 # live WebRTC stream (set by use_stream())
        self.twin.subscribe_position(self._on_position)

    # --- connection ---------------------------------------------------------
    def _ensure_mqtt(self, timeout=8.0):
        self.cw.mqtt.connect()
        deadline = time.time() + timeout
        while not self.cw.mqtt.connected and time.time() < deadline:
            time.sleep(0.1)
        if not self.cw.mqtt.connected:
            raise TimeoutError("MQTT broker not connected within %.0fs" % timeout)

    def disconnect(self):
        try:
            self.stop()
        finally:
            self.cw.disconnect()

    # --- odometry -----------------------------------------------------------
    def _on_position(self, payload):
        p = payload.get("position", payload) if isinstance(payload, dict) else {}
        for k in ("x", "y", "z"):
            if isinstance(p, dict) and k in p:
                self._pos[k] = float(p[k])
        self._got.set()

    def wake(self):
        """Zero-distance move: no motion, but wakes the movement-gated odom publisher."""
        try:
            self.twin.move_forward(distance=0.0)
        except Exception:
            pass

    def wait_first_pose(self, timeout=15.0):
        deadline = time.time() + timeout
        while time.time() < deadline:
            self.wake()
            if self._got.wait(3.0):
                return True
        raise TimeoutError("No odometry within %.0fs — is the rover online?" % timeout)

    def xy(self):
        return self._pos["x"], self._pos["y"]

    # --- movement verbs -----------------------------------------------------
    def stop(self):
        try:
            self.twin.move_forward(distance=0.0)
        except Exception:
            pass

    def step_forward(self, dist=None, settle=None):
        """Drive forward one step; return displacement (m) measured from odom.

        Small displacement => firmware stopped us (obstacle) or we stalled = BLOCKED.
        This measured delta is the stuck-detection + course-over-ground primitive.
        """
        dist = config.STEP_DIST if dist is None else dist
        settle = config.SETTLE if settle is None else settle
        bx, by = self.xy()
        self.twin.move_forward(distance=dist)
        time.sleep(settle)
        x, y = self.xy()
        return math.hypot(x - bx, y - by)

    def step_backward(self, dist=None, settle=None):
        """Reverse a short distance; return displacement (m) from odom.

        BLIND: the camera only faces forward, nothing senses behind. Use only in
        small amounts to unwedge from a close obstacle, never for travel.
        """
        dist = config.BACKUP_DIST if dist is None else dist
        settle = config.SETTLE if settle is None else settle
        bx, by = self.xy()
        self.twin.move_backward(distance=dist)
        time.sleep(settle)
        x, y = self.xy()
        return math.hypot(x - bx, y - by)

    def turn(self, angle_rad, settle=None):
        """Turn in place. Positive = left (CCW), negative = right. Nav doesn't use odom,
        so skip the odom-wake; a short settle keeps bursts of turns fast."""
        settle = 0.5 if settle is None else settle
        if angle_rad >= 0:
            self.twin.turn_left(angle=angle_rad)
        else:
            self.twin.turn_right(angle=-angle_rad)
        time.sleep(settle)

    # --- gimbal (UNVERIFIED actuation on this twin) -------------------------
    PAN_JOINT = "pt_base_link_to_pt_link1"    # revolute, +/-1.57 rad (pan)
    TILT_JOINT = "pt_link1_to_pt_link2"       # revolute, +/-1.57 rad (tilt)

    def _prefix(self):
        return self.cw.mqtt.topic_prefix or ""

    PAN_LIMIT = 3.05    # rad (~175 deg); near-360 pan with a dead zone only at the rear
    TILT_LIMIT = 1.55

    def look(self, pan=None, tilt=None, settle=None):
        """Aim the gimbal to ABSOLUTE angles (radians) via the joint_update topic."""
        positions = {}
        if pan is not None:
            positions[self.PAN_JOINT] = max(-self.PAN_LIMIT, min(self.PAN_LIMIT, float(pan)))
        if tilt is not None:
            positions[self.TILT_JOINT] = max(-self.TILT_LIMIT, min(self.TILT_LIMIT, float(tilt)))
        if not positions:
            return
        # Use the documented aggregated form (target_positions + source_type) — the
        # same wire the SDK's send_joint_commands emits. NOTE: still unconfirmed on
        # this has_joints=false twin; prefer nudge() (verb path) which is confirmed.
        self.cw.mqtt.publish(
            f"{self._prefix()}cyberwave/joint/{config.TWIN_ID}/update",
            {"source_type": "tele", "target_positions": positions, "timestamp": time.time()},
        )
        time.sleep(config.SETTLE if settle is None else settle)

    def look_center(self):
        self.look(pan=0.0, tilt=0.0)

    def recenter(self, settle=None):
        """Recenter the gimbal to pan=tilt=0 via a native saved-motion pose (the READY
        saved_motion route; sentry-native confirms these recenter). Gives an absolute
        0 reference so nudge-counting from here is an absolute angle."""
        ok = False
        for name in ("Zero Pose", "Pose 1"):
            try:
                self.twin.motion.pose(name=name, source_type="tele")
                ok = True
                break
            except Exception:
                continue
        time.sleep(config.SETTLE if settle is None else settle)
        return ok

    def nudge(self, direction, settle=None):
        """One RELATIVE gimbal nudge via a discrete dashboard verb. CONFIRMED to move
        real HW (sentry-native/camera.py); the absolute look() is unconfirmed on this
        has_joints=false twin. Relative only — track pan by counting nudges.
        direction in {camera_left, camera_right, camera_up, camera_down}."""
        assert direction in ("camera_left", "camera_right", "camera_up", "camera_down")
        self.cw.mqtt.publish(
            f"{self._prefix()}cyberwave/twin/{config.TWIN_ID}/command",
            {"source_type": "tele", "command": direction, "data": {}, "timestamp": time.time()},
        )
        time.sleep(config.SETTLE if settle is None else settle)

    # --- camera -------------------------------------------------------------
    def use_stream(self, timeout=15.0):
        """Switch the camera source to the LIVE WebRTC stream (the same low-latency
        feed the dashboard uses, ~real-time) instead of the ~1-2s-stale cloud REST
        latest-frame poll. Falls back to cloud if the stream isn't available."""
        try:
            self._video = self.twin.camera.get_video(timeout=timeout)
            print("[rover] live WebRTC stream connected (low latency)")
            return True
        except Exception as e:
            self._video = None
            print(f"[rover] WebRTC stream unavailable ({type(e).__name__}); using cloud REST")
            return False

    def get_frame(self):
        """Latest ROVER camera frame as a BGR numpy array. Uses the live WebRTC stream
        if started (real-time), else the cloud REST latest-frame (laggy). None if none."""
        v = self._video
        if v is not None:
            try:
                f = v.get_frame("numpy")
                if f is not None:
                    return f
            except Exception:
                pass
        return self.twin.get_frame("numpy", source="cloud")
