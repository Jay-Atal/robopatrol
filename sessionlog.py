"""sessionlog.py — timestamped per-session recorder for objective review.

Writes sessions/<timestamp>/:
  events.jsonl  — one JSON line per tick and per action, all with a relative time t
                  and wall-clock; captures odom, detected tags (id/range/bearing/margin),
                  resected robot pose, commanded gimbal pan, target, driving state, and
                  every turn/step with COMMANDED vs MEASURED displacement.
  frames/<t>.jpg — the annotated camera view, throttled (default ~2/s).
  meta.json     — calib + tag map + config captured once at start.

Purpose: when the robot misbehaves (overshoots, camera doesn't pan, wrong-way turn),
replay the log to see exactly what was commanded vs what the sensors reported —
e.g. does gimbal pan change while the tag bearing does NOT respond (gimbal dead)?
"""

import json
import os
import time

import cv2


class SessionLogger:
    def __init__(self, root="sessions", meta=None, frame_period=0.5):
        ts = time.strftime("%Y%m%d_%H%M%S")
        self.dir = os.path.join(root, ts)
        os.makedirs(os.path.join(self.dir, "frames"), exist_ok=True)
        self._f = open(os.path.join(self.dir, "events.jsonl"), "w")
        self.t0 = time.time()
        self._last_frame = 0.0
        self.frame_period = frame_period
        if meta is not None:
            with open(os.path.join(self.dir, "meta.json"), "w") as m:
                json.dump(meta, m, indent=2, default=str)
        print(f"[log] recording session -> {self.dir}")

    def event(self, kind, **data):
        rec = {"t": round(time.time() - self.t0, 3),
               "wall": time.strftime("%H:%M:%S"), "kind": kind}
        rec.update(data)
        self._f.write(json.dumps(rec, default=lambda o: round(float(o), 4)) + "\n")
        self._f.flush()

    def maybe_frame(self, img):
        """Save the annotated view, throttled. Returns the saved path or None."""
        now = time.time()
        if now - self._last_frame < self.frame_period:
            return None
        self._last_frame = now
        t = round(now - self.t0, 3)
        path = os.path.join(self.dir, "frames", f"{t:09.3f}.jpg")
        cv2.imwrite(path, img)
        return path

    def close(self):
        try:
            self._f.close()
        except Exception:
            pass


class VideoRecorder:
    """Writes one mp4 per named stream (raw / tags / map / composed) into a dir.
    Each stream fixes its size from its first frame; frames written live and the
    files are finalized on close() — so Ctrl-C still yields playable videos.

    fps is nominal (the real loop is lag-paced and slower), so the video plays
    faster than real time; re-time in an editor if needed."""

    def __init__(self, out_dir, fps=8):
        self.dir = out_dir
        self.fps = fps
        self._w = {}   # name -> (writer, (w, h))

    def add(self, name, frame):
        if frame is None:
            return
        h, w = frame.shape[:2]
        if name not in self._w:
            path = os.path.join(self.dir, f"{name}.mp4")
            # avc1 = H.264, plays in QuickTime/browsers/editors; mp4v is VLC-only fallback
            wr = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"avc1"), self.fps, (w, h))
            if not wr.isOpened():
                wr = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (w, h))
            self._w[name] = (wr, (w, h))
        wr, (ww, hh) = self._w[name]
        if (w, h) != (ww, hh):
            frame = cv2.resize(frame, (ww, hh))
        wr.write(frame)

    def close(self):
        for wr, _ in self._w.values():
            try:
                wr.release()
            except Exception:
                pass
