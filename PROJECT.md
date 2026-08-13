# RoboPatrol — Cyberwave Builders Demo Day Submission

| | |
|---|---|
| **Builder** | Jay Atal |
| **Team name** | UGV Rover |
| **Category** | Solo |
| **Track** | BUILD (live demo — it runs) |
| **Robot** | RoboPatrol — a Waveshare **UGV Beast** (tracked rover, wide-FOV fisheye camera, pan/tilt gimbal) |
| **Platform** | **Cyberwave** cloud SDK (twin, telemetry, camera stream, drive verbs, gimbal) |
| **Stack** | Python, Computer Vision (OpenCV, AprilTags), pose-graph optimization, LLMs (research/design) |

---

## The idea I set out to build

> *Use the robot to map out an apartment and monitor it for security and safety
> issues — detect whether unknown people have entered, if candles have been left
> burning, or if windows/doors have been left open.*

A roaming indoor **safety sentry**: the rover patrols, watches, and alerts.

## What I actually built

Getting a robot to *watch* an apartment turned out to depend entirely on a harder,
unglamorous problem underneath it: **the robot has to reliably know where it is and
get where it's going.** On this hardware — driven over a cloud platform with a laggy
camera, a rover that ignores requested move distances, and no usable wheel heading —
that was the real mountain. So the project became a working, honest solution to it:

**A tag-anchored indoor navigation stack on Cyberwave:**

1. **Print & place AprilTags** as fixed reference landmarks.
2. **Map** the space by driving it — tag pair co-visibilities feed a **robust pose-graph
   optimizer** (Gauss–Newton + Huber + outlier-edge rejection) that stays globally
   consistent despite AprilTag pose ambiguity.
3. **Localize** by multi-tag **resection with consensus** (reject flipped/outlier tags),
   deriving a reliable **heading from tag bearings** rather than the tags' flip-prone
   orientation.
4. **Navigate** to **waypoints** placed on a live clickable map, with a controller built
   around the rover's real behaviour: fixed ~0.45 m motion bursts, self-calibrated turn
   direction, camera-lag-safe sync, and scan-to-recover when a tag is lost.

Live, the rover maps a room, then drives itself between clicked waypoints — turning to
face each target and stopping near it — with the camera view, tag detections, and
top-down map all shown in real time.

## Why this is a Cyberwave project (Use of Cyberwave — 30%)

Every physical capability runs **through the Cyberwave SDK**, nothing bypasses it:

- Physical-vs-simulation twin selection (`affect`), twin + environment binding.
- **Live WebRTC camera stream** (`camera.get_video`) — the same real-time feed as the dashboard; the key fix for control lag.
- Wheel-odometry telemetry (`subscribe_position`).
- Teleop drive verbs (`move_forward` / `turn_left` / `turn_right`) and the pan/tilt gimbal over MQTT.
- Dashboard supervision + emergency stop during every hardware run.

The application layer adds only what the bare rover lacks: tag localization, the map, and the navigation policy.

## Technical highlights (Technical Execution — 20%, Innovation — 20%)

- **Robust map optimization.** AprilTags on a wide fisheye suffer *pose ambiguity* — the orientation estimate flips ~180°. A plain least-squares map lets a few flipped observations corrupt everything. A **Huber kernel + iterative outlier-edge rejection** cut median edge inconsistency **~5.5×** (0.38 → 0.07 m) while keeping every tag. (Approach informed by TagSLAM / robust pose-graph SLAM literature.)
- **Bearing-based heading.** The *direction to* a tag is stable even when its orientation flips — so heading is computed from tag bearings + the reliable resected position, sidestepping the ambiguity that wrecks yaw-based steering.
- **Consensus localization.** When tags disagree, the largest agreeing cluster wins and outliers are rejected — no more averaging conflicting tags into a phantom pose.
- **Hardware-honest control.** The rover moves a *fixed* ~0.45 m burst regardless of the requested distance, and its turn magnitude/direction are unknown — so the controller works in motion quanta, **self-calibrates the turn sign**, learns the real per-command turn amount, and uses overshoot-stop for arrival.
- **Async + resync architecture.** A background thread pulls the live stream; poses roll through a median buffer with a physical-jump gate; after each move it **re-syncs** to fresh post-move frames — so the UI and control never stall on the ~1–2 s cloud lag.

## Real-world impact (20%)

Reliable, repeatable indoor localization + waypoint navigation from **cheap printed
tags and one camera** — no LiDAR, no pre-built map — is the foundation for exactly the
original sentry vision (patrol routes, revisit points to inspect) and for home
assistance, inventory checks, and monitoring. The stack is deliberately platform-first,
so it rides on top of whatever a Cyberwave-connected robot already provides.

## Blockers & what I learned (the honest part)

The four weeks were mostly a fight with hardware/platform reality, and each fight is
baked into the design:

- **AprilTag pose ambiguity** was the recurring villain — it flipped headings and map edges. Fixed with robust optimization + bearing-heading + consensus.
- **Cloud camera lag (~1–2 s)** made the robot act on stale views. Fixed by switching to the live WebRTC stream and an async grabber + resync.
- **The rover ignores requested move distances** (fixed ~0.45 m bursts) and has **weak, unknown-direction turns** — diagnosed from session logs, handled by coarse-quantum control + self-calibration.
- **Single-tag coverage** is the remaining reliability limit: with only one tag visible there's no cross-check, so a flip can't be out-voted. The practical fix is tag placement (≥2 tags visible along paths), which is ongoing.

The **safety/perception layer** (person/candle/open-window detection) from the original
pitch was scoped down in favour of nailing the navigation foundation it depends on — a
deliberate trade I'd make again, and the clearest next step.

## Next steps

- Add the sentry perception layer (YOLO + an LLM scene check) at waypoints — the original safety mission, now on a reliable base.
- Denser tag coverage + the detection-time ambiguity gate for single-tag robustness.
- Gimbal-based tag tracking so the camera, not the whole body, hunts for tags.

## Run it

See **[README.md](README.md)** for the full setup and the print → calibrate → map →
navigate walkthrough.
