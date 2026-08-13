# RoboPatrol — Tag-Anchored Indoor Navigation for the Waveshare UGV Beast

RoboPatrol turns a **Waveshare UGV Beast** rover — driven entirely through the
**[Cyberwave](https://cyberwave.com) cloud platform** — into an indoor robot that
**maps a space with printed AprilTags, localizes itself against them, and drives to
waypoints you place on a live map.**

Tags act as fixed reference points. The rover builds a globally-consistent map of
them (pose-graph optimization), figures out where it is by resection, and navigates
point-to-point.

📺 **[Watch the demo on YouTube](https://www.youtube.com/watch?v=YSMIix4m89A)**

---

## What it does (pipeline)

```
print tags → calibrate camera → drive & map (tag_view) → optimize map → place waypoints & navigate (waypoint_nav)
```

- **Localization:** multi-tag resection with **consensus** (reject outlier/ambiguity-flipped tags) and a **reliable heading from tag bearings** (the direction *to* a tag is stable even when its orientation estimate flips).
- **Mapping:** co-visibility of tag pairs → a **robust pose-graph** (Gauss–Newton + Huber kernel + outlier-edge rejection) that stays globally consistent despite AprilTag pose ambiguity.
- **Navigation:** a closed-loop waypoint controller that self-calibrates the rover's unknown turn direction, works in the rover's ~0.45 m fixed motion quanta, is lag-safe, and recovers by scanning when it loses a tag.
- **Async + smooth:** camera frames are pulled on a background thread (live WebRTC, ~real-time) and folded into a rolling-median pose buffer, so the UI and control never stall on the cloud.

---

## Requirements

- **Hardware:** a Waveshare UGV Beast provisioned on Cyberwave (a twin + environment), online.
- **Tags:** printed `tag36h11` AprilTags (this repo generates them). ~15 cm black square on letter/A4 works well.
- **Software:** Python **3.11** (for the `torch`/`av`/`aiortc` wheels), macOS/Linux.

## Setup

```bash
python3.11 -m venv .venv
./.venv/bin/pip install -r requirements.txt

cp .env.example .env      # then fill in your Cyberwave API key, twin/environment ids
```

Set `TAG_SIZE_M` in `.env` to your printed tag's **black-square** edge length (meters).

---

## Step 1 — Print AprilTags

```bash
./.venv/bin/python gen_tag.py 0-20        # writes tags/tag_0.png … tag_20.png
```
Print each on its own sheet, **keep the white border**, tape flat (no curl) at roughly
camera height. Measure the black square and confirm `TAG_SIZE_M`.

Sanity-check detection on your laptop webcam (no robot needed):
```bash
./.venv/bin/python laptop_tag_test.py     # show a tag to the camera, see id + pose
```

## Step 2 — Platform baseline (read-only, no motion)

```bash
./.venv/bin/python l0_platform_check.py   # confirms live camera + odometry via Cyberwave
```

## Step 3 — Calibrate the camera

The UGV Beast lens is a wide (~153°) fisheye at 1280×720. Two options:

```bash
# Quick: derive an approximate model from the known lens specs
./.venv/bin/python calib_from_specs.py

# Accurate: checkerboard calibration (recommended). Print a board, then capture:
./.venv/bin/python calibrate_camera.py --make-board          # -> board.png, print it
./.venv/bin/python calibrate_camera.py --square 0.01         # capture from the rover, SPACE to grab
```
Both write `camera.npz`. Detection auto-undistorts frames using it.

## Step 4 — Map the space

```bash
./.venv/bin/python tag_view.py --log sightings.jsonl
```
A two-panel window opens: **left** = rover camera with tag overlays, **right** = the
live top-down map. Drive with the keyboard and build the map:

- `w/s` forward/back, `a/d` turn, `space` stop, `q` quit.
- Get **two tags co-visible** in the same frame, **close (~1–2 m) and centered** — that's how a new tag links into the map.
- Drive a **loop back to the start** so the graph closes.
- The map panel shows the **live optimized layout + error**; it auto-saves `tag_map.json`. Press `o` to force an optimize.

Review the map offline anytime:
```bash
./.venv/bin/python map_show.py                    # renders tag_map.json + pairwise distances
./.venv/bin/python map_optimize.py --log sightings.jsonl --out tag_map.json   # re-optimize
```

## Step 5 — Place waypoints & navigate

```bash
./.venv/bin/python waypoint_nav.py
```
- **Right-click** open floor on the map → drop a waypoint. **Left-click** a waypoint → select it. `n` saves `waypoints.json`.
- `g` → drive to the selected waypoint. `[` / `]` adjust arrival tolerance. `r` resets localization after you physically move the rover. `space` stop, `q` quit, `w/x/a/d` manual.
- Every run records to `sessions/<timestamp>/`: `events.jsonl` + `raw/tags/map/composed.mp4` for review.

**Tip:** aim for **≥2 tags visible from anywhere on your paths.** With one tag there's no cross-check, so an ambiguity flip can't be out-voted — that's the main source of unreliability.

---

## Repository layout

| File | Role |
|---|---|
| `config.py` | loads `.env`, typed constants |
| `rover.py` | Cyberwave wrapper — twin, live WebRTC camera, odometry, drive verbs, gimbal |
| `localization.py` | SE(2) math, `TagDetector`, tag-map + camera models |
| `undistort.py` | fisheye/pinhole rectification before detection |
| `multitag.py` | multi-tag **resection** with consensus + bearing-heading |
| `map_optimize.py` | **robust pose-graph** map optimizer (Huber + outlier rejection) |
| `controller.py` | **waypoint controller** — turn-to-face, self-cal turn sign, coarse-motion + lag aware |
| `sessionlog.py` | timestamped event log + mp4 recorder |
| `gen_tag.py` | generate printable `tag36h11` PNGs |
| `laptop_tag_test.py` | webcam detection sanity check |
| `calib_from_specs.py` / `calibrate_camera.py` | camera calibration |
| `l0_platform_check.py` | read-only Cyberwave platform check |
| `tag_view.py` | **mapping tool** — drive + live-optimized map + auto-save |
| `map_show.py` | offline map viewer + health report |
| `waypoint_nav.py` | **navigation tool** — clickable map, drive to waypoints |

## Hardware truths this is built around

These were learned the hard way and shape every design decision:

- **Motion is a fixed ~0.45 m burst** per forward command (the distance argument is ignored) → nav works in ~0.45 m quanta, ~0.5 m arrival tolerance.
- **Cloud REST frames lag ~1–2 s;** the WebRTC stream is real-time → we use the stream + a background grabber.
- **Resection jitters / AprilTag pose ambiguity flips** → median buffering + consensus + a robust map optimizer, and heading is taken from tag *bearings*, not the flipping orientation.
- **No usable wheel heading** and **unknown turn polarity** → the controller derives/verifies heading and self-calibrates the turn sign.

## Troubleshooting

- **"no localization" with tags visible** → press `r` (localization gate stuck after moving the rover), or a spot with only 1 tag; add tag coverage.
- **Camera view lags the dashboard** → the WebRTC stream didn't connect; check the startup line, it falls back to the laggy cloud REST.
- **`libavdevice implemented in both cv2 and av`** warning → benign (OpenCV + PyAV both ship libav).
- **Map looks scrambled / robot teleports** → re-run `map_optimize.py`; ensure tags are co-visible in close pairs and you drove a loop.

## Project write-up

See **[PROJECT.md](PROJECT.md)** for the Cyberwave Builders submission: the original
idea, what was actually built, the pivots, and the blockers.

## License

MIT — see [LICENSE](LICENSE).
