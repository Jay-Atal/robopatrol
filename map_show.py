"""map_show.py — view a saved tag_map.json offline (no rover, no Cyberwave).

Renders the top-down tag map, prints the pose table + pairwise distances (a quick
health check: distances should match your real apartment; wild ones = bad tags).

Usage:
  ../sentry-mvp/.venv/bin/python map_show.py                 # window (q to quit)
  ../sentry-mvp/.venv/bin/python map_show.py --png map.png   # save image, no window
  ../sentry-mvp/.venv/bin/python map_show.py --file other_map.json
"""

import argparse
import itertools
import math

import cv2

import config
from localization import TagMap
from tag_view import draw_map


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default=config.TAG_MAP_PATH, help="tag map json")
    ap.add_argument("--png", help="save render to this path instead of showing a window")
    args = ap.parse_args()

    tm = TagMap.load(args.file)
    poses = tm.poses
    print(f"[map_show] {args.file}: {len(poses)} tags")
    print("tag    x       y      yaw")
    for tid in sorted(poses):
        x, y, yaw = poses[tid]
        print(f"{tid:>3}  {x:+.2f}   {y:+.2f}   {math.degrees(yaw):+.0f}deg")

    ids = sorted(poses)
    if len(ids) > 1:
        print("\npairwise distance (m) — compare to your real layout:")
        for a, b in itertools.combinations(ids, 2):
            d = math.hypot(poses[a][0] - poses[b][0], poses[a][1] - poses[b][1])
            print(f"  {a}-{b}: {d:.2f}")

    # render: all tags solid, no robot
    canvas = draw_map(poses, None, set(poses), solid=set(poses))
    if args.png:
        cv2.imwrite(args.png, canvas)
        print(f"\n[map_show] wrote {args.png}")
    else:
        cv2.imshow("map_show", canvas)
        print("\n[map_show] q to close window")
        while cv2.waitKey(100) & 0xFF != ord("q"):
            pass
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
