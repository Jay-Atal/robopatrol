"""Generate tag36h11 PNGs to display on screen or print.

Uses OpenCV's aruco APRILTAG_36h11 dictionary — same family/IDs pupil-apriltags
detects, so a tag made here is detectable by the real pipeline. Adds a white
quiet-zone border (required for detection).

Usage:
  ../sentry-mvp/.venv/bin/python gen_tag.py 0                 # one tag id 0 -> tags/tag_0.png
  ../sentry-mvp/.venv/bin/python gen_tag.py 0-20              # a range
  ../sentry-mvp/.venv/bin/python gen_tag.py 5 --px 900 --out tags
"""

import argparse
import os

import cv2
import cv2.aruco as aruco
import numpy as np


def make_tag(tag_id, px=800, border_frac=0.15):
    d = aruco.getPredefinedDictionary(aruco.DICT_APRILTAG_36h11)
    marker = aruco.generateImageMarker(d, tag_id, px)          # black tag, no quiet zone
    b = int(px * border_frac)
    canvas = np.full((px + 2 * b, px + 2 * b), 255, dtype=np.uint8)  # white quiet zone
    canvas[b:b + px, b:b + px] = marker
    # label the id underneath (does not affect detection — outside the quiet zone)
    canvas = cv2.copyMakeBorder(canvas, 0, 60, 0, 0, cv2.BORDER_CONSTANT, value=255)
    cv2.putText(canvas, f"tag36h11  id={tag_id}", (b, px + 2 * b + 42),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, 0, 2, cv2.LINE_AA)
    return canvas


def parse_ids(spec):
    if "-" in spec:
        lo, hi = spec.split("-")
        return list(range(int(lo), int(hi) + 1))
    return [int(spec)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ids", help="tag id, or range like 0-20")
    ap.add_argument("--px", type=int, default=800, help="tag pixel size (excl. border)")
    ap.add_argument("--out", default="tags", help="output dir")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    for tid in parse_ids(args.ids):
        img = make_tag(tid, px=args.px)
        path = os.path.join(args.out, f"tag_{tid}.png")
        cv2.imwrite(path, img)
        print(f"wrote {path}")
    print("Print with the white border intact. Measure the BLACK square edge -> TAG_SIZE_M.")


if __name__ == "__main__":
    main()
