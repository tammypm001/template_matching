# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "numpy",
#   "opencv-python",
# ]
# ///
"""Detect colored shapes in an image using a hand-drawn 64x64 template.

Usage:
    uv run template_matching.py [image]

With no argument a synthetic scene is generated (press "n" for a new one).

How it works: the HSV range turns both the scene and the drawn template
into single-channel "target color" maps; the template map is additionally
limited to drawn (non-black) pixels. Template matching (TM_CCOEFF_NORMED)
then finds where the colored region in the scene has the drawn shape.
Defaults target green (hue 60); draw with the brush hue and adjust the
HSV sliders to whatever color you want to detect.

Controls:
    Left mouse button (drag)   draw on the 64x64 template
    Right mouse button (drag)  erase
    H min/max, S min/max,
    V min/max                  HSV range used to build the match mask
    draw hue                   color of the brush
    brush                      brush radius in pixels
    score %                    minimum match score to report a detection

An image can also be loaded at runtime with the "o" key (file dialog).

Keys:
    o  open image from disk
    d  toggle detection      r  clear template
    n  new synthetic scene   s  save template to template.png
    q  quit
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

TEMPLATE_SIZE = 64
CANVAS_SCALE = 4
MAX_DETECTIONS = 50
TEMPLATE_FILE = Path("template.png")

W_TEMPLATE = "template"
W_CONTROL = "controls"
W_RESULT = "result"

TB_H_MIN = "H min"
TB_H_MAX = "H max"
TB_S_MIN = "S min"
TB_S_MAX = "S max"
TB_V_MIN = "V min"
TB_V_MAX = "V max"
TB_HUE = "draw hue"
TB_BRUSH = "brush"
TB_SCORE = "score %"

state = {
    "template": np.zeros((TEMPLATE_SIZE, TEMPLATE_SIZE, 3), dtype=np.uint8),
    "scene": None,
    "synthetic": True,
    "dirty": True,
    "detection_on": True,
}


def hsv_to_bgr(h: int, s: int = 255, v: int = 255):
    pixel = np.uint8([[[h, s, v]]])
    return tuple(int(c) for c in cv2.cvtColor(pixel, cv2.COLOR_HSV2BGR)[0, 0])


def hsv_lower_upper(lower, upper) -> tuple[np.ndarray, np.ndarray]:
    return np.array(lower, dtype=np.uint8), np.array(upper, dtype=np.uint8)


def template_features(template: np.ndarray, lower, upper) -> np.ndarray:
    """Single-channel feature map of the drawn template.

    Drawn pixels (non-black) whose color falls inside the HSV range are 255,
    everything else is 0, so matching becomes shape-aware.
    """
    lo, hi = hsv_lower_upper(lower, upper)
    hsv = cv2.cvtColor(template, cv2.COLOR_BGR2HSV)
    color = cv2.inRange(hsv, lo, hi)
    drawn = (cv2.cvtColor(template, cv2.COLOR_BGR2GRAY) > 0).astype(np.uint8) * 255
    return cv2.bitwise_and(color, drawn)


def scene_features(scene: np.ndarray, lower, upper) -> np.ndarray:
    """Single-channel map that is 255 where the scene has the target color."""
    lo, hi = hsv_lower_upper(lower, upper)
    hsv = cv2.cvtColor(scene, cv2.COLOR_BGR2HSV)
    return cv2.inRange(hsv, lo, hi)


def detect(scene_feat: np.ndarray, template_feat: np.ndarray, score_thresh: float):
    """Return [(x, y, score), ...] locations of the template in the scene."""
    if cv2.countNonZero(template_feat) == 0:
        return []
    if scene_feat.shape[0] < template_feat.shape[0] or scene_feat.shape[1] < template_feat.shape[1]:
        return []
    result = cv2.matchTemplate(
        scene_feat.astype(np.float32),
        template_feat.astype(np.float32),
        cv2.TM_CCOEFF_NORMED,
    )
    result = np.nan_to_num(result, nan=0.0)
    ys, xs = np.nonzero(result >= score_thresh)
    scores = result[ys, xs]
    order = np.argsort(scores)[::-1]
    kept: list[tuple[int, int, float]] = []
    radius_sq = (TEMPLATE_SIZE // 2) ** 2
    for i in order:
        if len(kept) >= MAX_DETECTIONS:
            break
        x, y = int(xs[i]), int(ys[i])
        if all((x - kx) ** 2 + (y - ky) ** 2 > radius_sq for kx, ky, _ in kept):
            kept.append((x, y, float(scores[i])))
    return kept


def make_scene(seed=None) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = rng.integers(60, 90, (480, 640), dtype=np.uint8)
    scene = cv2.cvtColor(base, cv2.COLOR_GRAY2BGR)
    for _ in range(10):
        color = hsv_to_bgr(int(rng.integers(0, 180)))
        if rng.random() < 0.5:
            center = (int(rng.integers(40, 600)), int(rng.integers(40, 440)))
            cv2.circle(scene, center, int(rng.integers(15, 40)), color, -1)
        else:
            x, y = int(rng.integers(0, 550)), int(rng.integers(0, 390))
            w, h = int(rng.integers(30, 90)), int(rng.integers(30, 90))
            cv2.rectangle(scene, (x, y), (x + w, y + h), color, -1)
    return scene


def on_trackbar(_value):
    state["dirty"] = True


def hsv_range_from_trackbars():
    lower = (
        cv2.getTrackbarPos(TB_H_MIN, W_CONTROL),
        cv2.getTrackbarPos(TB_S_MIN, W_CONTROL),
        cv2.getTrackbarPos(TB_V_MIN, W_CONTROL),
    )
    upper = (
        cv2.getTrackbarPos(TB_H_MAX, W_CONTROL),
        cv2.getTrackbarPos(TB_S_MAX, W_CONTROL),
        cv2.getTrackbarPos(TB_V_MAX, W_CONTROL),
    )
    return lower, upper


def draw_at(x: int, y: int, erase: bool):
    if not (0 <= x < TEMPLATE_SIZE and 0 <= y < TEMPLATE_SIZE):
        return
    brush = cv2.getTrackbarPos(TB_BRUSH, W_CONTROL)
    if erase:
        color = (0, 0, 0)
    else:
        hue = cv2.getTrackbarPos(TB_HUE, W_CONTROL)
        color = hsv_to_bgr(hue)
    cv2.circle(state["template"], (x, y), brush, color, thickness=-1)
    state["dirty"] = True


def on_mouse(event, x, y, flags, _param):
    if event == cv2.EVENT_LBUTTONDOWN or (event == cv2.EVENT_MOUSEMOVE and flags & cv2.EVENT_FLAG_LBUTTON):
        draw_at(x // CANVAS_SCALE, y // CANVAS_SCALE, erase=False)
    elif event == cv2.EVENT_RBUTTONDOWN or (event == cv2.EVENT_MOUSEMOVE and flags & cv2.EVENT_FLAG_RBUTTON):
        draw_at(x // CANVAS_SCALE, y // CANVAS_SCALE, erase=True)


TRACKBAR_SPECS = [
    (TB_H_MIN, 45, 179),
    (TB_H_MAX, 75, 179),
    (TB_S_MIN, 100, 255),
    (TB_S_MAX, 255, 255),
    (TB_V_MIN, 100, 255),
    (TB_V_MAX, 255, 255),
    (TB_HUE, 60, 179),
    (TB_BRUSH, 3, 16),
    (TB_SCORE, 60, 100),
]


def setup_windows():
    cv2.namedWindow(W_CONTROL)
    cv2.namedWindow(W_TEMPLATE)
    cv2.namedWindow(W_RESULT, cv2.WINDOW_NORMAL)
    for name, value, count in TRACKBAR_SPECS:
        cv2.createTrackbar(name, W_CONTROL, value, count, on_trackbar)
    # highgui does not grow the window to fit all trackbars; size it explicitly
    cv2.resizeWindow(W_CONTROL, 340, 60 * len(TRACKBAR_SPECS) + 40)
    cv2.setMouseCallback(W_TEMPLATE, on_mouse)


def update_views():
    template = state["template"]
    canvas = cv2.resize(
        template,
        (TEMPLATE_SIZE * CANVAS_SCALE, TEMPLATE_SIZE * CANVAS_SCALE),
        interpolation=cv2.INTER_NEAREST,
    )
    cv2.imshow(W_TEMPLATE, canvas)

    scene = state["scene"]
    if scene is None:
        return
    output = scene.copy()
    if state["detection_on"]:
        lower, upper = hsv_range_from_trackbars()
        template_feat = template_features(template, lower, upper)
        scene_feat = scene_features(scene, lower, upper)
        score_thresh = cv2.getTrackbarPos(TB_SCORE, W_CONTROL) / 100.0
        for x, y, score in detect(scene_feat, template_feat, score_thresh):
            cv2.rectangle(output, (x, y), (x + TEMPLATE_SIZE, y + TEMPLATE_SIZE), (0, 255, 255), 2)
            cv2.putText(
                output, f"{score:.2f}", (x, max(15, y - 6)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1,
            )
    cv2.imshow(W_RESULT, output)


def pick_image_path():
    """Open a file dialog and return the chosen path, or None if unavailable/cancelled."""
    root = None
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        path = filedialog.askopenfilename(
            title="Open image",
            filetypes=[
                ("Image files", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff"),
                ("All files", "*.*"),
            ],
        )
        return path or None
    except Exception as exc:
        print(f"image file dialog unavailable ({exc}); pass an image path on the command line instead")
        return None
    finally:
        if root is not None:
            try:
                root.destroy()
            except Exception:
                pass


def open_image():
    path = pick_image_path()
    if not path:
        return
    scene = cv2.imread(path)
    if scene is None:
        print(f"could not read {path!r}")
        return
    state["scene"] = scene
    state["synthetic"] = False
    state["dirty"] = True
    print(f"loaded {path}")


def load_initial_template():
    if TEMPLATE_FILE.exists():
        template = cv2.imread(str(TEMPLATE_FILE))
        if template is not None:
            state["template"] = cv2.resize(template, (TEMPLATE_SIZE, TEMPLATE_SIZE))


def main():
    image_path = sys.argv[1] if len(sys.argv) > 1 else None
    if image_path:
        scene = cv2.imread(image_path)
        if scene is None:
            print(f"could not read {image_path!r}; using a synthetic scene instead")
        else:
            state["scene"] = scene
            state["synthetic"] = False
    if state["scene"] is None:
        state["scene"] = make_scene(seed=0)

    load_initial_template()
    setup_windows()
    print(__doc__)
    while True:
        if state["dirty"]:
            update_views()
            state["dirty"] = False
        key = cv2.waitKey(30) & 0xFF
        if key in (27, ord("q")):
            break
        elif key == ord("o"):
            open_image()
        elif key == ord("d"):
            state["detection_on"] = not state["detection_on"]
            state["dirty"] = True
        elif key == ord("r"):
            state["template"] = np.zeros((TEMPLATE_SIZE, TEMPLATE_SIZE, 3), dtype=np.uint8)
            state["dirty"] = True
        elif key == ord("n") and state["synthetic"]:
            state["scene"] = make_scene()
            state["dirty"] = True
        elif key == ord("s"):
            cv2.imwrite(str(TEMPLATE_FILE), state["template"])
            print(f"saved {TEMPLATE_FILE}")


if __name__ == "__main__":
    main()
