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

How it works: the template's own dominant color defines a fixed color map
for the template (limited to drawn, non-black pixels) and the scene, and
TM_CCOEFF_NORMED scores shape agreement between them. The HSV sliders only
gate a color-recall term: the fraction of template shape pixels whose scene
counterparts fall inside the current range. That term never decreases when
the range is widened, so widening can only add matches, never remove them.
The final score is shape * recall. Defaults target green (hue 60); draw
with the brush hue and adjust the HSV sliders to whatever color to detect.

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
    x  template picker: move the 64x64 frame over the result window and
       left-click to grab the patch and detect its color as the template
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
    "redraw": True,
    "detection_on": True,
    "detections": [],
    "pick_mode": False,
    "mouse": None,
    "template_dirty": True,
    "template_range": None,
    "template_feat": None,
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


def shape_score_map(scene_feat: np.ndarray, template_feat: np.ndarray) -> np.ndarray:
    """Shape agreement in [0, 1] between the scene color map and the template
    shape. Independent of the HSV sliders."""
    result = cv2.matchTemplate(
        scene_feat.astype(np.float32),
        template_feat.astype(np.float32),
        cv2.TM_CCOEFF_NORMED,
    )
    return np.clip(np.nan_to_num(result, nan=0.0), 0.0, 1.0)


def recall_score_map(scene_feat: np.ndarray, template_feat: np.ndarray) -> np.ndarray:
    """Fraction of template shape pixels whose scene color is accepted by the
    current HSV range. Non-decreasing as the range is widened."""
    t = (template_feat > 0).astype(np.float32)
    count = float(t.sum())
    matched = cv2.matchTemplate(scene_feat.astype(np.float32), t, cv2.TM_CCORR)
    return np.clip(matched / count, 0.0, 1.0)


def detect(score_map: np.ndarray, score_thresh: float):
    """Return [(x, y, score), ...] above the threshold, with non-max suppression."""
    score_map = np.nan_to_num(score_map, nan=0.0)
    ys, xs = np.nonzero(score_map >= score_thresh)
    scores = score_map[ys, xs]
    order = np.argsort(scores)[::-1]
    kept: list[tuple[int, int, float]] = []
    radius_sq = (TEMPLATE_SIZE // 2) ** 2
    for i in order:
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


def patch_origin(scene: np.ndarray, cx: int, cy: int):
    """Top-left corner of a TEMPLATE_SIZE patch centered on (cx, cy), clamped
    so the frame stays inside the image."""
    h, w = scene.shape[:2]
    x0 = min(max(cx - TEMPLATE_SIZE // 2, 0), max(w - TEMPLATE_SIZE, 0))
    y0 = min(max(cy - TEMPLATE_SIZE // 2, 0), max(h - TEMPLATE_SIZE, 0))
    return x0, y0


def extract_template(scene: np.ndarray, cx: int, cy: int) -> np.ndarray:
    """Extract the 64x64 patch centered on (cx, cy), zero-padded when the
    scene is smaller than the template."""
    x0, y0 = patch_origin(scene, cx, cy)
    patch = scene[y0:y0 + TEMPLATE_SIZE, x0:x0 + TEMPLATE_SIZE]
    pad_h = TEMPLATE_SIZE - patch.shape[0]
    pad_w = TEMPLATE_SIZE - patch.shape[1]
    if pad_h > 0 or pad_w > 0:
        patch = cv2.copyMakeBorder(patch, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    return patch


def detect_dominant_hsv(patch: np.ndarray):
    """Estimate the dominant color of a patch as an HSV range for the sliders.

    Returns (lower, upper), or None when the patch has no usable color.
    """
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    color = (s >= 100) & (v >= 100)
    if not color.any():
        color = v > 0
    if not color.any():
        return None
    hist = np.bincount(h[color].ravel(), minlength=180).astype(np.float32)
    extended = np.concatenate([hist[-4:], hist, hist[:4]])
    smooth = np.convolve(extended, np.ones(9, dtype=np.float32) / 9, mode="valid")
    dominant = int(np.argmax(smooth))
    dist = np.abs(h.astype(np.int16) - dominant)
    dist = np.minimum(dist, 180 - dist)
    selected = color & (dist <= 15)
    if not selected.any():
        selected = color
    lower = (
        max(0, dominant - 10),
        max(0, int(np.percentile(s[selected], 5)) - 20),
        max(0, int(np.percentile(v[selected], 5)) - 20),
    )
    upper = (
        min(179, dominant + 10),
        min(255, int(np.percentile(s[selected], 95)) + 20),
        min(255, int(np.percentile(v[selected], 95)) + 20),
    )
    return lower, upper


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
    state["template_dirty"] = True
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


def on_result_mouse(event, x, y, flags, _param):
    if event == cv2.EVENT_MOUSEMOVE:
        state["mouse"] = (x, y)
        if state["pick_mode"]:
            state["redraw"] = True
    elif event == cv2.EVENT_LBUTTONDOWN and state["pick_mode"]:
        pick_template_at(x, y)


def pick_template_at(x: int, y: int):
    """Grab the patch under the cursor as the new template and set the HSV
    sliders to its detected dominant color."""
    scene = state["scene"]
    if scene is None:
        return
    patch = extract_template(scene, x, y)
    hsv_range = detect_dominant_hsv(patch)
    state["template"] = patch
    if hsv_range is not None:
        lower, upper = hsv_range
        for name, value in zip((TB_H_MIN, TB_S_MIN, TB_V_MIN), lower):
            cv2.setTrackbarPos(name, W_CONTROL, int(value))
        for name, value in zip((TB_H_MAX, TB_S_MAX, TB_V_MAX), upper):
            cv2.setTrackbarPos(name, W_CONTROL, int(value))
    state["pick_mode"] = False
    state["template_dirty"] = True
    state["dirty"] = True
    state["redraw"] = True
    print("template picked from the result window; HSV sliders set to the detected color")


def setup_windows():
    cv2.namedWindow(W_CONTROL)
    cv2.namedWindow(W_TEMPLATE)
    cv2.namedWindow(W_RESULT, cv2.WINDOW_NORMAL)
    for name, value, count in TRACKBAR_SPECS:
        cv2.createTrackbar(name, W_CONTROL, value, count, on_trackbar)
    # highgui does not grow the window to fit all trackbars; size it explicitly
    cv2.resizeWindow(W_CONTROL, 340, 60 * len(TRACKBAR_SPECS) + 40)
    cv2.setMouseCallback(W_TEMPLATE, on_mouse)
    cv2.setMouseCallback(W_RESULT, on_result_mouse)


def compute_detections():
    state["detections"] = []
    scene = state["scene"]
    template = state["template"]
    if scene is None or not state["detection_on"]:
        return
    if scene.shape[0] < TEMPLATE_SIZE or scene.shape[1] < TEMPLATE_SIZE:
        return
    if state["template_dirty"]:
        template_range = detect_dominant_hsv(template)
        state["template_range"] = template_range
        if template_range is None:
            state["template_feat"] = np.zeros((TEMPLATE_SIZE, TEMPLATE_SIZE), dtype=np.uint8)
        else:
            state["template_feat"] = template_features(template, template_range[0], template_range[1])
        state["template_dirty"] = False
    template_feat = state["template_feat"]
    if template_feat is None or cv2.countNonZero(template_feat) == 0:
        return
    template_range = state["template_range"]
    scene_shape_feat = scene_features(scene, template_range[0], template_range[1])
    shape = shape_score_map(scene_shape_feat, template_feat)
    lower, upper = hsv_range_from_trackbars()
    scene_color_feat = scene_features(scene, lower, upper)
    recall = recall_score_map(scene_color_feat, template_feat)
    score_thresh = cv2.getTrackbarPos(TB_SCORE, W_CONTROL) / 100.0
    state["detections"] = detect(shape * recall, score_thresh)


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
    for x, y, score in state["detections"]:
        cv2.rectangle(output, (x, y), (x + TEMPLATE_SIZE, y + TEMPLATE_SIZE), (0, 255, 255), 2)
        cv2.putText(
            output, f"{score:.2f}", (x, max(15, y - 6)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1,
        )
    if state["pick_mode"] and state["mouse"] is not None:
        cx, cy = state["mouse"]
        x0, y0 = patch_origin(scene, cx, cy)
        cv2.rectangle(output, (x0, y0), (x0 + TEMPLATE_SIZE, y0 + TEMPLATE_SIZE), (0, 255, 255), 1)
        cv2.drawMarker(output, (cx, cy), (0, 255, 255), cv2.MARKER_CROSS, 12, 1)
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
            compute_detections()
            state["dirty"] = False
            state["redraw"] = True
        if state["pick_mode"]:
            state["redraw"] = True
        if state["redraw"]:
            update_views()
            state["redraw"] = False
        key = cv2.waitKey(30) & 0xFF
        if key in (27, ord("q")):
            break
        elif key == ord("o"):
            open_image()
        elif key == ord("x"):
            state["pick_mode"] = not state["pick_mode"]
            if state["pick_mode"] and state["mouse"] is None and state["scene"] is not None:
                h, w = state["scene"].shape[:2]
                state["mouse"] = (w // 2, h // 2)
            state["redraw"] = True
            if state["pick_mode"]:
                print("pick mode: move the 64x64 frame over the result window and left-click to grab it")
        elif key == ord("d"):
            state["detection_on"] = not state["detection_on"]
            state["dirty"] = True
        elif key == ord("r"):
            state["template"] = np.zeros((TEMPLATE_SIZE, TEMPLATE_SIZE, 3), dtype=np.uint8)
            state["template_dirty"] = True
            state["dirty"] = True
        elif key == ord("n") and state["synthetic"]:
            state["scene"] = make_scene()
            state["dirty"] = True
        elif key == ord("s"):
            cv2.imwrite(str(TEMPLATE_FILE), state["template"])
            print(f"saved {TEMPLATE_FILE}")


if __name__ == "__main__":
    main()
