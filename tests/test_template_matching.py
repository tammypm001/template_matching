"""Headless tests for template_matching.py (no GUI required).

Run from the repository root:
    uv run --with opencv-python-headless --with numpy python tests/test_template_matching.py
"""

import importlib.util
import tempfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("template_matching", ROOT / "template_matching.py")
tm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tm)

LOWER, UPPER = (45, 100, 100), (75, 255, 255)  # green range, matches trackbar defaults

assert tm.hsv_to_bgr(60) == (0, 255, 0), tm.hsv_to_bgr(60)

template = np.zeros((64, 64, 3), np.uint8)
cv2.circle(template, (32, 32), 12, (0, 255, 0), -1)
template_feat = tm.template_features(template, LOWER, UPPER)
assert cv2.countNonZero(template_feat) > 0

base = np.full((480, 640), 70, np.uint8)
scene = cv2.cvtColor(base, cv2.COLOR_GRAY2BGR)
cv2.circle(scene, (200, 150), 12, (0, 255, 0), -1)
cv2.rectangle(scene, (400, 300), (450, 350), (0, 0, 255), -1)  # red distractor

scene_feat = tm.scene_features(scene, LOWER, UPPER)
detections = tm.detect(scene_feat, template_feat, 0.6)
print("detections:", detections)
assert detections, "no detections"
x, y, score = detections[0]
assert abs(x - (200 - 32)) <= 3 and abs(y - (150 - 32)) <= 3, (x, y)
assert score > 0.95, score
assert len(detections) == 1, f"false positives: {detections}"

# flat green area must not produce perfect matches
flat = np.zeros((480, 640, 3), np.uint8)
cv2.rectangle(flat, (100, 100), (500, 400), (0, 255, 0), -1)
flat_detections = tm.detect(tm.scene_features(flat, LOWER, UPPER), template_feat, 0.99)
assert flat_detections == [], f"flat region false positives: {flat_detections}"

# red range must not match the green circle
red_feat = tm.template_features(template, (0, 100, 100), (10, 255, 255))
assert cv2.countNonZero(red_feat) == 0
assert tm.detect(scene_feat, red_feat, 0.5) == []

scene2 = tm.make_scene(seed=1)
assert scene2.shape == (480, 640, 3)

# open_image loads the chosen file into the scene state (file dialog stubbed out)
with tempfile.TemporaryDirectory() as tmp:
    img_path = Path(tmp) / "img.png"
    cv2.imwrite(str(img_path), scene2)
    tm.pick_image_path = lambda: str(img_path)
    tm.open_image()
    assert tm.state["scene"].shape == scene2.shape
    assert tm.state["synthetic"] is False

    tm.pick_image_path = lambda: None  # cancelled dialog: no change, no error
    tm.open_image()
    assert tm.state["scene"].shape == scene2.shape

    tm.pick_image_path = lambda: str(Path(tmp) / "missing.png")  # unreadable file
    tm.open_image()
    assert tm.state["scene"].shape == scene2.shape

# template picking: extract the patch and detect its dominant color
pick_scene = cv2.cvtColor(np.full((480, 640), 70, np.uint8), cv2.COLOR_GRAY2BGR)
cv2.circle(pick_scene, (200, 150), 12, (0, 255, 0), -1)
assert tm.patch_origin(pick_scene, 200, 150) == (168, 118)
assert tm.patch_origin(pick_scene, 0, 0) == (0, 0)
patch = tm.extract_template(pick_scene, 200, 150)
assert patch.shape == (64, 64, 3)
assert np.array_equal(patch, pick_scene[118:182, 168:232])
picked = tm.detect_dominant_hsv(patch)
assert picked is not None
lower, upper = picked
assert lower[0] <= 60 <= upper[0], picked
assert upper[1] >= 200, picked  # green is saturated
small = np.zeros((32, 32, 3), np.uint8)
assert tm.extract_template(small, 16, 16).shape == (64, 64, 3)
red_patch = np.zeros((64, 64, 3), np.uint8)
cv2.circle(red_patch, (32, 32), 12, (0, 0, 255), -1)
red_range = tm.detect_dominant_hsv(red_patch)
assert red_range is not None and red_range[1][0] <= 15, red_range
gray_range = tm.detect_dominant_hsv(np.full((64, 64, 3), 70, np.uint8))
assert gray_range is not None and gray_range[1][1] <= 40, gray_range
assert tm.detect_dominant_hsv(np.zeros((64, 64, 3), np.uint8)) is None

print("all tests passed")
