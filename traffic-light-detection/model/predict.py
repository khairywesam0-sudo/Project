import os
from functools import lru_cache

import cv2
import numpy as np
from ultralytics import YOLO

from model.preprocess import to_rgb_array

MODEL_PATH = os.path.join(os.path.dirname(__file__), "best.pt")


COLORS = {
    "red": (0, 0, 255),
    "yellow": (0, 255, 255),
    "green": (0, 200, 0),
}
DEFAULT_COLOR = (255, 128, 0)


@lru_cache(maxsize=1)
def load_model() -> YOLO:
    return YOLO(MODEL_PATH)


def inference(image, conf: float = 0.25, imgsz: int = 960):

    model = load_model()
    rgb = to_rgb_array(image)

    bgr = np.ascontiguousarray(rgb[..., ::-1])
    result = model.predict(bgr, conf=conf, imgsz=imgsz, verbose=False)[0]
    annotated = rgb.copy()
    detections = []

    for box in result.boxes:
        x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
        score = float(box.conf[0])
        label = str(model.names[int(box.cls[0])])
        detections.append({"label": label, "confidence": score, "box": [x1, y1, x2, y2]})

        color_bgr = COLORS.get(label.lower(), DEFAULT_COLOR)
        color_rgb = color_bgr[::-1]
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color_rgb, 2)
        text = f"{label} {score:.2f}"
        cv2.putText(annotated, text, (x1, max(y1 - 6, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color_rgb, 2)

    return annotated, detections
