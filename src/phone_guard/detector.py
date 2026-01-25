from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np
from ultralytics import YOLO

logger = logging.getLogger(__name__)

PHONE_CLASS_NAME = "cell phone"


@dataclass(frozen=True)
class DetectionBox:
    x1: int
    y1: int
    x2: int
    y2: int
    conf: float


class PhoneDetector:
    """
    Detector basado en YOLO (Ultralytics).
    - phone_present(frame) -> bool
    - get_best_phone_box(frame) -> DetectionBox | None   (la mejor bbox del móvil)
    """

    def __init__(self, model_path: str) -> None:
        self.model = YOLO(model_path)

    def phone_present(self, frame: np.ndarray) -> bool:
        return self.get_best_phone_box(frame) is not None

    def get_best_phone_box(self, frame: np.ndarray) -> Optional[DetectionBox]:
        """
        Devuelve la bbox del móvil (cell phone) "mejor" del frame.
        Criterio: mayor score = conf * area (simple y práctico).
        """
        results = self.model(frame, verbose=False)

        best: Optional[DetectionBox] = None
        best_score = 0.0

        for r in results:
            if r.boxes is None or len(r.boxes) == 0:
                continue

            names = r.names  # id -> name
            xyxy = r.boxes.xyxy.tolist()
            cls_ids = r.boxes.cls.tolist()
            confs = r.boxes.conf.tolist() if r.boxes.conf is not None else [1.0] * len(cls_ids)

            for (box, cls_id, conf) in zip(xyxy, cls_ids, confs):
                name = names[int(cls_id)]
                if name != PHONE_CLASS_NAME:
                    continue

                x1, y1, x2, y2 = map(int, box)
                area = max(0, x2 - x1) * max(0, y2 - y1)
                score = float(conf) * float(area)

                if score > best_score:
                    best_score = score
                    best = DetectionBox(x1=x1, y1=y1, x2=x2, y2=y2, conf=float(conf))

        return best
