from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import mediapipe as mp
import numpy as np

from phone_guard.detector import PhoneDetector, DetectionBox


@dataclass(frozen=True)
class UseDetectConfig:
    # Solape mínimo entre caja mano y caja móvil
    iou_threshold: float = 0.05
    # Distancia máxima entre centros (normalizada 0..1 aprox)
    dist_threshold_ratio: float = 0.15
    # "either" = con que cumpla una (IoU o distancia), "both" = ambas
    require_iou_or_dist: str = "either"


def _iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    inter = iw * ih
    if inter == 0:
        return 0.0

    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _center(box: tuple[int, int, int, int]) -> tuple[float, float]:
    x1, y1, x2, y2 = box
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


class PhoneUseDetector:
    """
    Combina:
    - YOLO -> bbox del móvil
    - MediaPipe Hands -> bbox de la mano (a partir de landmarks)

    Devuelve:
    - phone_present: bool
    - using_phone: bool (móvil + mano interactuando)
    """

    def __init__(self, yolo_model: str, cfg: UseDetectConfig | None = None) -> None:
        self.phone_detector = PhoneDetector(yolo_model)
        self.cfg = cfg or UseDetectConfig()

        from mediapipe.python.solutions import hands as mp_hands

        self._hands = mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            model_complexity=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )


    def detect(self, frame_bgr: np.ndarray) -> tuple[bool, bool, Optional[DetectionBox], list[tuple[int, int, int, int]]]:
        """
        Retorna (phone_present, using_phone, phone_box, hand_boxes)
        hand_boxes: lista de (x1,y1,x2,y2) en píxeles
        """
        phone_box_obj = self.phone_detector.get_best_phone_box(frame_bgr)
        if phone_box_obj is None:
            return (False, False, None, [])

        phone_box = (phone_box_obj.x1, phone_box_obj.y1, phone_box_obj.x2, phone_box_obj.y2)

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        res = self._hands.process(frame_rgb)

        hand_boxes: list[tuple[int, int, int, int]] = []

        if not res.multi_hand_landmarks:
            return (True, False, phone_box_obj, hand_boxes)

        h, w = frame_bgr.shape[:2]
        phone_cx, phone_cy = _center(phone_box)

        using_phone = False

        for hand in res.multi_hand_landmarks:
            xs = [lm.x for lm in hand.landmark]
            ys = [lm.y for lm in hand.landmark]

            x1 = int(min(xs) * w)
            y1 = int(min(ys) * h)
            x2 = int(max(xs) * w)
            y2 = int(max(ys) * h)
            hand_box = (x1, y1, x2, y2)
            hand_boxes.append(hand_box)

            iou_val = _iou(phone_box, hand_box)

            hand_cx, hand_cy = _center(hand_box)
            dx = (phone_cx - hand_cx) / max(1, w)
            dy = (phone_cy - hand_cy) / max(1, h)
            dist = (dx * dx + dy * dy) ** 0.5

            iou_ok = iou_val >= self.cfg.iou_threshold
            dist_ok = dist <= self.cfg.dist_threshold_ratio

            if self.cfg.require_iou_or_dist == "both":
                using = iou_ok and dist_ok
            else:
                using = iou_ok or dist_ok

            if using:
                using_phone = True

        return (True, using_phone, phone_box_obj, hand_boxes)
