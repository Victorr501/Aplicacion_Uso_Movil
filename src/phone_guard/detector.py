from __future__ import annotations

import logging
import numpy as np
from ultralytics import YOLO

logger = logging.getLogger(__name__)

PHONE_CLASS_NAME = "cell phone"

class PhoneDetector:
    """
    Detector simpler: devuelve True si en el frame  aparece la clase 'cell phone'.
    Usa YOLO preentrenado (COCO)
    """
    
    def __init__(self, model_path: str) -> None:
        self.model = YOLO(model_path)
        
    def phone_present(self, frame: np.ndarray) -> bool:
        results = self.model(frame, verbose=False)
        for r in results:
            if r.boxes is None:
                continue
            for cls_id in r.boxes.cls.tolist():
                name = r.names[int(cls_id)]
                if name == PHONE_CLASS_NAME:
                    return True
        return False
        