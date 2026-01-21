from __future__ import annotations

import cv2

class Camera:
    def __init__(self, index: int = 0) -> None:
        self.index = index
        self.cap: cv2.VideoCapture | None = None
        
    def open(self) -> None:
        self.cap = cv2.VideoCapture(self.index)
        if not self.cap.isOpened():
            raise RuntimeError("No se pudo abrir la cámara")
        
    def read(self):
        if self.cap is None:
            raise RuntimeError("La cámara no está abierta")
        ok, frame = self.cap.read()
        if not ok:
            raise RuntimeError("No se pudo leer frame de la cámara")
        return frame
    
    def close(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None