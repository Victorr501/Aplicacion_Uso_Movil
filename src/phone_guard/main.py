from __future__ import annotations

import logging
import cv2

from phone_guard.camera import Camera
from phone_guard.utils.log import setup_logging

logger = logging.getLogger(__name__)

def run() -> None:
    setup_logging()
    logger.info("Iniciando cámara... (pulsar 'q' para salir)")
    
    cam = Camera(index=0)
    cam.open()
    
    try:
        while True:
            frame = cam.read()
            cv2.imshow("PhoneGuard - Camera", frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                logger.info("Saliendo...")
                break
    finally:
        cam.close()
        cv2.destroyAllWindows()
        
if __name__ == "__main__":
    run()