from __future__ import annotations

import logging
import cv2

from phone_guard.camera import Camera
from phone_guard.utils.log import setup_logging
from phone_guard.config import load_config

logger = logging.getLogger(__name__)

def run() -> None:
    setup_logging()
    cfg = load_config()
    logger.info("Iniciando cámara... (pulsar 'q' para salir)")
    logger.info("Project root: %s", cfg.project_root)
    logger.info("Assets dir: %s", cfg.assets_dir)
    
    cam = Camera(index=cfg.camera_index)
    cam.open()
    
    cv2.namedWindow(cfg.window_name, cv2.WINDOW_NORMAL)
    
    try:
        while True:
            frame = cam.read()
            cv2.imshow(cfg.window_name, frame)
            
            key = cv2.waitKey(10)
            if key == -1:
                continue
            key = key & 0xFF
            if key in cfg.exit_keys:
                logger.info("Saliendo...")
                break
    finally:
        cam.close()
        cv2.destroyAllWindows()
        logger.info("Cerrado correctamente")
        
if __name__ == "__main__":
    run()