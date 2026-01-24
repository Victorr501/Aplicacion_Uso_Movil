from __future__ import annotations

import logging
import time

import cv2

from phone_guard.camera import Camera
from phone_guard.utils.log import setup_logging
from phone_guard.config import load_config
from phone_guard.detector import PhoneDetector
from phone_guard.actions.audio import AudioPlayer
from phone_guard.actions.slideshow import Slideshow, SlideshowConfig

logger = logging.getLogger(__name__)

def run() -> None:
    setup_logging()
    cfg = load_config()
    
    logger.info("Iniciando cámara... (q o ESC para salir)")
    logger.info("Project root: %s", cfg.project_root)
    logger.info("Assets dir: %s", cfg.assets_dir)   
    
    cam = Camera(index=cfg.camera_index)
    cam.open()
    
    detector = PhoneDetector(cfg.yolo_model)
    audio = AudioPlayer()
    slideshow = Slideshow(SlideshowConfig(window_name="PhoneGuard - ALERTA", fullscreen=False))
    
    cv2.namedWindow(cfg.window_name, cv2.WINDOW_NORMAL)
    
    # Estado
    alert_active = False
    phone_frames = 0
    lost_frames = 0
    last_alert_time = 0.0
    
    try:
        while True:
            frame = cam.read()
            
            #Detectar móvil siempre
            present = detector.phone_present(frame)
            
            # Pintar debug en la cámera
            cv2.putText(
                frame, f"present={present} phone_frames={phone_frames} lost_frames={lost_frames}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2
            )
            
            cv2.imshow(cfg.window_name, frame)
            
            now = time.time()
            if not alert_active:
                if present:
                    phone_frames += 1
                else:
                    phone_frames = 0
                    
                cooldown_ok = (now - last_alert_time) >= cfg.cooldown_seconds
                
                # Activar alerta
                if cooldown_ok and phone_frames >= cfg.trigger_frames and present:
                    logger.info("ALERTA ON (móvil dectecado)")
                    alert_active = True
                    last_alert_time = now
                    lost_frames = 0
                    phone_frames = 0
                    
                    # Arrancar música + slideshow
                    if cfg.alert_audio_file.exists():
                        audio.play_loop(cfg.alert_audio_file)
                    else:
                        logger.warning("No existe el audio: %s", cfg.alert_audio_file)
                    
                    slideshow.open(cfg.photos_dir)
            
            else:
                # ALERTA activa: si el móvil desaparece, cuenta "lost frames"
                if present:
                    lost_frames = 0
                else:
                    lost_frames += 1
                    
                # Actualizazar slideshow sin bloquear
                slideshow.update()
                
                # Cerrar alerta automáticamente  si el móvil ya no esta
                if lost_frames >= cfg.lost_frame_to_close:
                    logger.info("ALERTA OF (móvil ya no está)")
                    slideshow.close()
                    audio.stop()
                    alert_active = False
                    
            # Teclado (siempre)
            key = cv2.waitKey(10)
            if key != -1:
                key = key & 0xFF

                if key in cfg.exit_keys:
                    logger.info("Saliendo...")
                    break

                # Manual: toggle alerta con 'a' (útil para probar)
                if key == ord("a"):
                    if not alert_active:
                        logger.info("ALERTA ON manual")
                        alert_active = True
                        last_alert_time = now
                        lost_frames = 0

                        if cfg.alert_audio_file.exists():
                            audio.play_loop(cfg.alert_audio_file)
                        else:
                            logger.warning("No existe el audio: %s", cfg.alert_audio_file)

                        slideshow.open(cfg.photos_dir)
                    else:
                        logger.info("ALERTA OFF manual")
                        slideshow.close()
                        audio.stop()
                        alert_active = False
                        
    finally:
        # Limpieza
        try:
            slideshow.close()
        except Exception:
            pass
        
        audio.stop()
        cam.close()
        cv2.destroyAllWindows()
        logger.info("Cerrado correctamente.")
        
if __name__ == "__main__":
    run()
