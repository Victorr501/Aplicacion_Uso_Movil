from __future__ import annotations

import logging
import time

import cv2

from phone_guard.camera import Camera
from phone_guard.utils.log import setup_logging
from phone_guard.config import load_config
from phone_guard.use_detector import PhoneUseDetector, UseDetectConfig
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

    # Detector de “lo está usando”
    use_detector = PhoneUseDetector(
        cfg.yolo_model,
        UseDetectConfig(
            iou_threshold=0.05,
            dist_threshold_ratio=0.15,
            require_iou_or_dist="either",
        ),
    )

    audio = AudioPlayer()
    slideshow = Slideshow(SlideshowConfig(window_name="PhoneGuard - ALERTA", fullscreen=False))

    cv2.namedWindow(cfg.window_name, cv2.WINDOW_NORMAL)

    alert_active = False

    using_frames = 0
    lost_frames = 0
    last_alert_time = 0.0

    try:
        while True:
            frame = cam.read()

            phone_present, using_phone, phone_box, hand_boxes = use_detector.detect(frame)

            # Debug overlay
            cv2.putText(
                frame,
                f"present={phone_present} using={using_phone} using_frames={using_frames} lost_frames={lost_frames}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )

            # Opcional: dibujar bbox del móvil si existe
            if phone_box is not None:
                cv2.rectangle(
                    frame,
                    (phone_box.x1, phone_box.y1),
                    (phone_box.x2, phone_box.y2),
                    (0, 255, 0),
                    2,
                )
                
            # Dibujar cajas de manos (hand_boxes es una lista de (x1,y1,x2,y2))
            for (x1, y1, x2, y2) in hand_boxes:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)


            cv2.imshow(cfg.window_name, frame)

            now = time.time()

            if not alert_active:
                # Contador de “usando” SOLO si using_phone=True
                if using_phone:
                    using_frames += 1
                else:
                    using_frames = 0

                cooldown_ok = (now - last_alert_time) >= cfg.cooldown_seconds

                if cooldown_ok and using_frames >= cfg.trigger_frames and using_phone:
                    logger.info("ALERTA ON (usando móvil)")
                    alert_active = True
                    last_alert_time = now
                    lost_frames = 0
                    using_frames = 0

                    if cfg.alert_audio_file.exists():
                        audio.play_loop(cfg.alert_audio_file)
                    else:
                        logger.warning("No existe el audio: %s", cfg.alert_audio_file)

                    slideshow.open(cfg.photos_dir)

            else:
                # ALERTA activa: se cierra cuando YA NO lo estás usando
                if using_phone:
                    lost_frames = 0
                else:
                    lost_frames += 1

                slideshow.update()

                if lost_frames >= cfg.lost_frames_to_close:
                    logger.info("ALERTA OFF (ya no lo estás usando)")
                    slideshow.close()
                    audio.stop()
                    alert_active = False

            # Teclado
            key = cv2.waitKey(10)
            if key != -1:
                key = key & 0xFF

                if key in cfg.exit_keys:
                    logger.info("Saliendo...")
                    break

                # Manual toggle (para probar)
                if key == ord("a"):
                    if not alert_active:
                        logger.info("ALERTA ON manual")
                        alert_active = True
                        last_alert_time = now
                        lost_frames = 0
                        using_frames = 0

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
