from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time
import cv2

@dataclass(frozen=True)
class SlideshowConfig:
    window_name: str = "PhoneGuard - ALERTA"
    seconds_per_image: float = 1.5
    fullscreen: bool = True
    
    
class Slideshow:
    def __init__(self, cfg: SlideshowConfig) -> None:
        self.cfg = cfg
        self._image_paths: list[Path] = []
        self._idx = 0
        self._last_switch = 0.0
        self._open = False
    
        
    def open(self, photos_dir: Path) -> None:
        self._image_paths = self._load_images(photos_dir)
        if not self._image_paths:
            raise RuntimeError(f"No hay imágenes en {photos_dir}")
        
        cv2.namedWindow(self.cfg.window_name, cv2.WINDOW_NORMAL)
        if self.cfg.fullscreen:
            cv2.setWindowProperty(
                self.cfg.window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN
            )
            
        self._idx = 0
        self._last_switch = time.time()
        self._open = True
            
    def update(self) -> None:
        """
        Muestra la imagen actual y avanza cada x segundos.
        No bloquea: se llama muchas veces desde el loop principal
        """
        if not self._open:
            return
        
        if not self._image_paths:
            return
        
        now = time.time()
        if now - self._last_switch >= self.cfg.seconds_per_image:
            self._idx = (self._idx + 1) % len(self._image_paths)
            self._last_switch = now
        
        img = cv2.imread(str(self._image_paths[self._idx]))
        if img is not None:
            cv2.imshow(self.cfg.window_name, img)
            
    def close(self) -> None:
        if self._open:
            cv2.destroyWindow(self.cfg.window_name)
            self._open = False
        
    def _load_images(self, photos_dir: Path) -> list[Path]:
        exts = (".jpg", ".jpeg", ".png", ".webp")
        paths: list[Path] = []
        if photos_dir.exists():
            for p in photos_dir.iterdir():
                if p.is_file() and p.suffix.lower() in exts:
                    paths.append(p)
        return sorted(paths)