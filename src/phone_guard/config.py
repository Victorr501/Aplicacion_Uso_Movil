from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

@dataclass(frozen=True)
class AppConfig:
    # Proyecto
    project_root : Path
    assets_dir : Path
    
    # Recursos
    photos_dir: Path
    audio_dir: Path
    alert_audio_file: Path
    
    # Cámera
    camera_index: int
    
    # UI / Control
    window_name: str
    exit_keys: tuple[int, ...]
    lost_frames_to_close: int
    
    #Detección
    yolo_model: str
    trigger_frames: int
    cooldown_seconds: float
    
def load_config() -> AppConfig:
    """
    Carga configuracíon con rutas absolutas basadas en la ubicación del paquete.
    Esto evita problemas si ejecutas el programa desde otra carpeta
    """
    # Este archivo está en: src/phone_guard/config.py
    # Subimos hasta el root del repo: phone_guard/ (raíz donde está assets/)
    project_root = Path(__file__).resolve().parents[2] # .../phone_guard/
    assets_dir = project_root / "assets"
    
    return AppConfig(
        project_root=project_root,
        assets_dir=assets_dir,
        photos_dir=assets_dir / "photos",
        audio_dir=assets_dir / "audio",
        alert_audio_file= assets_dir / "audio" / "ElNano.mp3",
        camera_index=0,
        window_name="PhoneGuard - Camera",
        exit_keys=(ord("q"), 27),
        yolo_model="yolov8n.pt",
        trigger_frames=5,
        cooldown_seconds=2.0,
        lost_frames_to_close=15,
    )