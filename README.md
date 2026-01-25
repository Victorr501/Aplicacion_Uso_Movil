# Phone Guard

Aplicación en Python que detecta el uso de un móvil con la cámara y activa una alerta multimedia (slideshow de imágenes + audio) cuando se detecta que alguien está usando el teléfono. Está pensada para ejecutarse en escritorio con webcam y se apoya en YOLO (Ultralytics) + MediaPipe Hands para detectar el móvil y la interacción con la mano.

## Características

- Detección de móviles con YOLOv8 (`yolov8n.pt`).
- Detección de manos con MediaPipe para inferir si el móvil está siendo usado.
- Alerta visual con un slideshow de imágenes en pantalla completa (configurable).
- Alerta sonora en bucle con `pygame`.
- Control de salida con teclado (`q` o `ESC`).

## Requisitos

- Python 3.11 o 3.12.
- Webcam funcional.
- Dependencias listadas en `pyproject.toml` (OpenCV, MediaPipe, Ultralytics, Pygame).

## Instalación

1. (Opcional) Crea y activa un entorno virtual.
2. Instala dependencias:

```bash
pip install -e .
```

## Uso

Ejecuta el comando instalado:

```bash
phone-guard
```

También puedes ejecutarlo directamente con Python:

```bash
python -m phone_guard.main
```

### Controles

- `q` o `ESC`: salir de la aplicación.
- `a`: activar/desactivar la alerta manualmente (útil para pruebas).

## Configuración

La configuración se carga desde `src/phone_guard/config.py`. Allí puedes ajustar:

- `camera_index`: índice de la cámara.
- `trigger_frames`: número de frames consecutivos necesarios para activar la alerta.
- `cooldown_seconds`: tiempo mínimo entre alertas.
- `lost_frames_to_close`: frames sin detección para desactivar la alerta.
- `alert_audio_file`: audio a reproducir en bucle.
- `photos_dir`: carpeta de imágenes usadas en el slideshow.

Los assets por defecto están en `assets/`:

- `assets/audio/ElNano.mp3`
- `assets/photos/` (imágenes de ejemplo)

## Estructura del proyecto

- `src/phone_guard/main.py`: bucle principal (cámara, detección, alertas).
- `src/phone_guard/detector.py`: detector de móvil basado en YOLO.
- `src/phone_guard/use_detector.py`: lógica para inferir “uso” combinando móvil + mano.
- `src/phone_guard/actions/`: acciones de audio y slideshow.

## Modelo YOLO

El modelo por defecto es `yolov8n.pt`, ubicado en la raíz del repositorio. Si lo reemplazas, actualiza la ruta en `config.py`.

## Solución de problemas

- **No abre la cámara**: revisa el `camera_index` y permisos del sistema.
- **No hay audio**: asegúrate de que el archivo existe en `assets/audio`.
- **No aparecen imágenes**: coloca imágenes en `assets/photos` o ajusta `photos_dir`.

## Licencia

Este proyecto no especifica licencia por el momento.
