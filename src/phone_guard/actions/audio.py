from __future__ import annotations

from pathlib import Path
import pygame

class AudioPlayer:
    """
    Repodructor simple basado en pygame.mixer.
    - init() una vez
    - play_loop() para reproducir en bulce
    - stop() para parar
    """
    
    def __init__(self) -> None:
        self._initialized = False
        
    def init(self) -> None:
        if not self._initialized:
            pygame.mixer.init()
            self._initialized = True
    
    def play_loop(self, file_path: Path) -> None:
        self.init()
        pygame.mixer.music.load(str(file_path))
        pygame.mixer.music.play(-1) # -1 = loop infinito
        
    def stop(self) -> None:
        if self._initialized:
            pygame.mixer.music.stop()