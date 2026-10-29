"""Saída visual em OpenCV."""

import cv2

from hud import HudSystem, load_image
from settings import Settings
from state import Detection, Frame


class Visual:
    """Exibe quadros com os indicadores e as etiquetas do HUD."""

    def __init__(self, settings: Settings, frame_size: tuple[int, int]) -> None:
        self.window_name = settings.window_name
        hud_image = cv2.resize(
            load_image(settings.hud_path), frame_size, interpolation=cv2.INTER_LINEAR
        )
        self.hud = HudSystem(load_image(settings.focus_path), hud_image)
        cv2.namedWindow(self.window_name, cv2.WINDOW_AUTOSIZE)

    def show(self, frame: Frame, detections: list[Detection], dt: float) -> bool:
        """Desenha uma cópia do quadro e informa se deve continuar."""
        display_frame = frame.copy()
        self.hud.update(detections, dt)
        self.hud.render(display_frame, detections)
        cv2.imshow(self.window_name, display_frame)
        return cv2.waitKey(1) & 0xFF != ord("q")

    def close(self) -> None:
        """Fecha a janela de visualização."""
        cv2.destroyWindow(self.window_name)
