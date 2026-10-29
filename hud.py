"""Sistema de animação e desenho do HUD."""

from dataclasses import dataclass
from pathlib import Path

import cv2

from rendering import draw_focus, draw_hud, draw_label
from state import Detection, Frame


@dataclass
class FocusState:
    """Mantém a animação de um objeto rastreado."""

    angle: float
    speed: float = 60.0
    entrance: float = 0.0


def load_image(path: Path) -> Frame:
    """Carrega uma imagem preservando o canal alfa."""
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise FileNotFoundError(f"Não foi possível carregar a imagem: {path}")
    return image


class HudSystem:
    """Mantém o estado visual dos objetos rastreados."""

    def __init__(self, focus: Frame, hud: Frame) -> None:
        self.focus = focus
        self.hud = hud
        self.states: dict[int, FocusState] = {}

    def update(self, detections: list[Detection], dt: float) -> None:
        """Avança a entrada e a rotação dos indicadores."""
        for detection in detections:
            x1, y1, x2, y2 = detection.bounds
            size = max(x2 - x1, y2 - y1)
            if detection.track_id not in self.states:
                self.states[detection.track_id] = FocusState((detection.track_id * 47) % 360)
            else:
                state = self.states[detection.track_id]
                state.entrance = min(1.0, state.entrance + max(dt, 0) / 0.6)
            state = self.states[detection.track_id]
            state.speed = max(20, min(150, 12000 / max(size, 1)))
            state.angle = (state.angle + state.speed * dt) % 360

    def render(self, frame: Frame, detections: list[Detection]) -> None:
        """Desenha os indicadores e o HUD no quadro recebido."""
        for detection in detections:
            state = self.states[detection.track_id]
            bounds = self._visual_bounds(detection)
            draw_focus(frame, self.focus, *bounds, state.angle)
        for detection in detections:
            if detection.label:
                draw_label(frame, detection.label, self._visual_bounds(detection))
        draw_hud(frame, self.hud)

    def _visual_bounds(self, detection: Detection) -> tuple[int, int, int, int]:
        """Move o indicador do centro da tela até a detecção."""
        x1, y1, x2, y2 = detection.bounds
        progress = self.states[detection.track_id].entrance
        progress = progress * progress * (3 - 2 * progress)
        height, width = self.hud.shape[:2]
        offset_x = round((width / 2 - (x1 + x2) / 2) * (1 - progress))
        offset_y = round((height / 2 - (y1 + y2) / 2) * (1 - progress))
        return x1 + offset_x, y1 + offset_y, x2 + offset_x, y2 + offset_y
