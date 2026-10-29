"""Composição dos elementos visuais."""

import cv2
import numpy as np

from state import Frame



def draw_png(frame: Frame, image: Frame, x: int, y: int, opacity: float = 1.0) -> None:
    """Sobrepõe uma imagem com transparência e recorte."""
    h, w = image.shape[:2]

    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(frame.shape[1], x + w), min(frame.shape[0], y + h)

    if x1 >= x2 or y1 >= y2:
        return

    image = image[y1-y:y2-y, x1-x:x2-x]
    region = frame[y1:y2, x1:x2]

    if image.shape[2] == 4:
        alpha = image[:, :, 3:4].astype(np.float32) / 255
        alpha = np.clip(alpha * opacity, 0, 1)

        region[:] = (
            image[:, :, :3] * alpha +
            region * (1 - alpha)
        ).astype(np.uint8)

    else:
        region[:] = image


def draw_focus(frame: Frame, image: Frame, x1: int, y1: int, x2: int, y2: int, angle: float) -> None:
    """Desenha o indicador rotativo sobre uma detecção."""
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    size = max(x2 - x1, y2 - y1)

    if size <= 0:
        return

    image = cv2.resize(image, (size, size), interpolation=cv2.INTER_LINEAR)

    matrix = cv2.getRotationMatrix2D(
        (size // 2, size // 2),
        angle,
        1
    )

    image = cv2.warpAffine(
        image,
        matrix,
        (size, size),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0)
    )

    draw_png(
        frame,
        image,
        cx - size // 2,
        cy - size // 2
    )


def draw_hud(frame: Frame, image: Frame) -> None:
    """Desenha o HUD já ajustado ao tamanho do quadro."""
    draw_png(
        frame,
        image,
        0,
        0,
        opacity=2.5
    )



def draw_label(frame: Frame, text: str, bounds: tuple[int, int, int, int]) -> None:
    """Desenha uma etiqueta próxima à detecção."""
    x1, y1, _, _ = bounds
    font = cv2.FONT_HERSHEY_SIMPLEX  # Itálico: acrescente | cv2.FONT_ITALIC.
    size = 1.0
    position = (x1, y1 - 6)  # Posição relativa à detecção, em pixels.
    thickness = 1  # Normal: 1; mais espesso (bold): 2.

    (width, height), baseline = cv2.getTextSize(text, font, size, thickness)
    panel_width, panel_height = width + 16, height + baseline + 12
    if panel_width > frame.shape[1] or panel_height > frame.shape[0]:
        return
    x = max(0, min(position[0], frame.shape[1] - panel_width))
    y = max(0, min(position[1] - panel_height, frame.shape[0] - panel_height))
    region = frame[y:y + panel_height, x:x + panel_width]
    region[:] = (region * 0.35 + np.array([24, 18, 12]) * 0.65).astype(np.uint8)
    cv2.line(frame, (x, y + 3), (x, y + panel_height - 4), (195, 184, 80), 1, cv2.LINE_AA)
    cv2.putText(
        frame, text, (x + 8, y + 6 + height), font, size,
        (240, 230, 195), thickness, cv2.LINE_AA,
    )
