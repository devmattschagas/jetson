"""Dados compartilhados pelos sistemas."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

Frame = NDArray[np.uint8]


@dataclass(frozen=True)
class Detection:
    """Identifica um objeto e seus limites no quadro."""

    track_id: int
    bounds: tuple[int, int, int, int]
    label: str = ""

