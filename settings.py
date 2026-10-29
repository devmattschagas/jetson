"""Configuração da aplicação e caminhos dos recursos."""

from dataclasses import dataclass, field
from pathlib import Path

USE_YOLO = False
USE_LAYA = True
USE_LLM = True

ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Settings:
    """Define os parâmetros da aplicação e da simulação."""

    window_name: str = "system"

    # AI2-THOR
    agent: str = "default"
    visibility: float = 1.5
    scene: str = "FloorPlan1"
    grid: float = 0.25
    snap: bool = False
    rot_step: float = 90
    motion_steps: int = 15
    rdi: bool = False
    ris: bool = False
    width: int = 1200
    height: int = 700
    fov: int = 90
    time_step: float = 0.01
    actions: list[str] = field(default_factory=lambda: [
        "MoveAhead",
        "MoveBack",
        "MoveLeft",
        "MoveRight",
        "RotateRight",
        "RotateLeft",
        "LookUp",
        "LookDown",
        "PickupObject",
        "PutObject",
        "DropObject",
        "ThrowObject",
        "MoveHeldObject",
        "RotateHeldObject",
    ])

    goal: str = "Pegue um copo."
    llm_url: str = "http://localhost:11434/api/chat"
    llm_model: str = "openbmb/minicpm5-2b:q4_K_M"
    memory_path: Path = ROOT / "memory.json"

    # Visão e recursos
    image_size: int = 1280
    model_path: Path = ROOT / "yolo26n.pt"
    focus_path: Path = ROOT / "images" / "focus.png"
    hud_path: Path = ROOT / "images" / "hud.png"
