"""Entrada de quadros gerados pelo AI2-THOR."""

from typing import TYPE_CHECKING
from settings import Settings
from state import Detection, Frame

if TYPE_CHECKING:
    from ai2thor.controller import Controller
    from ai2thor.server import Event

class Simulation:
    """Mantém o simulador e fornece seus quadros em BGR."""

    def __init__(self, settings: Settings) -> None:
        
        from ai2thor.controller import Controller

        if settings.motion_steps < 1:
            raise ValueError("motion_steps precisa ser pelo menos 1.")
        self.settings = settings
        self._track_ids: dict[str, int] = {}
        self._controller = Controller(
            scene=settings.scene, visibilityDistance=settings.visibility,
            renderInstanceSegmentation=True, renderDepthImage=settings.rdi,
            width=settings.width, height=settings.height,
            gridSize=settings.grid, snapToGrid=settings.snap,
            rotateStepDegrees=settings.rot_step,
        )

    def get_frame(self) -> Frame:
        """Retorna uma cópia do quadro RGB convertida para BGR."""
        return self.controller.last_event.frame[:, :, ::-1].copy()

    def step(self, action: str, object_id: str | None = None) -> "Event":
        """Executa uma pequena parte do movimento ou da rotação."""
        if action in ("MoveAhead", "MoveBack", "MoveLeft", "MoveRight"):
            return self.controller.step(
                action=action, moveMagnitude=self.settings.grid / self.settings.motion_steps
            )
        if action in ("RotateLeft", "RotateRight"):
            return self.controller.step(
                action=action, degrees=self.settings.rot_step / self.settings.motion_steps
            )
        if action in ("LookUp", "LookDown", "DropHandObject"):
            return self.controller.step(action=action)
        if action in ("PickupObject", "PutObject", "OpenObject", "CloseObject",
                      "ToggleObjectOn", "ToggleObjectOff", "SliceObject") and object_id:
            visible = {obj["objectId"] for obj in self.controller.last_event.metadata["objects"]
                       if obj.get("visible")}
            if object_id not in visible:
                raise ValueError("O objeto precisa estar visível para interagir.")
            return self.controller.step(action=action, objectId=object_id)
        raise ValueError(f"Ação de navegação desconhecida: {action}")

    def get_detections(self) -> list[Detection]:
        """Fornece caixas na tela e IDs estáveis para os alvos e etiquetas do HUD."""
        event = self.controller.last_event
        objects = {obj["objectId"]: obj for obj in event.metadata["objects"]}
        detections: list[Detection] = []
        for object_id, bounds in event.instance_detections2D.items():
            if object_id not in objects:
                continue
            if object_id not in self._track_ids:
                self._track_ids[object_id] = len(self._track_ids)
            detections.append(Detection(
                self._track_ids[object_id], tuple(map(int, bounds)), objects[object_id]["objectType"]
            ))
        return detections


    def close(self) -> None:
        """Encerra o simulador."""
        self.controller.stop()

    @property
    def controller(self) -> "Controller":
        """Retorna o controlador da simulação"""
        return self._controller
