"""Sistema de detecção e rastreamento."""

from threading import Condition, Thread

from settings import Settings
from state import Detection, Frame

class VisionSystem:
    """Converte resultados do modelo em detecções tipadas."""

    def __init__(self, settings: Settings) -> None:
        import torch
        from ultralytics import YOLO

        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.model = YOLO(str(settings.model_path))
        self.image_size = settings.image_size

    def update(self, frame: Frame) -> list[Detection]:
        """Rastreia os objetos presentes no quadro."""
        result = self.model.track(
            frame, imgsz=self.image_size, device=self.device, persist=True, verbose=False
        )[0]
        if result.boxes is None:
            return []
        detections: list[Detection] = []
        for index, box in enumerate(result.boxes):
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            track_id = int(box.id[0]) if box.id is not None else index
            label = result.names[int(box.cls[0])].capitalize()
            detections.append(Detection(track_id, (x1, y1, x2, y2), label))
        return detections


class VisionWorker:
    """Executa a visão em uma thread usando o quadro mais recente."""

    def __init__(self, vision: VisionSystem) -> None:
        self.vision = vision
        self._condition = Condition()
        self._frame: Frame | None = None
        self._detections: list[Detection] = []
        self._error: Exception | None = None
        self._stopped = False
        self._thread = Thread(target=self._run, name="yolo")
        self._thread.start()

    def submit(self, frame: Frame) -> None:
        """Substitui o quadro pendente sem esperar pela inferência."""
        frame = frame.copy()
        with self._condition:
            if self._stopped:
                return
            self._frame = frame
            self._condition.notify()

    def get_detections(self) -> list[Detection]:
        """Retorna as últimas detecções prontas ou propaga uma falha."""
        with self._condition:
            if self._error is not None:
                raise RuntimeError("A thread do YOLO falhou.") from self._error
            return self._detections.copy()

    def _run(self) -> None:
        """Espera por quadros e publica os resultados da visão."""
        try:
            while True:
                with self._condition:
                    self._condition.wait_for(
                        lambda: self._frame is not None or self._stopped
                    )
                    if self._stopped:
                        return
                    frame = self._frame
                    self._frame = None
                if frame is None:
                    continue
                detections = self.vision.update(frame)
                with self._condition:
                    self._detections = detections
        except Exception as error:
            with self._condition:
                self._error = error
                self._stopped = True

    def close(self) -> None:
        """Sinaliza o encerramento e aguarda a inferência em andamento."""
        with self._condition:
            self._stopped = True
            self._frame = None
            self._condition.notify()
        self._thread.join()
