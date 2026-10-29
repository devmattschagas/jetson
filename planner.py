"""Memória espacial persistente e planejamento hierárquico de tarefas."""

import json
from math import atan2, degrees, hypot
from urllib.request import Request, urlopen

from settings import Settings


class PlanningError(RuntimeError):
    """Indica que não foi possível obter um plano válido."""


class Planner:
    """Mantém observações e transforma subtarefas em ações do simulador."""

    def __init__(self, settings: Settings, use_llm: bool) -> None:
        self.settings = settings
        self.use_llm = use_llm
        self.memory = {}
        self.plan = []
        self.history = []
        self.visits = {}
        self.failures = 0
        self.finished = False
        self.scene = None

    def observe(self, event) -> None:
        """Guarda apenas objetos observados; memória antiga não prova visibilidade."""
        scene = event.metadata.get("sceneName", self.settings.scene)
        if self.scene != scene:
            self.memory.clear()
            self.plan.clear()
            self.scene = scene
        self.visible = {}
        self.agent = event.metadata["agent"]
        self.inventory = event.metadata.get("inventoryObjects", [])
        fields = ("objectId", "objectType", "position", "pickupable", "receptacle",
                  "openable", "isOpen", "toggleable", "isToggled", "isPickedUp",
                  "parentReceptacles", "receptacleObjectIds", "sliceable", "isSliced")
        for obj in event.metadata["objects"]:
            if obj.get("visible") or obj.get("isPickedUp"):
                record = {key: obj.get(key) for key in fields}
                record["description"] = (f'{obj["objectType"]} em {obj["position"]}; '
                                         f'carregável={obj.get("pickupable", False)}; '
                                         f'aberto={obj.get("isOpen", False)}; '
                                         f'ligado={obj.get("isToggled", False)}')
                self.memory[obj["objectId"]] = record
                if obj.get("visible"):
                    self.visible[obj["objectId"]] = record
        self.settings.memory_path.write_text(json.dumps(
            {"scene": scene, "objects": self.memory}, ensure_ascii=False, indent=2))

    def query(self) -> list[dict]:
        """Repete respostas inválidas sem executar planos parciais."""
        for attempt in range(3):
            try:
                return self._query()
            except (ValueError, KeyError, TypeError, OSError) as error:
                print(f"Plano inválido ou indisponível ({attempt + 1}/3): {error}")
        raise PlanningError("MiniCPM não retornou um plano válido após 3 tentativas.")

    def _query(self) -> list[dict]:
        """Solicita subtarefas estruturadas à MiniCPM local via Ollama."""
        context = {"goal": self.settings.goal, "memory": self.memory,
                   "inventory": self.inventory, "history": self.history[-20:]}
        prompt = ('Return JSON {"steps": [{"action": "PickupObject", "target": "Mug"}]}. '
                  'Use only PickupObject, PutObject, OpenObject, CloseObject, ToggleObjectOn, '
                  'ToggleObjectOff, SliceObject. Target is an objectType or observed objectId. '
                  'Return at most 4 short steps. No explanations or repeated steps. '
                  'Never pick unrelated objects as substitutes for the requested object. '
                  'Plan remaining steps, including prerequisites. Empty steps only if goal is achieved. '
                  'Use memory descriptions and positions; unknown objects must be searched for. ')
        request = Request(self.settings.llm_url, data=json.dumps({
            "model": self.settings.llm_model, "stream": False, "format": {"type": "object", "properties": {"steps": {
                "type": "array", "maxItems": 4, "items": {"type": "object", "properties": {
                    "action": {"type": "string", "enum": ["PickupObject", "PutObject",
                        "OpenObject", "CloseObject", "ToggleObjectOn", "ToggleObjectOff", "SliceObject"]},
                    "target": {"type": "string", "minLength": 1, "maxLength": 160}}, "required": ["action", "target"]}}},
                "required": ["steps"]},
            "think": False, "options": {"temperature": 0, "num_predict": 1024},
            "messages": [{"role": "system", "content": prompt},
                         {"role": "user", "content": json.dumps(context)}],
        }).encode(), headers={"Content-Type": "application/json"})
        with urlopen(request, timeout=120) as response:
            result = json.load(response)
        if result.get("done_reason") == "length":
            raise ValueError("Resposta truncada pelo limite de tokens.")
        steps = json.loads(result["message"]["content"])["steps"]
        allowed = {"PickupObject", "PutObject", "OpenObject", "CloseObject",
                   "ToggleObjectOn", "ToggleObjectOff", "SliceObject"}
        if not isinstance(steps, list) or len(steps) > 4 or any(
            not isinstance(step, dict) or step.get("action") not in allowed
            or not isinstance(step.get("target"), str)
            or not 0 < len(step["target"].strip()) <= 160 for step in steps
        ):
            raise ValueError("A LLM retornou subtarefas inválidas.")
        return steps

    def choose_action(self) -> tuple[str, str | None]:
        """Busca alvos lembrados e só interage com instâncias visíveis."""
        if len(self.history) >= 1000:
            raise PlanningError("Limite de 1000 ações atingido sem concluir a tarefa.")
        if self.failures >= 10:
            raise PlanningError("Tarefa interrompida após 10 falhas de execução.")
        if self.history and not self.history[-1]["success"]:
            recovery = ("MoveBack", "MoveLeft", "MoveRight", "RotateLeft", "RotateRight")
            return recovery[(self.failures - 1) % len(recovery)], None
        if not self.plan:
            if self.use_llm:
                self.plan = self.query()
            elif not self.inventory:
                objects = [obj for obj in self.memory.values() if obj.get("pickupable")]
                if objects:
                    self.plan = [{"action": "PickupObject", "target": objects[0]["objectId"]}]
            else:
                self.finished = True
            if not self.plan and self.use_llm:
                self.finished = True
        if self.finished:
            return "", None
        target = self.plan[0]["target"] if self.plan else ""
        matches = [obj for obj in self.memory.values()
                   if target in (obj["objectId"], obj["objectType"])]
        matches.sort(key=lambda obj: hypot(obj["position"]["x"] - self.agent["position"]["x"],
                                           obj["position"]["z"] - self.agent["position"]["z"]))
        for obj in matches:
            if obj["objectId"] in self.visible:
                return self.plan[0]["action"], obj["objectId"]
        position = self.agent["position"]
        if matches:
            destination = matches[0]["position"]
            dx, dz = destination["x"] - position["x"], destination["z"] - position["z"]
            angle = (degrees(atan2(dx, dz)) - self.agent["rotation"]["y"] + 180) % 360 - 180
            if abs(angle) > 25:
                return ("RotateRight" if angle > 0 else "RotateLeft"), None
            if hypot(dx, dz) > 0.7:
                return "MoveAhead", None
            return "LookDown", None
        cell = (round(position["x"], 1), round(position["z"], 1))
        count = self.visits.get(cell, 0)
        self.visits[cell] = count + 1
        return ("RotateRight" if count % 6 < 4 else "MoveAhead"), None

    def receive_response(self, action: str, target: str | None, success: bool, error: str) -> None:
        """Avança somente após confirmação da execução pelo ambiente."""
        self.history.append({"action": action, "target": target, "success": success, "error": error})
        if success and target and self.plan:
            self.plan.pop(0)
        if not success:
            self.failures += 1
            if self.use_llm and target:
                self.plan.clear()
