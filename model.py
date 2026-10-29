"""Escolha de ações com objetivo, histórico e detecções da visão."""

from dataclasses import asdict
from time import strftime

from state import Detection


def current_state(goal: str, state: list[str], objects: list[Detection]) -> dict:
    """Reúne o contexto usado pelo modelo para escolher uma ação."""
    return {
        "goal": goal,
        "state": state.copy(),
        "objects": [asdict(detection) for detection in objects],
    }


def _bayes_score(
    laya_score: float,
    false_positive_rate: float,
    true_case_rate: float,
) -> float:
    """Calcula P(V|A) com o score P(A), P(A|F) e P(V); exige score positivo."""
    false_case_rate = 1 - true_case_rate
    false_positive_probability = false_positive_rate * false_case_rate
    return 1 - false_positive_probability / laya_score


class Model:
    """Mantém o contexto da tarefa e consulta a Laya."""

    def __init__(
        self,
        goal: str = "Wander around",
        state: list[str] | None = None,
        objects: list[Detection] | None = None,
    ) -> None:
        import torch
        from laya import Router

        self._goal = goal
        self._state = state.copy() if state is not None else []
        self._objects = objects.copy() if objects is not None else []
        self.model = Router(preload=True, device="cuda" if torch.cuda.is_available() else "cpu")

    @property
    def goal(self) -> str:
        """Retorna o objetivo atual."""
        return self._goal

    @goal.setter
    def goal(self, goal:str) -> None:
        self._goal = goal

    @property
    def objects(self) -> list[Detection]:
        """Retorna as últimas detecções disponíveis."""
        return self._objects

    @objects.setter
    def objects(self, objects:list[Detection]) -> None:
        self._objects = objects.copy()

    @property
    def state(self) -> list[str]:
        """Retorna o histórico de ações e seus resultados."""
        return self._state

    @state.setter
    def state(self, action: str, object: str | None = None) -> None:
        entry = f"[{strftime('%H:%M:%S')}] [Action] {action}"
        if object is not None:
            entry += f" [Object] {object}"
        self._state.append(entry)

    def receive_response(self, response: str) -> None:
        """Adiciona a resposta do ambiente ao histórico."""
        self._state.append(f"[{strftime('%H:%M:%S')}] [Response] {response}")

    def clearState(self) -> None:
        """Limpa o histórico da tarefa."""
        self._state.clear()

    def choose_action(self, actions: list[str]) -> str:
        """Escolhe uma das ações disponíveis a partir do contexto atual."""
        if not actions:
            raise ValueError("É necessário fornecer pelo menos uma ação.")
        question = {
            "action": {
                "type": "choice",
                "instructions": "Which action to do now?",
                "criteria": actions,
            }
        }
        context = current_state(self.goal, self.state, self.objects)
        result = self.model.predict(context, question)
        action = result["answers"]["action"]["choice"]
        if action not in actions:
            raise ValueError(f"A Laya retornou uma ação desconhecida: {action}")

        self.state = action
        return action

    def isGoalACHIEVED(self) -> bool:
        """Verifica a conclusão da tarefa usando o critério existente."""
        question = {
            "isTaskComplete": {
                "type": "noul",
                "instructions": "Is the task complete?",
            }
        }
        context = current_state(self.goal, self.state, self.objects)
        result = self.model.predict(context, question)
        laya_score = result["answers"]["isTaskComplete"]["noul"]
        if laya_score == 0:
            return False

        # Constantes de calibração a substituir pelos resultados dos testes.
        false_positive_rate = 0.0
        true_case_rate = 0.3
        confidence = _bayes_score(
            laya_score, false_positive_rate, true_case_rate
        )
        if confidence > 0.8:
            self.clearState()
            return True
        return False
