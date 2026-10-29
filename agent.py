"""Fluxo principal: simulação, visão em thread e saída visual."""

from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

from model import Model
from settings import Settings, USE_YOLO, USE_LAYA, USE_LLM
from planner import Planner, PlanningError
from simulation import Simulation
from vision import VisionSystem, VisionWorker
from visual import Visual


def choose_action(planner: Planner, model: Model | None) -> tuple[str, str | None]:
    """Consulta a LAYA como avaliação auxiliar da próxima subtarefa."""
    action, target = planner.choose_action()
    if model and action:
        model.receive_response(f"Subtarefa proposta: {action}; alvo: {target}")
        # A avaliação é registrada; sucesso depende da resposta do simulador.
        question = {"evaluation": {"type": "noul", "instructions":
                    "Is the proposed action useful for the goal given the observations?"}}
        context = {"goal": planner.settings.goal, "memory": planner.memory,
                   "history": planner.history[-20:], "action": action, "target": target}
        result = model.model.predict(context, question)
        model.receive_response(f"Avaliação LAYA: {result['answers']['evaluation']['noul']}")
    return action, target


def main() -> None:
    """Encaminha os quadros sem bloquear o visual pela inferência."""
    settings = Settings()
    model = Model(goal=settings.goal) if USE_LAYA else None
    planner = Planner(settings, USE_LLM)
    action_responses = {
        "MoveAhead": "Moved forward",
        "MoveBack": "Moved backward",
        "MoveLeft": "Moved left",
        "MoveRight": "Moved right",
        "RotateLeft": "Turned left",
        "RotateRight": "Turned right",
    }
    vision = VisionWorker(VisionSystem(settings)) if USE_YOLO else None
    try:
        simulation = Simulation(settings)
        try:
            frame = simulation.get_frame()
            height, width = frame.shape[:2]
            print("Resolução real:", width, "x", height)
            visual = Visual(settings, (width, height))
            decisions = ThreadPoolExecutor(max_workers=1, thread_name_prefix="laya")
            try:
                pending_action = None
                action = ""
                remaining_steps = 0
                last_time = perf_counter()
                while True:
                    frame = simulation.get_frame()
                    if vision is not None:
                        vision.submit(frame)
                    detections = vision.get_detections() if vision else simulation.get_detections()
                    now = perf_counter()
                    dt = now - last_time
                    last_time = now
                    if not visual.show(frame, detections, dt):
                        break
                    if pending_action is not None and pending_action.done():
                        try:
                            action, object_id = pending_action.result()
                        except PlanningError as error:
                            print(f"Tarefa interrompida: {error}")
                            break
                        if not action:
                            print("Planejador encerrou a tarefa; confira o resultado no ambiente.")
                            break
                        pending_action = None
                        remaining_steps = settings.motion_steps if action in action_responses else 1
                    if remaining_steps > 0:
                        try:
                            event = simulation.step(action, object_id)
                        except ValueError as error:
                            planner.receive_response(action, object_id, False, str(error))
                            if model:
                                model.receive_response(str(error))
                            remaining_steps = 0
                        else:
                            remaining_steps -= 1
                            if not event.metadata["lastActionSuccess"]:
                                planner.receive_response(action, object_id, False, event.metadata["errorMessage"])
                                if model:
                                    model.receive_response(event.metadata["errorMessage"])
                                remaining_steps = 0
                            elif remaining_steps == 0:
                                planner.receive_response(action, object_id, True, "")
                                if model:
                                    model.receive_response(action_responses.get(action, action))
                        if remaining_steps == 0:
                            print(planner.history[-1])
                    if pending_action is None and remaining_steps == 0:
                        planner.observe(simulation.controller.last_event)
                        if model:
                            model.objects = detections
                        pending_action = decisions.submit(choose_action, planner, model)
            finally:
                try:
                    decisions.shutdown(wait=True, cancel_futures=True)
                finally:
                    visual.close()
        finally:
            simulation.close()
    finally:
        if vision:
            vision.close()


if __name__ == "__main__":
    main()
