"""Verifica o contexto e o contrato de escolha de ações da Laya."""

import sys
import unittest
from concurrent.futures import Future

import numpy as np
import agent
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from model import Model, current_state
from settings import Settings
from state import Detection


class ModelTests(unittest.TestCase):
    def make_model(self):
        router = MagicMock()
        modules = {
            'torch': SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False)),
            'laya': SimpleNamespace(Router=lambda **kwargs: router),
        }
        with patch.dict(sys.modules, modules):
            model = Model()
        return model, router

    def test_context_preserves_history_and_object_details(self):
        history = ['[Response] Moved backward']
        context = current_state('Wander around', history, [Detection(2, (1, 2, 3, 4), 'Cup')])
        self.assertEqual(context['objects'][0]['label'], 'Cup')
        self.assertEqual(context['objects'][0]['track_id'], 2)
        history.append('RotateLeft')
        self.assertEqual(context['state'], ['[Response] Moved backward'])

    def test_action_question_and_history(self):
        model, router = self.make_model()
        model.objects = [Detection(2, (1, 2, 3, 4), 'Cup')]
        model.state = 'MoveBack'
        router.predict.return_value = {'answers': {'action': {'choice': 'MoveAhead'}}}
        self.assertEqual(model.choose_action(['MoveAhead', 'MoveBack']), 'MoveAhead')
        context, questions = router.predict.call_args.args
        self.assertEqual(context['goal'], 'Wander around')
        self.assertIn('[Action] MoveBack', context['state'][0])
        self.assertEqual(questions['action']['instructions'], 'Which action to do now?')
        self.assertEqual(questions['action']['criteria'], ['MoveAhead', 'MoveBack'])
        self.assertEqual(len(model.state), 2)
        self.assertIn('[Action] MoveAhead', model.state[-1])
        self.assertNotIn('Object: None', model.state[-1])

    def test_environment_response_is_available_to_the_next_decision(self):
        model, router = self.make_model()
        model.state = 'MoveLeft'
        model.receive_response('Agent collided with a wall')
        router.predict.return_value = {'answers': {'action': {'choice': 'RotateRight'}}}

        model.choose_action(['RotateRight'])

        history = router.predict.call_args.args[0]['state']
        self.assertEqual(len(history), 2)
        self.assertIn('[Action] MoveLeft', history[0])
        self.assertIn('[Response] Agent collided with a wall', history[1])
        self.assertIn('[Action] RotateRight', model.state[-1])

    def test_invalid_choice_is_rejected(self):
        model, router = self.make_model()
        router.predict.return_value = {'answers': {'action': {'choice': 'Fly'}}}
        with self.assertRaises(ValueError):
            model.choose_action(['MoveAhead'])
        with self.assertRaises(ValueError):
            model.choose_action([])

    def test_agent_executes_and_records_action_result(self):
        class ImmediateExecutor:
            def __init__(self, **kwargs):
                pass

            def submit(self, function, *args):
                future = Future()
                future.set_result(function(*args))
                return future

            def shutdown(self, **kwargs):
                pass

        for outcomes in ([True, True, True], [False], [True, False], [None]):
            with patch('agent.USE_LAYA', False), patch('agent.USE_YOLO', False), \
                    patch('agent.Settings', return_value=Settings(motion_steps=3)), \
                    patch('agent.Planner') as planner, patch('agent.VisionSystem') as vision, \
                    patch('agent.Simulation') as simulation, patch('agent.Visual') as visual, \
                    patch('agent.ThreadPoolExecutor', ImmediateExecutor):
                planner.return_value.choose_action.return_value = ('MoveAhead', None)
                simulation.return_value.get_frame.return_value = np.zeros((100, 200, 3), dtype=np.uint8)
                simulation.return_value.step.side_effect = [
                    ValueError('Missing objectId') if success is None else SimpleNamespace(
                        metadata={'lastActionSuccess': success, 'errorMessage': 'Collided with the wall'}
                    ) for success in outcomes
                ]
                visual.return_value.show.side_effect = [True] * (len(outcomes) + 1) + [False]
                agent.main()
                self.assertEqual(simulation.return_value.step.call_count, len(outcomes))
                self.assertEqual(simulation.return_value.step.call_args.args, ('MoveAhead', None))
                result = planner.return_value.receive_response.call_args.args
                self.assertEqual(result[2], outcomes[-1] is True)
                vision.assert_not_called()
                simulation.return_value.close.assert_called_once()
                visual.return_value.close.assert_called_once()


if __name__ == '__main__':
    unittest.main()
