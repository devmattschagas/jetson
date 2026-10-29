"""Verifica a divisão das ações em passos menores."""

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from settings import Settings
from simulation import Simulation


class SimulationTests(unittest.TestCase):
    def test_navigation_uses_small_steps_without_grid_snapping(self):
        controller = MagicMock()
        constructor = MagicMock(return_value=controller)
        with patch.dict(sys.modules, {
            'ai2thor': SimpleNamespace(),
            'ai2thor.controller': SimpleNamespace(Controller=constructor),
        }):
            simulation = Simulation(Settings())
        self.assertFalse(constructor.call_args.kwargs['snapToGrid'])
        for action in ('MoveAhead', 'MoveBack', 'MoveLeft', 'MoveRight'):
            simulation.step(action)
            parameters = controller.step.call_args.kwargs
            self.assertEqual(parameters['action'], action)
            self.assertAlmostEqual(parameters['moveMagnitude'] * 15, 0.25)
        for action in ('RotateLeft', 'RotateRight'):
            simulation.step(action)
            parameters = controller.step.call_args.kwargs
            self.assertEqual(parameters['action'], action)
            self.assertEqual(parameters['degrees'] * 15, 90)
        with self.assertRaises(ValueError):
            simulation.step('PickupObject')

    def test_interaction_requires_visible_object_and_passes_identifier(self):
        simulation = Simulation.__new__(Simulation)
        simulation.settings = Settings()
        simulation._controller = MagicMock()
        simulation.controller.last_event.metadata = {'objects': [
            {'objectId': 'Mug|1', 'visible': True},
            {'objectId': 'Mug|2', 'visible': False},
        ]}
        simulation.step('PickupObject', 'Mug|1')
        simulation.controller.step.assert_called_once_with(action='PickupObject', objectId='Mug|1')
        with self.assertRaises(ValueError):
            simulation.step('PickupObject', 'Mug|2')
        self.assertEqual(simulation.controller.step.call_count, 1)

    def test_thor_visual_coordinates_and_ids_survive_detection_reordering(self):
        simulation = Simulation.__new__(Simulation)
        simulation._track_ids = {}
        simulation._controller = MagicMock()
        event = simulation.controller.last_event
        event.metadata = {'objects': [
            {'objectId': 'Cup|1', 'objectType': 'Cup', 'visible': True},
            {'objectId': 'Mug|2', 'objectType': 'Mug', 'visible': False},
        ]}
        event.instance_detections2D = {'Cup|1': (10, 20, 30, 40), 'Mug|2': (50, 60, 70, 80)}
        first = simulation.get_detections()
        self.assertEqual(first[0].bounds, (10, 20, 30, 40))
        self.assertEqual(first[1].label, 'Mug')
        event.instance_detections2D = {'Mug|2': (51, 61, 71, 81), 'Cup|1': (11, 21, 31, 41)}
        second = simulation.get_detections()
        self.assertEqual(first[0].track_id, second[1].track_id)
        self.assertEqual(first[1].track_id, second[0].track_id)
        self.assertEqual(second[0].bounds, (51, 61, 71, 81))


if __name__ == '__main__':
    unittest.main()
