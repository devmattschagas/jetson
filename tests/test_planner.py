"""Verifica memória observada e avanço de subtarefas."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from unittest.mock import patch

from planner import Planner, PlanningError
from settings import Settings


class PlannerTests(unittest.TestCase):
    def test_memory_survives_loss_of_visibility_and_failure_keeps_subgoal(self):
        with tempfile.TemporaryDirectory() as directory:
            planner = Planner(Settings(memory_path=Path(directory) / 'memory.json'), False)
            obj = {'objectId': 'Mug|1', 'objectType': 'Mug', 'visible': True,
                   'pickupable': True, 'position': {'x': 0, 'y': 0, 'z': 1}}
            hidden = dict(obj, objectId='Mug|2', visible=False)
            event = SimpleNamespace(metadata={
                'sceneName': 'Kitchen', 'objects': [obj, hidden], 'inventoryObjects': [],
                'agent': {'position': {'x': 0, 'y': 0, 'z': 0}, 'rotation': {'y': 0}}})
            planner.observe(event)
            self.assertNotIn('Mug|2', planner.memory)
            self.assertEqual(planner.choose_action(), ('PickupObject', 'Mug|1'))
            planner.receive_response('PickupObject', 'Mug|1', False, 'Too far')
            self.assertEqual(len(planner.plan), 1)
            obj['visible'] = False
            planner.observe(event)
            self.assertIn('Mug|1', planner.memory)
            self.assertNotIn('Mug|1', planner.visible)
            planner.receive_response('PickupObject', 'Mug|1', True, '')
            self.assertFalse(planner.plan)
            event.metadata['sceneName'] = 'AnotherRoom'
            planner.observe(event)
            self.assertFalse(planner.memory)

    def test_holding_an_object_finishes_fallback(self):
        planner = Planner(Settings(), False)
        planner.inventory = [{'objectId': 'Mug|1'}]
        self.assertEqual(planner.choose_action(), ('', None))
        self.assertTrue(planner.finished)

    def test_invalid_json_is_retried_and_never_used_as_partial_plan(self):
        planner = Planner(Settings(), True)
        error = json.JSONDecodeError('Unterminated string', '{', 1)
        expected = [{'action': 'PickupObject', 'target': 'Cup'}]
        with patch.object(planner, '_query', side_effect=[error, expected]) as query:
            self.assertEqual(planner.query(), expected)
            self.assertEqual(query.call_count, 2)
        with patch.object(planner, '_query', side_effect=error) as query:
            with self.assertRaises(PlanningError):
                planner.query()
            self.assertEqual(query.call_count, 3)

    def test_collision_recovery_preserves_plan_and_avoids_llm_call(self):
        planner = Planner(Settings(), True)
        planner.plan = [{'action': 'PickupObject', 'target': 'Cup'}]
        with patch.object(planner, 'query') as query:
            planner.receive_response('MoveAhead', None, False, 'Wall is blocking')
            self.assertEqual(planner.choose_action(), ('MoveBack', None))
            planner.receive_response('MoveBack', None, False, 'Held item collision')
            self.assertEqual(planner.choose_action(), ('MoveLeft', None))
            query.assert_not_called()
        self.assertEqual(planner.plan[0]['target'], 'Cup')
