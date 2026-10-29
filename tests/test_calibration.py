"""Verifica a fórmula de Bayes e a chamada na conclusão da tarefa."""

import unittest
from unittest.mock import MagicMock

from model import Model, _bayes_score


class CalibrationTests(unittest.TestCase):
    def test_zero_false_positive_rate_returns_certainty(self):
        self.assertEqual(_bayes_score(0.85, 0, 0.3), 1)
        self.assertEqual(_bayes_score(0.1, 0, 0.3), 1)

    def test_correction_uses_the_two_probability_constants(self):
        self.assertAlmostEqual(_bayes_score(0.8, 0.1, 0.3), 0.9125)
        self.assertAlmostEqual(_bayes_score(0.4, 0.1, 0.3), 0.825)

    def test_formula_is_undefined_for_zero_score(self):
        with self.assertRaises(ZeroDivisionError):
            _bayes_score(0, 0.1, 0.3)

    def test_completion_handles_zero_before_applying_bayes(self):
        model = Model.__new__(Model)
        model._goal = "Wander around"
        model._state = ["MoveAhead"]
        model._objects = []
        model.model = MagicMock()
        model.model.predict.return_value = {"answers": {"isTaskComplete": {"noul": 0}}}
        self.assertFalse(model.isGoalACHIEVED())
        self.assertEqual(model.state, ["MoveAhead"])
        model.model.predict.return_value = {"answers": {"isTaskComplete": {"noul": 0.85}}}
        self.assertTrue(model.isGoalACHIEVED())
        self.assertEqual(model.state, [])


if __name__ == '__main__':
    unittest.main()
