"""Verifica a execução concorrente e a preparação do HUD."""

import unittest
from threading import Event
from unittest.mock import patch

import numpy as np

from settings import Settings
from state import Detection
from vision import VisionWorker
from visual import Visual


class PipelineTests(unittest.TestCase):
    def test_worker_keeps_only_latest_pending_frame(self) -> None:
        started, release, finished = Event(), Event(), Event()
        seen = []

        class SlowVision:
            def update(self, frame):
                seen.append(int(frame[0, 0, 0]))
                if len(seen) == 1:
                    started.set()
                    if not release.wait(2):
                        raise TimeoutError("A inferência não foi liberada.")
                else:
                    finished.set()
                return [Detection(seen[-1], (0, 0, 1, 1))]

        worker = VisionWorker(SlowVision())
        try:
            worker.submit(np.full((2, 2, 3), 1, dtype=np.uint8))
            self.assertTrue(started.wait(2))
            self.assertEqual(worker.get_detections(), [])
            worker.submit(np.full((2, 2, 3), 2, dtype=np.uint8))
            frame = np.full((2, 2, 3), 3, dtype=np.uint8)
            worker.submit(frame)
            frame[:] = 9
            release.set()
            self.assertTrue(finished.wait(2))
        finally:
            release.set()
            worker.close()
        self.assertEqual(seen, [1, 3])
        self.assertEqual(worker.get_detections()[0].track_id, 3)
        self.assertFalse(worker._thread.is_alive())

    def test_worker_propagates_inference_failure(self) -> None:
        class BrokenVision:
            def update(self, frame):
                raise ValueError("Falha de inferência")

        worker = VisionWorker(BrokenVision())
        worker.submit(np.zeros((2, 2, 3), dtype=np.uint8))
        worker._thread.join(timeout=2)
        try:
            self.assertFalse(worker._thread.is_alive())
            with self.assertRaises(RuntimeError) as raised:
                worker.get_detections()
            self.assertIsInstance(raised.exception.__cause__, ValueError)
        finally:
            worker.close()

    def test_idle_worker_stops(self) -> None:
        worker = VisionWorker(None)
        worker.close()
        self.assertFalse(worker._thread.is_alive())

    def test_hud_is_resized_only_during_initialization(self) -> None:
        frame = np.zeros((100, 200, 3), dtype=np.uint8)
        with patch('visual.cv2.namedWindow'), patch('visual.cv2.imshow'), \
                patch('visual.cv2.waitKey', return_value=-1), \
                patch('visual.cv2.destroyWindow'), \
                patch('visual.cv2.resize', wraps=__import__('cv2').resize) as resize:
            visual = Visual(Settings(), (200, 100))
            try:
                self.assertEqual(resize.call_count, 1)
                visual.show(frame, [], 0.01)
                visual.show(frame, [], 0.01)
                self.assertEqual(resize.call_count, 1)
                self.assertFalse(frame.any())
            finally:
                visual.close()


if __name__ == '__main__':
    unittest.main()
