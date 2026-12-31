import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from backend.multicam.adapters import ByteTrackTracker, RFDETRDetector


def detector_with_predictions(boxes, scores, names):
    detector = RFDETRDetector.__new__(RFDETRDetector)
    detector.model = Mock(class_names=['person', 'bicycle'])
    detector.model.predict.return_value = SimpleNamespace(
        xyxy=np.asarray(boxes, dtype=np.float32).reshape(-1, 4),
        confidence=np.asarray(scores, dtype=np.float32),
        data={'class_name': np.asarray(names, dtype=object)},
    )
    detector.person_detector = detector.person_fallback = None
    return detector


class RFDETRTests(unittest.TestCase):
    def test_people_only_inference_bypasses_unused_part_forward(self):
        detector = detector_with_predictions([], [], [])
        detector.person_detector = detector_with_predictions([[10, 10, 30, 50]], [.9], ['person'])
        image = np.zeros((80, 100, 3), np.uint8)
        expected = detector.predict(image, .1)
        detector.model.predict.reset_mock()
        np.testing.assert_array_equal(detector.predict(image, .1, detect_parts=False), expected)
        detector.model.predict.assert_not_called()
        self.assertEqual(detector.part_detections, {})

    def test_person_boxes_are_valid_source_pixels(self):
        detector = detector_with_predictions(
            [[-2, 4, 30, 60], [10, 10, 20, 20], [120, 0, 130, 30],
             [30, 40, 20, 60], [0, 0, np.inf, 20], [0, 0, 10, 20]],
            [.9, .8, .7, .6, .5, np.nan],
            ['person', 'bicycle', 'person', 'person', 'person', 'person'],
        )
        image = np.zeros((80, 100, 3), np.uint8)
        image[0, 0] = (1, 2, 3)
        rows = detector.predict(image, .1)
        np.testing.assert_allclose(rows, [[0, 4, 30, 60, .9, 0]])
        self.assertEqual(rows.dtype, np.float32)
        np.testing.assert_array_equal(detector.model.predict.call_args.args[0][0, 0], [3, 2, 1])

    def test_roi_offsets_preserves_full_boxes_and_prefers_stronger_weak_boxes(self):
        image = np.zeros((200, 300, 3), np.uint8)
        detector = detector_with_predictions(
            [[10, 10, 20, 30], [60, 10, 70, 30], [0, 10, 12, 30], [90, 12, 85, 30]],
            [.98, .9, .95, .99], ['person'] * 4,
        )
        full = np.array([[70, 50, 80, 70, .8, 0], [200, 80, 210, 100, .15, 0],
                         [201, 80, 211, 100, .35, 0]], np.float32)
        rows = detector.predict_people_roi(image, .4, (.2, .2, .8, .8), full)
        np.testing.assert_allclose(rows, [full[0], [120, 50, 130, 70, .9, 0], full[2]])
        self.assertEqual(detector.model.predict.call_args.args[0].shape, (120, 180, 3))

    def test_empty_people_result_has_stable_shape(self):
        detector = detector_with_predictions([], [], [])
        image = np.zeros((80, 100, 3), np.uint8)
        self.assertEqual(detector.predict(image, .1).shape, (0, 6))
        self.assertEqual(detector.predict_people_roi(image, .4, (0, 0, 1, 1),
                                                    np.empty((0, 6), np.float32)).shape, (0, 6))

    def test_invalid_primary_box_does_not_prevent_fallback(self):
        detector = detector_with_predictions([], [], [])
        detector.person_detector = detector_with_predictions([[110, 10, 120, 50]], [.9], ['person'])
        detector.person_fallback = detector_with_predictions([[10, 5, 30, 60]], [.8], ['person'])
        rows = detector.predict(np.zeros((80, 100, 3), np.uint8), .1, part_threshold=.4)
        np.testing.assert_allclose(rows, [[10, 5, 30, 60, .8, 0]])


class ByteTrackTests(unittest.TestCase):
    def test_indices_follow_current_input_through_both_association_stages(self):
        tracker = ByteTrackTracker(5, .4, .1)
        image = np.zeros((200, 200, 3), np.uint8)
        just_below_high = np.nextafter(np.float32(.4), np.float32(0))
        rows = np.array([[100, 100, 120, 160, just_below_high, 0], [10, 10, 30, 80, .4, 0],
                         [60, 10, 80, 80, .8, 0]], np.float32)
        features = np.zeros((3, 64), np.float32)
        first = tracker.update(rows, image, features, 0)
        ids = {int(row[7]): int(row[4]) for row in first}
        self.assertEqual(set(ids), {1, 2})
        second = rows[[2, 0, 1]].copy()
        second[2, 4] = .1
        tracked = tracker.update(second, image, features, .2)
        self.assertEqual({int(row[7]): int(row[4]) for row in tracked}, {0: ids[2], 2: ids[1]})
        self.assertEqual(tracker.update(rows[:0], image, features[:0], .4).shape, (0, 8))


if __name__ == '__main__':
    unittest.main()
