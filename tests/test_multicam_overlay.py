import unittest
from unittest.mock import patch

import numpy as np

from backend.multicam.report import draw_observations


class OverlayTests(unittest.TestCase):
    def test_only_local_id_is_drawn_and_input_is_not_modified(self):
        image = np.zeros((100, 160, 3), dtype=np.uint8)
        detection = {"xyxy": [10, 10, 50, 80], "local_track_id": 2,
                     "score": .95, "global_person_id": "G1",
                     "association_status": "candidate"}
        with patch("backend.multicam.report.cv2.putText") as text:
            result = draw_observations(image, [detection])
        self.assertEqual([call.args[1] for call in text.call_args_list], ["L2"])
        self.assertFalse(image.any())
        self.assertTrue(result.any())

    def test_untracked_detection_has_box_without_fake_id(self):
        with patch("backend.multicam.report.cv2.putText") as text:
            draw_observations(np.zeros((100, 160, 3), dtype=np.uint8),
                              [{"xyxy": [10, 10, 50, 80]}])
        text.assert_not_called()
