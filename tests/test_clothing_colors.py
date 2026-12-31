import unittest

import numpy as np

from backend.ai.clothing_colors import dominant_color, estimate_clothing_colors


class ClothingColorTests(unittest.TestCase):
    def test_kmeans_returns_one_dominant_color_for_mixed_region(self):
        region = np.full((32, 32, 3), (255, 0, 0), dtype=np.uint8)
        region[:, 24:] = (0, 0, 255)
        self.assertEqual(dominant_color(region), {
            "name": "blue", "label": "xanh dương", "dominant_fraction": .75,
        })

    def test_dark_color_cast_is_not_reported_as_bright_blue(self):
        frame = np.full((100, 100, 3), (65, 47, 47), dtype=np.uint8)
        colors = estimate_clothing_colors(frame, [0, 0, 100, 100])
        self.assertEqual(colors["upper"]["name"], "black")
        self.assertEqual(dominant_color(frame, enhance_low_light=True)["name"], "black")

    def test_dark_navy_retains_its_hue(self):
        navy = np.full((16, 16, 3), (45, 25, 20), dtype=np.uint8)
        self.assertEqual(dominant_color(navy)["name"], "blue")

    def test_mask_excludes_background_and_empty_masks_abstain(self):
        image = np.full((16, 16, 3), 230, dtype=np.uint8)
        mask = np.zeros(image.shape[:2], dtype=bool)
        mask[:4, :4] = True
        image[mask] = (45, 25, 20)
        self.assertEqual(dominant_color(image, mask=mask)["name"], "blue")
        self.assertEqual(dominant_color(image, mask=~np.ones_like(mask))["name"], "unknown")

    def test_hsv_votes_on_visible_pixels_and_abstains_on_empty_mask(self):
        frame = np.full((16, 16, 3), 200, dtype=np.uint8)
        self.assertEqual(dominant_color(frame, method="hsv")["name"], "gray")
        mask = np.zeros(frame.shape[:2], dtype=bool)
        self.assertEqual(dominant_color(frame, mask=mask, method="hsv")["name"], "unknown")
        mask[:4, :4] = True
        frame[mask] = (45, 25, 20)
        self.assertEqual(dominant_color(frame, mask=mask, method="hsv")["name"], "blue")

    def test_torso_and_legs_ignore_head_and_background(self):
        frame = np.full((100, 100, 3), (0, 255, 0), dtype=np.uint8)
        frame[23:52, 25:75] = (255, 0, 0)
        frame[56:85, 25:75] = (0, 0, 0)
        colors = estimate_clothing_colors(frame, [0, 0, 100, 100])
        self.assertEqual(colors["upper"]["name"], "blue")
        self.assertEqual(colors["lower"]["name"], "black")

    def test_invalid_and_small_boxes_are_unknown(self):
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        for box in ([1, 1, 4, 8], [80, 80, 10, 10], [-90, -90, -20, -20], [0, 0, float("nan"), 20]):
            colors = estimate_clothing_colors(frame, box)
            self.assertEqual(colors["upper"]["name"], "unknown")
            self.assertEqual(colors["lower"]["name"], "unknown")

    def test_shorts_are_not_replaced_by_exposed_leg_color(self):
        frame = np.full((100, 100, 3), (80, 130, 180), dtype=np.uint8)
        frame[50:71, 25:75] = (255, 0, 0)
        colors = estimate_clothing_colors(frame, [0, 0, 100, 100])
        self.assertEqual(colors["lower"]["name"], "blue")

    def test_clipping_never_wraps_negative_coordinates(self):
        frame = np.full((100, 100, 3), 255, dtype=np.uint8)
        colors = estimate_clothing_colors(frame, [-10, -10, 100, 100])
        self.assertEqual(colors["upper"]["name"], "white")


if __name__ == "__main__":
    unittest.main()
