from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "backend"))

try:
    import cv2
except ModuleNotFoundError:
    cv2 = None

try:
    import numpy as np
except ModuleNotFoundError:
    np = None

missing_dependencies = []
if cv2 is None:
    missing_dependencies.append("OpenCV")
if np is None:
    missing_dependencies.append("NumPy")

if cv2 is not None and np is not None:
    from taurus.vision.visualization import draw_detections
    from taurus.vision.yellow_detector import YellowBallDetector

from taurus.config import provisional_config


@unittest.skipUnless(cv2 is not None and np is not None, "OpenCV and NumPy are not installed")
class YellowBallDetectorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = provisional_config()
        self.detector = YellowBallDetector(self.config.yellow_detector)

    def yellow_image(self) -> np.ndarray:
        image = np.zeros((240, 320, 3), dtype=np.uint8)
        cv2.circle(image, (160, 120), 35, (0, 255, 255), -1)
        return image

    def test_synthetic_yellow_circle_is_detected(self) -> None:
        detections = self.detector.detect(self.yellow_image(), timestamp_seconds=1.25)
        self.assertGreaterEqual(len(detections), 1)
        detection = detections[0]
        self.assertAlmostEqual(detection.center_x, 160.0, delta=2.0)
        self.assertAlmostEqual(detection.center_y, 120.0, delta=2.0)
        self.assertGreater(detection.radius, 0.0)
        self.assertGreater(detection.circularity, 0.65)
        self.assertGreaterEqual(detection.solidity, 0.85)
        self.assertGreaterEqual(detection.extent, 0.65)
        self.assertEqual(detection.pipeline, "daylight-yellow-hsv")
        self.assertEqual(detection.timestamp_seconds, 1.25)

    def test_image_without_yellow_returns_no_detections(self) -> None:
        image = np.full((240, 320, 3), (30, 30, 30), dtype=np.uint8)
        detections = self.detector.detect(image, timestamp_seconds=2.0)
        self.assertEqual(detections, [])

    def test_multiple_yellow_circular_objects_are_returned(self) -> None:
        image = np.zeros((240, 320, 3), dtype=np.uint8)
        cv2.circle(image, (80, 120), 30, (0, 255, 255), -1)
        cv2.circle(image, (240, 120), 30, (0, 255, 255), -1)
        detections = self.detector.detect(image, timestamp_seconds=3.0)
        self.assertEqual(len(detections), 2)

    def test_small_noise_regions_are_rejected(self) -> None:
        image = np.zeros((240, 320, 3), dtype=np.uint8)
        cv2.rectangle(image, (100, 100), (102, 102), (0, 255, 255), -1)
        detections = self.detector.detect(image, timestamp_seconds=4.0)
        self.assertEqual(detections, [])

    def test_non_circular_yellow_shape_is_rejected(self) -> None:
        image = np.zeros((240, 320, 3), dtype=np.uint8)
        cv2.rectangle(image, (80, 80), (200, 120), (0, 255, 255), -1)
        detections = self.detector.detect(image, timestamp_seconds=5.0)
        self.assertEqual(detections, [])

    def test_yellow_elongated_ellipse_is_rejected(self) -> None:
        image = np.zeros((240, 320, 3), dtype=np.uint8)
        cv2.ellipse(
            image,
            (160, 120),
            (100, 25),
            0,
            0,
            360,
            (0, 255, 255),
            -1,
        )
        detections = self.detector.detect(image, timestamp_seconds=5.5)
        self.assertEqual(detections, [])

    def test_irregular_yellow_polygon_is_rejected(self) -> None:
        image = np.zeros((240, 320, 3), dtype=np.uint8)
        polygon = np.array(
            [[70, 80], [150, 70], [205, 115], [155, 180], [90, 155]],
            dtype=np.int32,
        )
        cv2.fillPoly(image, [polygon], (0, 255, 255))
        detections = self.detector.detect(image, timestamp_seconds=5.75)
        self.assertEqual(detections, [])

    def test_yellow_square_and_dark_shadow_are_rejected(self) -> None:
        image = np.zeros((240, 320, 3), dtype=np.uint8)
        cv2.rectangle(image, (40, 60), (140, 160), (0, 240, 245), -1)  # yellow square sticky note
        cv2.circle(image, (240, 120), 30, (18, 45, 55), -1)  # dark brown shadow circle (V < 75)
        detections = self.detector.detect(image, timestamp_seconds=5.8)
        self.assertEqual(detections, [])

    def test_real_world_glared_and_motion_blurred_yellow_balls_are_detected(self) -> None:
        # Ball with specular glare notch at the edge (circularity ~0.62, previously dropped at 0.65)
        glare_img = np.full((320, 480, 3), (30, 32, 36), dtype=np.uint8)
        cv2.circle(glare_img, (240, 160), 40, (0, 235, 245), -1)
        cv2.circle(glare_img, (265, 145), 14, (240, 245, 250), -1)
        glare_dets = self.detector.detect(glare_img, timestamp_seconds=5.85)
        self.assertEqual(len(glare_dets), 1)
        self.assertAlmostEqual(glare_dets[0].center_x, 240.0, delta=4.0)
        self.assertAlmostEqual(glare_dets[0].center_y, 160.0, delta=4.0)

        # Slightly motion-blurred yellow ball (1.4x horizontal stretch)
        blur_img = np.full((320, 480, 3), (30, 32, 36), dtype=np.uint8)
        cv2.ellipse(blur_img, (240, 160), (48, 34), 0, 0, 360, (0, 235, 245), -1)
        blur_dets = self.detector.detect(blur_img, timestamp_seconds=5.9)
        self.assertEqual(len(blur_dets), 1)

        # Small distant yellow ball (r=10 px)
        small_img = np.full((320, 480, 3), (30, 32, 36), dtype=np.uint8)
        cv2.circle(small_img, (120, 100), 10, (0, 240, 250), -1)
        small_dets = self.detector.detect(small_img, timestamp_seconds=5.95)
        self.assertEqual(len(small_dets), 1)

    def test_empty_or_malformed_images_are_handled_safely(self) -> None:
        cases = (
            np.empty((0, 0, 3), dtype=np.uint8),
            np.zeros((20, 20), dtype=np.uint8),
            np.zeros((20, 20, 4), dtype=np.uint8),
            np.zeros((20, 20, 3), dtype=np.float32),
            None,
        )
        for image in cases:
            with self.subTest(image=image):
                self.assertEqual(
                    self.detector.detect(image, timestamp_seconds=6.0),
                    [],
                )

    def test_visualization_draws_candidates_and_count(self) -> None:
        source = self.yellow_image()
        detections = self.detector.detect(source, timestamp_seconds=7.0)
        output = draw_detections(source, detections)
        self.assertEqual(output.shape, source.shape)
        self.assertFalse(np.array_equal(output, source))


class VisionDependencyTests(unittest.TestCase):
    def test_vision_dependencies_are_available_or_reported_by_manifest(self) -> None:
        requirements_path = ROOT / "backend" / "requirements.txt"
        requirements = requirements_path.read_text(encoding="utf-8").lower()

        if cv2 is not None and np is not None:
            self.assertIsNotNone(cv2.__version__)
            self.assertIsNotNone(np.__version__)
            self.assertIn("opencv-python", requirements)
            self.assertIn("numpy", requirements)
        else:
            self.assertTrue(missing_dependencies)
            for dependency in missing_dependencies:
                if dependency == "OpenCV":
                    self.assertIn("opencv-python", requirements)
                if dependency == "NumPy":
                    self.assertIn("numpy", requirements)


if __name__ == "__main__":
    unittest.main()
