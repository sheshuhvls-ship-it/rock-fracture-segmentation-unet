import unittest

import numpy as np

from fracture_analysis import classify_severity, fracture_measurements, segmentation_metrics


class FractureAnalysisTests(unittest.TestCase):
    def test_measurements_and_severity(self):
        mask = np.zeros((20, 20), dtype=bool)
        mask[10, 4:14] = True
        measurements = fracture_measurements(mask, pixels_per_mm=2)

        self.assertEqual(measurements["area_px"], 10)
        self.assertAlmostEqual(measurements["area_percent"], 2.5)
        self.assertEqual(measurements["length_px_approx"], 10)
        self.assertAlmostEqual(measurements["length_mm_approx"], 5)
        self.assertEqual(measurements["component_count"], 1)
        self.assertEqual(classify_severity(measurements), "Medium")

    def test_empty_mask_is_low_and_metrics_zero_division_is_defined(self):
        empty = np.zeros((8, 8), dtype=bool)
        measurements = fracture_measurements(empty)
        self.assertEqual(classify_severity(measurements), "Low")
        self.assertEqual(
            segmentation_metrics(empty, empty),
            {"accuracy": 1.0, "precision": 0.0, "recall": 0.0, "f1": 0.0, "iou": 1.0},
        )

    def test_binary_segmentation_metrics(self):
        truth = np.array([[1, 1], [0, 0]], dtype=bool)
        prediction = np.array([[1, 0], [1, 0]], dtype=bool)
        metrics = segmentation_metrics(truth, prediction)

        self.assertAlmostEqual(metrics["accuracy"], 0.5)
        self.assertAlmostEqual(metrics["precision"], 0.5)
        self.assertAlmostEqual(metrics["recall"], 0.5)
        self.assertAlmostEqual(metrics["f1"], 0.5)
        self.assertAlmostEqual(metrics["iou"], 1 / 3)

    def test_invalid_shapes_and_thresholds_raise(self):
        with self.assertRaises(ValueError):
            fracture_measurements(np.zeros((2, 2, 1)))
        with self.assertRaises(ValueError):
            segmentation_metrics(np.zeros((2, 2)), np.zeros((3, 3)))
        with self.assertRaises(ValueError):
            classify_severity(
                {"area_percent": 1, "max_width_px": 1},
                low_area_percent=5,
                high_area_percent=1,
            )


if __name__ == "__main__":
    unittest.main()
