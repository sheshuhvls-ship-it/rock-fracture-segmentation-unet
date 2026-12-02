import unittest
import tempfile
from pathlib import Path

import numpy as np

from fracture_inference import KerasUNetPredictor
from keras_unet import build_unet


class KerasUNetTests(unittest.TestCase):
    def test_unet_output_shape_and_probability_range(self):
        model = build_unet(image_size=32, base_filters=4)
        prediction = model(np.zeros((1, 32, 32, 3), dtype=np.float32), training=False).numpy()

        self.assertEqual(prediction.shape, (1, 32, 32, 1))
        self.assertGreaterEqual(float(prediction.min()), 0)
        self.assertLessEqual(float(prediction.max()), 1)

    def test_invalid_image_dimensions_are_rejected(self):
        with self.assertRaises(ValueError):
            build_unet(image_size=30, base_filters=4)

    def test_saved_model_loads_for_uploaded_image_prediction(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            model_path = Path(temporary_directory) / "smoke_test.h5"
            build_unet(image_size=32, base_filters=4).save(model_path)
            predictor = KerasUNetPredictor(model_path)
            probabilities, mask = predictor.predict(np.zeros((40, 50, 3), dtype=np.uint8))

        self.assertEqual(probabilities.shape, (32, 32))
        self.assertEqual(mask.shape, (32, 32))
        self.assertTrue(np.isfinite(probabilities).all())


if __name__ == "__main__":
    unittest.main()
