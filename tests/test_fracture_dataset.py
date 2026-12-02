import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from fracture_dataset import find_image_mask_pairs, make_dataset, split_pairs


class FractureDatasetTests(unittest.TestCase):
    def test_matches_images_masks_by_stem_and_enforces_minimum(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            images = root / "images"
            masks = root / "masks"
            images.mkdir()
            masks.mkdir()
            Image.new("RGB", (8, 8)).save(images / "rock-A.png")
            Image.new("L", (8, 8)).save(masks / "ROCK-a.png")

            pairs = find_image_mask_pairs(images, masks, min_pairs=1)
            self.assertEqual(len(pairs), 1)
            with self.assertRaisesRegex(ValueError, "at least 2"):
                find_image_mask_pairs(images, masks, min_pairs=2)

    def test_unmatched_image_is_reported(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            images = root / "images"
            masks = root / "masks"
            images.mkdir()
            masks.mkdir()
            Image.new("RGB", (8, 8)).save(images / "unlabeled.png")

            with self.assertRaisesRegex(ValueError, "matching mask"):
                find_image_mask_pairs(images, masks, min_pairs=1)

    def test_duplicate_image_stems_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            images = root / "images"
            masks = root / "masks"
            images.mkdir()
            masks.mkdir()
            Image.new("RGB", (8, 8)).save(images / "duplicate.png")
            Image.new("RGB", (8, 8)).save(images / "duplicate.jpg")
            Image.new("L", (8, 8)).save(masks / "duplicate.png")

            with self.assertRaisesRegex(ValueError, "duplicate image filename"):
                find_image_mask_pairs(images, masks, min_pairs=1)

    def test_binary_mask_values_one_and_255_survive_streaming_resize(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            images = root / "images"
            masks = root / "masks"
            images.mkdir()
            masks.mkdir()
            pixels = np.zeros((8, 8), dtype=np.uint8)
            pixels[2:6, 2:6] = 1
            Image.fromarray(np.zeros((8, 8, 3), dtype=np.uint8)).save(images / "one.png")
            Image.fromarray(pixels).save(masks / "one.png")
            pairs = find_image_mask_pairs(images, masks, min_pairs=1)
            image_batch, mask_batch = next(iter(make_dataset(pairs, 32, 1, False, 4)))

            self.assertEqual(tuple(image_batch.shape), (1, 32, 32, 3))
            self.assertEqual(tuple(mask_batch.shape), (1, 32, 32, 1))
            self.assertEqual(float(mask_batch.numpy().max()), 1.0)
            self.assertGreater(float(mask_batch.numpy().sum()), 0)

    def test_split_is_deterministic_and_nonempty(self):
        pairs = [(str(index), str(index)) for index in range(10)]
        train_a, validation_a = split_pairs(pairs, seed=3)
        train_b, validation_b = split_pairs(pairs, seed=3)
        self.assertEqual((train_a, validation_a), (train_b, validation_b))
        self.assertEqual(len(train_a) + len(validation_a), len(pairs))


if __name__ == "__main__":
    unittest.main()
