"""Inference adapters for the original checkpoint and newly trained Keras U-Net."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import cv2
import numpy as np


LEGACY_IMAGE_SIZE = 1024
LEGACY_RAW_SIZE = 1100


def preprocess_legacy_image(image_rgb: np.ndarray) -> np.ndarray:
    """Apply the original CLAHE and 1024-pixel center-crop preprocessing."""
    image = np.asarray(image_rgb)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected an RGB image with three channels.")
    bgr = cv2.cvtColor(image.astype(np.uint8), cv2.COLOR_RGB2BGR)
    bgr = cv2.resize(bgr, (LEGACY_RAW_SIZE, LEGACY_RAW_SIZE), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hsv_channels = list(cv2.split(hsv))
    clahe = cv2.createCLAHE(clipLimit=1.0, tileGridSize=(20, 20))
    hsv_channels[2] = clahe.apply(hsv_channels[2])
    enhanced = cv2.cvtColor(cv2.merge(hsv_channels), cv2.COLOR_HSV2BGR)
    enhanced_rgb = cv2.cvtColor(enhanced, cv2.COLOR_BGR2RGB)
    edge = (LEGACY_RAW_SIZE - LEGACY_IMAGE_SIZE) // 2
    return enhanced_rgb[edge:-edge, edge:-edge]


class LegacyCheckpointPredictor:
    """Run the included network_type=3, first_filter=64 TensorFlow checkpoint."""
    def __init__(self, checkpoint_path: str | Path = "logs/model3") -> None:
        import tensorflow.compat.v1 as tf

        tf.disable_eager_execution()
        from network import Net

        checkpoint = Path(checkpoint_path)
        if not Path(str(checkpoint) + ".index").is_file():
            raise FileNotFoundError(f"TensorFlow checkpoint not found: {checkpoint}")

        self.net = Net(
            network_type=3,
            size=LEGACY_IMAGE_SIZE,
            firstfilter=64,
            class_weights=[0.7, 0.3],
            norm_kwargs={"norm_type": "batch_norm"},
        )
        self.saver = tf.train.Saver()
        config = tf.ConfigProto()
        config.gpu_options.allow_growth = True
        self.session = tf.Session(config=config)
        self.session.run(tf.global_variables_initializer())
        self.saver.restore(self.session, str(checkpoint))

    def predict(self, image_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        processed = preprocess_legacy_image(image_rgb)
        return self.predict_preprocessed(processed)

    def predict_preprocessed(self, image_rgb_1024: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if image_rgb_1024.shape != (LEGACY_IMAGE_SIZE, LEGACY_IMAGE_SIZE, 3):
            raise ValueError("Legacy checkpoint input must have shape (1024, 1024, 3).")
        probabilities = self.session.run(
            self.net.result,
            feed_dict={
                self.net.inputs: image_rgb_1024[np.newaxis].astype(np.float32),
                self.net.keep_prob: 1.0,
                self.net.is_training: False,
            },
        )[0]
        return probabilities[..., 0], np.argmax(probabilities, axis=-1) == 0

    def close(self) -> None:
        self.session.close()


class KerasUNetPredictor:
    """Run a trained Keras U-Net on RGB images using its saved input dimensions."""

    def __init__(self, model_path: str | Path) -> None:
        import tensorflow as tf

        from keras_unet import binary_crossentropy_dice_loss, binary_iou, dice_coefficient

        self.model = tf.keras.models.load_model(
            model_path,
            custom_objects={
                "binary_crossentropy_dice_loss": binary_crossentropy_dice_loss,
                "binary_iou": binary_iou,
                "dice_coefficient": dice_coefficient,
            },
            compile=False,
        )
        self.image_size = int(self.model.input_shape[1])

    def predict(self, image_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        image = np.asarray(image_rgb)
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("Expected an RGB image with three channels.")
        resized = cv2.resize(
            image.astype(np.uint8),
            (self.image_size, self.image_size),
            interpolation=cv2.INTER_AREA,
        )
        batch = resized.astype(np.float32)[np.newaxis] / 255.0
        probability = self.model.predict(batch, verbose=0)[0, ..., 0]
        return probability, probability >= 0.5

class ExperimentalCheckpointPredictor:
    """Run a 224x224 experimental TensorFlow U-Net on a full rock image."""

    def __init__(self, checkpoint_path: str | Path, threshold: float = 0.432):
        import tensorflow.compat.v1 as tf
        from network import Net

        tf.disable_eager_execution()
        tf.reset_default_graph()

        self.threshold = float(threshold)
        checkpoint = Path(checkpoint_path)

        if not Path(str(checkpoint) + ".index").is_file():
            raise FileNotFoundError(f"Experimental checkpoint not found: {checkpoint}")

        self.net = Net(
            network_type=3,
            size=224,
            firstfilter=16,
            channels=3,
            n_class=2,
            class_weights=[1.0, 1.0],
            norm_kwargs={"norm_type": "batch_norm"},
        )

        self.probabilities_tensor = tf.nn.softmax(self.net.logits, axis=-1)
        self.saver = tf.train.Saver()
        config = tf.ConfigProto()
        config.gpu_options.allow_growth = True
        self.session = tf.Session(config=config)
        self.session.run(tf.global_variables_initializer())
        self.saver.restore(self.session, str(checkpoint))

    def predict(self, image_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        image = preprocess_legacy_image(image_rgb)
        height, width = image.shape[:2]

        patch_size = 224
        pad_h = (patch_size - height % patch_size) % patch_size
        pad_w = (patch_size - width % patch_size) % patch_size

        padded = np.pad(
            image,
            ((0, pad_h), (0, pad_w), (0, 0)),
            mode="reflect",
        )

        patches = [
            padded[row:row + patch_size, col:col + patch_size]
            for row in range(0, padded.shape[0], patch_size)
            for col in range(0, padded.shape[1], patch_size)
        ]

        predictions = []
        for start in range(0, len(patches), 2):
            batch = np.asarray(patches[start:start + 2]).astype(np.float32)
            probs = self.session.run(
                self.probabilities_tensor,
                feed_dict={
                    self.net.inputs: batch,
                    self.net.keep_prob: 1.0,
                    self.net.is_training: False,
                },
            )
            predictions.extend(probs[..., 0])

        rows = padded.shape[0] // patch_size
        cols = padded.shape[1] // patch_size
        reconstructed = np.zeros(
            (rows * patch_size, cols * patch_size), dtype=np.float32
        )

        index = 0
        for row in range(rows):
            for col in range(cols):
                reconstructed[
                    row * patch_size:(row + 1) * patch_size,
                    col * patch_size:(col + 1) * patch_size,
                ] = predictions[index]
                index += 1

        probability = reconstructed[:height, :width]
        mask = probability >= self.threshold
        return probability, mask

    def close(self) -> None:
        self.session.close()
