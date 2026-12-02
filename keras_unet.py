"""Modern binary U-Net used by the optional expanded-dataset training workflow."""

from __future__ import annotations

import tensorflow as tf


def dice_coefficient(y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    intersection = tf.reduce_sum(y_true * y_pred)
    return (2.0 * intersection + 1.0) / (
        tf.reduce_sum(y_true) + tf.reduce_sum(y_pred) + 1.0
    )


def binary_crossentropy_dice_loss(y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
    bce = tf.keras.losses.binary_crossentropy(y_true, y_pred)
    return tf.reduce_mean(bce) + 1.0 - dice_coefficient(y_true, y_pred)


def binary_iou(y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
    truth = tf.cast(y_true >= 0.5, tf.float32)
    predicted = tf.cast(y_pred >= 0.5, tf.float32)
    intersection = tf.reduce_sum(truth * predicted)
    union = tf.reduce_sum(truth) + tf.reduce_sum(predicted) - intersection
    return tf.math.divide_no_nan(intersection, union)


def build_unet(
    image_size: int = 256,
    base_filters: int = 32,
) -> tf.keras.Model:
    """Build an encoder-decoder U-Net with skip connections and sigmoid output."""
    if image_size < 32 or image_size % 16:
        raise ValueError("image_size must be at least 32 and divisible by 16.")
    if base_filters < 4:
        raise ValueError("base_filters must be at least 4.")

    inputs = tf.keras.Input((image_size, image_size, 3), name="rock_rgb")

    def block(x: tf.Tensor, filters: int, name: str) -> tf.Tensor:
        x = tf.keras.layers.Conv2D(filters, 3, padding="same", use_bias=False, name=f"{name}_conv1")(x)
        x = tf.keras.layers.BatchNormalization(name=f"{name}_bn1")(x)
        x = tf.keras.layers.Activation("relu", name=f"{name}_relu1")(x)
        x = tf.keras.layers.Conv2D(filters, 3, padding="same", use_bias=False, name=f"{name}_conv2")(x)
        x = tf.keras.layers.BatchNormalization(name=f"{name}_bn2")(x)
        return tf.keras.layers.Activation("relu", name=f"{name}_relu2")(x)

    skips = []
    x = inputs
    for level in range(4):
        filters = base_filters * (2 ** level)
        x = block(x, filters, f"encoder_{level + 1}")
        skips.append(x)
        x = tf.keras.layers.MaxPooling2D(pool_size=2, name=f"pool_{level + 1}")(x)

    x = block(x, base_filters * 16, "bottleneck")
    for level in reversed(range(4)):
        filters = base_filters * (2 ** level)
        x = tf.keras.layers.Conv2DTranspose(
            filters, 2, strides=2, padding="same", name=f"decoder_{level + 1}_up"
        )(x)
        x = tf.keras.layers.Concatenate(name=f"decoder_{level + 1}_skip")([x, skips[level]])
        x = block(x, filters, f"decoder_{level + 1}")

    outputs = tf.keras.layers.Conv2D(1, 1, activation="sigmoid", name="fracture_probability")(x)
    model = tf.keras.Model(inputs, outputs, name="rock_fracture_unet")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss=binary_crossentropy_dice_loss,
        metrics=[
            tf.keras.metrics.BinaryAccuracy(name="pixel_accuracy", threshold=0.5),
            tf.keras.metrics.Precision(name="precision", thresholds=0.5),
            tf.keras.metrics.Recall(name="recall", thresholds=0.5),
            binary_iou,
        ],
    )
    return model
