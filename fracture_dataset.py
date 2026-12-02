"""Paired image/mask discovery and streaming TensorFlow input pipeline."""

from __future__ import annotations

from pathlib import Path
import random

import tensorflow as tf


SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp"}


def find_image_mask_pairs(
    image_dir: str | Path,
    mask_dir: str | Path,
    min_pairs: int = 2500,
) -> list[tuple[str, str]]:
    """Match images and binary masks by filename stem and enforce dataset size."""
    image_root = Path(image_dir)
    mask_root = Path(mask_dir)
    if min_pairs < 1:
        raise ValueError("min_pairs must be at least 1.")
    if not image_root.is_dir() or not mask_root.is_dir():
        raise FileNotFoundError(f"Image and mask folders must exist: {image_root}, {mask_root}")

    masks_by_stem: dict[str, list[Path]] = {}
    for path in mask_root.iterdir():
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            masks_by_stem.setdefault(path.stem.casefold(), []).append(path)

    pairs: list[tuple[str, str]] = []
    missing_masks: list[str] = []
    image_stems: set[str] = set()
    duplicate_images: list[str] = []
    for image_path in sorted(image_root.iterdir()):
        if not image_path.is_file() or image_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        image_stem = image_path.stem.casefold()
        if image_stem in image_stems:
            duplicate_images.append(image_path.name)
            continue
        image_stems.add(image_stem)
        matching_masks = masks_by_stem.get(image_path.stem.casefold(), [])
        if len(matching_masks) != 1:
            missing_masks.append(image_path.name)
            continue
        pairs.append((str(image_path), str(matching_masks[0])))

    if duplicate_images:
        sample = ", ".join(duplicate_images[:5])
        raise ValueError(
            f"{len(duplicate_images)} duplicate image filename stem(s) were found "
            f"(examples: {sample}); each training pair must be unique."
        )
    if missing_masks:
        sample = ", ".join(missing_masks[:5])
        raise ValueError(
            f"{len(missing_masks)} image(s) do not have exactly one matching mask "
            f"with the same filename stem (examples: {sample})."
        )
    if len(pairs) < min_pairs:
        raise ValueError(
            f"Found {len(pairs)} unique image/mask pairs; at least {min_pairs} are required. "
            "The bundled images are test data and must not be used to meet this training requirement."
        )
    return pairs


def make_dataset(
    pairs: list[tuple[str, str]],
    image_size: int,
    batch_size: int,
    training: bool,
    seed: int,
) -> tf.data.Dataset:
    """Decode and resize paired data lazily so all images need not fit in RAM."""
    image_paths, mask_paths = zip(*pairs)
    dataset = tf.data.Dataset.from_tensor_slices((list(image_paths), list(mask_paths)))
    if training:
        dataset = dataset.shuffle(len(pairs), seed=seed, reshuffle_each_iteration=True)

    def decode(image_path: tf.Tensor, mask_path: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        image_bytes = tf.io.read_file(image_path)
        image = tf.io.decode_image(image_bytes, channels=3, expand_animations=False)
        image.set_shape([None, None, 3])
        image = tf.image.resize(image, [image_size, image_size], method="bilinear")
        image = tf.cast(image, tf.float32) / 255.0

        mask_bytes = tf.io.read_file(mask_path)
        mask = tf.io.decode_image(mask_bytes, channels=1, expand_animations=False)
        mask.set_shape([None, None, 1])
        mask = tf.image.resize(mask, [image_size, image_size], method="nearest")
        mask = tf.cond(
            tf.reduce_max(mask) <= 1,
            lambda: tf.cast(mask > 0, tf.float32),
            lambda: tf.cast(mask > 127, tf.float32),
        )

        if training:
            joined = tf.concat([image, mask], axis=-1)
            joined = tf.image.random_flip_left_right(joined, seed=seed)
            joined = tf.image.random_flip_up_down(joined, seed=seed + 1)
            image, mask = joined[..., :3], joined[..., 3:]
            image = tf.image.random_brightness(image, max_delta=0.08, seed=seed + 2)
            image = tf.clip_by_value(image, 0.0, 1.0)
        return image, mask

    dataset = dataset.map(decode, num_parallel_calls=tf.data.AUTOTUNE)
    dataset = dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return dataset


def split_pairs(
    pairs: list[tuple[str, str]],
    validation_fraction: float = 0.2,
    seed: int = 42,
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1.")
    shuffled = list(pairs)
    random.Random(seed).shuffle(shuffled)
    validation_count = max(1, round(len(shuffled) * validation_fraction))
    if validation_count >= len(shuffled):
        raise ValueError("At least two image/mask pairs are required for a train/validation split.")
    return shuffled[validation_count:], shuffled[:validation_count]
