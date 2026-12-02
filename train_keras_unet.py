"""Train the expanded Keras U-Net on at least 2,500 paired labeled images."""

from __future__ import annotations

import argparse
from pathlib import Path

import tensorflow as tf

from fracture_dataset import find_image_mask_pairs, make_dataset, split_pairs
from keras_unet import build_unet


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=Path("dataset/train"))
    parser.add_argument("--validation-root", type=Path)
    parser.add_argument("--output", type=Path, default=Path("models/rock_fracture_unet.h5"))
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--base-filters", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--min-pairs", type=int, default=2500)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.batch_size < 1 or args.epochs < 1 or args.min_pairs < 2:
        raise ValueError("batch-size and epochs must be positive; min-pairs must be at least 2.")
    if not 0 < args.validation_fraction < 1:
        raise ValueError("validation-fraction must be between 0 and 1.")

    tf.keras.utils.set_random_seed(args.seed)
    for gpu in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(gpu, True)

    pairs = find_image_mask_pairs(
        args.dataset_root / "images",
        args.dataset_root / "masks",
        min_pairs=args.min_pairs,
    )
    if args.validation_root is None:
        train_pairs, validation_pairs = split_pairs(
            pairs,
            validation_fraction=args.validation_fraction,
            seed=args.seed,
        )
    else:
        train_pairs = pairs
        validation_pairs = find_image_mask_pairs(
            args.validation_root / "images",
            args.validation_root / "masks",
            min_pairs=1,
        )
        training_stems = {Path(image).stem.casefold() for image, _ in train_pairs}
        validation_stems = {Path(image).stem.casefold() for image, _ in validation_pairs}
        overlap = training_stems & validation_stems
        if overlap:
            raise ValueError(
                "Training and validation folders contain duplicate image filename stems: "
                + ", ".join(sorted(overlap)[:5])
            )
    train_data = make_dataset(
        train_pairs, args.image_size, args.batch_size, training=True, seed=args.seed
    )
    validation_data = make_dataset(
        validation_pairs, args.image_size, args.batch_size, training=False, seed=args.seed
    )

    model = build_unet(args.image_size, args.base_filters)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(args.output),
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=8,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-7,
        ),
        tf.keras.callbacks.CSVLogger(str(args.output.with_suffix(".history.csv"))),
    ]
    model.fit(
        train_data,
        validation_data=validation_data,
        epochs=args.epochs,
        callbacks=callbacks,
    )
    model.save(args.output)
    print(f"Saved trained U-Net to {args.output}")
    print(
        f"Unique pairs: {len(pairs)}; training: {len(train_pairs)}; "
        f"validation: {len(validation_pairs)}"
    )


if __name__ == "__main__":
    main()
