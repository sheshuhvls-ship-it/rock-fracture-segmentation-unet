"""Evaluate the trained Keras U-Net on a held-out paired image/mask dataset."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from fracture_dataset import find_image_mask_pairs
from fracture_inference import KerasUNetPredictor


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("models/rock_fracture_unet.h5"))
    parser.add_argument("--image-dir", type=Path, required=True)
    parser.add_argument("--mask-dir", type=Path, required=True)
    args = parser.parse_args()

    pairs = find_image_mask_pairs(args.image_dir, args.mask_dir, min_pairs=1)
    predictor = KerasUNetPredictor(args.model)
    total_tp = total_fp = total_fn = total_tn = 0
    for index, (image_path, mask_path) in enumerate(pairs, start=1):
        image_bgr = cv2.imread(image_path, cv2.IMREAD_COLOR)
        mask_gray = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if image_bgr is None or mask_gray is None:
            raise ValueError(f"Could not decode image/mask pair: {image_path}")
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        probability, _ = predictor.predict(image_rgb)
        target = cv2.resize(
            mask_gray,
            (probability.shape[1], probability.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        )
        target = target > (0 if int(target.max()) <= 1 else 127)
        predicted = probability >= 0.5
        if target.shape != predicted.shape:
            raise ValueError(f"Prediction/mask shape mismatch for {image_path}")

        total_tp += int(np.count_nonzero(target & predicted))
        total_fp += int(np.count_nonzero(~target & predicted))
        total_fn += int(np.count_nonzero(target & ~predicted))
        total_tn += int(np.count_nonzero(~target & ~predicted))
        print(f"\rEvaluated {index}/{len(pairs)} images", end="", flush=True)

    count = total_tp + total_fp + total_fn + total_tn
    precision = total_tp / (total_tp + total_fp) if total_tp + total_fp else 0.0
    recall = total_tp / (total_tp + total_fn) if total_tp + total_fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    union = total_tp + total_fp + total_fn
    results = {
        "accuracy": (total_tp + total_tn) / count if count else 0.0,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "iou": total_tp / union if union else 1.0,
    }
    print()
    for name, value in results.items():
        print(f"{name.capitalize()}: {value:.6f}")


if __name__ == "__main__":
    main()
