"""Pixel-level fracture measurements, severity heuristics, and segmentation metrics."""

from __future__ import annotations

import cv2
import numpy as np


def fracture_measurements(
    mask: np.ndarray,
    pixels_per_mm: float | None = None,
) -> dict[str, float | int | None]:
    """Measure a binary fracture mask; physical units require a calibration scale."""
    binary = np.asarray(mask, dtype=bool)
    if binary.ndim != 2 or not binary.size:
        raise ValueError("Fracture mask must be a non-empty 2-D array.")
    if pixels_per_mm is not None and pixels_per_mm <= 0:
        raise ValueError("pixels_per_mm must be positive.")

    height, width = binary.shape
    area_px = int(np.count_nonzero(binary))
    distance = cv2.distanceTransform(binary.astype(np.uint8), cv2.DIST_L2, 5)
    skeleton = _skeletonize(binary)
    skeleton_distances = distance[skeleton]
    length_px = int(np.count_nonzero(skeleton))
    mean_width_px = float(2 * skeleton_distances.mean()) if length_px else 0.0
    max_width_px = float(2 * skeleton_distances.max()) if length_px else 0.0
    component_count, _, stats, _ = cv2.connectedComponentsWithStats(
        binary.astype(np.uint8), connectivity=8
    )
    component_areas = stats[1:component_count, cv2.CC_STAT_AREA]

    result: dict[str, float | int | None] = {
        "area_px": area_px,
        "area_percent": 100.0 * area_px / binary.size,
        "length_px_approx": length_px,
        "mean_width_px": mean_width_px,
        "max_width_px": max_width_px,
        "component_count": int(component_count - 1),
        "largest_component_area_px": int(component_areas.max()) if component_areas.size else 0,
        "image_area_px": int(height * width),
        "pixels_per_mm": pixels_per_mm,
        "length_mm_approx": length_px / pixels_per_mm if pixels_per_mm else None,
        "mean_width_mm": mean_width_px / pixels_per_mm if pixels_per_mm else None,
        "max_width_mm": max_width_px / pixels_per_mm if pixels_per_mm else None,
        "area_mm2": area_px / (pixels_per_mm ** 2) if pixels_per_mm else None,
    }
    return result


def _skeletonize(binary: np.ndarray) -> np.ndarray:
    """Return a one-pixel morphological skeleton using OpenCV operations."""
    work = binary.astype(np.uint8) * 255
    skeleton = np.zeros_like(work)
    kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))

    while cv2.countNonZero(work):
        eroded = cv2.erode(work, kernel)
        opened = cv2.dilate(eroded, kernel)
        skeleton = cv2.bitwise_or(skeleton, cv2.subtract(work, opened))
        work = eroded

    return skeleton > 0


def classify_severity(
    measurements: dict[str, float | int | None],
    low_area_percent: float = 1.0,
    high_area_percent: float = 5.0,
    medium_width_px: float = 3.0,
    high_width_px: float = 8.0,
) -> str:
    """Apply configurable screening thresholds; this is not an engineering rating."""
    if not 0 <= low_area_percent < high_area_percent <= 100:
        raise ValueError("Area thresholds must satisfy 0 <= low < high <= 100.")
    if not 0 <= medium_width_px < high_width_px:
        raise ValueError("Width thresholds must satisfy 0 <= medium < high.")

    area = float(measurements["area_percent"])
    width = float(measurements["max_width_px"])
    if area >= high_area_percent or width >= high_width_px:
        return "High"
    if area >= low_area_percent or width >= medium_width_px:
        return "Medium"
    return "Low"


def segmentation_metrics(
    ground_truth: np.ndarray,
    prediction: np.ndarray,
) -> dict[str, float]:
    """Calculate global binary pixel accuracy, precision, recall, F1, and IoU."""
    truth = np.asarray(ground_truth, dtype=bool)
    predicted = np.asarray(prediction, dtype=bool)
    if truth.shape != predicted.shape or not truth.size:
        raise ValueError("Ground truth and prediction must have the same non-empty shape.")

    true_positive = int(np.count_nonzero(truth & predicted))
    false_positive = int(np.count_nonzero(~truth & predicted))
    false_negative = int(np.count_nonzero(truth & ~predicted))
    true_negative = int(np.count_nonzero(~truth & ~predicted))
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    union = true_positive + false_positive + false_negative

    return {
        "accuracy": (true_positive + true_negative) / truth.size,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "iou": true_positive / union if union else 1.0,
    }
