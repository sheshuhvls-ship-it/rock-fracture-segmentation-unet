"""Streamlit interface for rock-fracture segmentation and reporting."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import streamlit as st

from fracture_analysis import classify_severity, fracture_measurements, segmentation_metrics
from fracture_report import create_analysis_pdf
from fracture_inference import (
    KerasUNetPredictor,
    LegacyCheckpointPredictor,
    ExperimentalCheckpointPredictor,
)

ROOT = Path(__file__).resolve().parent

KERAS_MODEL = ROOT / "models" / "rock_fracture_unet.h5"
LEGACY_CHECKPOINT = ROOT / "logs" / "model3"

MODEL_OPTIONS = {
    "Balanced U-Net": {
        "kind": "experimental",
        "path": ROOT / "logs" / "experimental_model3" / "rock_fracture_unet_balanced-10",
        "threshold": 0.432,
    },
    "Dice Loss U-Net": {
        "kind": "experimental",
        "path": ROOT / "logs" / "experimental_dice_model3" / "rock_fracture_unet_dice-10",
        "threshold": 0.425,
    },
    "Stratified U-Net": {
        "kind": "experimental",
        "path": Path(r"C:\rock_unet_checkpoints\rock_fracture_unet_stratified-7"),
        "threshold": 0.400,
    },
    "Original U-Net": {
        "kind": "legacy",
        "path": LEGACY_CHECKPOINT,
        "threshold": None,
    },
    "Keras U-Net": {
        "kind": "keras",
        "path": KERAS_MODEL,
        "threshold": None,
    },
}


@st.cache_resource
def load_predictor(model_kind: str, model_path: str, threshold: float | None):
    if model_kind == "experimental":
        return ExperimentalCheckpointPredictor(model_path, threshold)
    if model_kind == "keras":
        return KerasUNetPredictor(model_path)
    return LegacyCheckpointPredictor(model_path)


def make_overlay(image_rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    overlay = image_rgb.astype(np.float32).copy()
    fracture_color = np.array([255, 35, 35], dtype=np.float32)
    overlay[mask] = 0.48 * overlay[mask] + 0.52 * fracture_color
    return np.clip(overlay, 0, 255).astype(np.uint8)


def evaluate_bundled_legacy_test(predictor, progress) -> dict[str, float]:
    images_path = ROOT / "x_test.npy"
    labels_path = ROOT / "y_test.npy"

    if not images_path.is_file() or not labels_path.is_file():
        raise FileNotFoundError("Bundled x_test.npy/y_test.npy are not available.")

    images = np.load(images_path, mmap_mode="r")
    labels = np.load(labels_path, mmap_mode="r")

    ground_truth = []
    predictions = []

    for index, image in enumerate(images):
        probability, mask = predictor.predict_preprocessed(image)
        ground_truth.append(labels[index, ..., 0] > 0)
        predictions.append(mask)
        progress.progress((index + 1) / len(images))

    return segmentation_metrics(np.stack(ground_truth), np.stack(predictions))


def main() -> None:
    st.set_page_config(page_title="Rock Fracture Analysis", layout="wide")
    st.title("Rock Fracture Detection and Segmentation")
    st.caption(
        "U-Net based rock-fracture detection, segmentation, image measurements "
        "and downloadable analysis reports."
    )

    available_models = {}

    for name, config in MODEL_OPTIONS.items():
        path = config["path"]
        if config["kind"] == "keras":
            exists = path.is_file()
        else:
            exists = Path(str(path) + ".index").is_file()

        if exists:
            available_models[name] = config

    if not available_models:
        st.error("No trained model checkpoints were found.")
        st.stop()

    with st.sidebar:
        st.header("Model selection")

        selected_model = st.selectbox(
            "Choose a trained U-Net model",
            list(available_models.keys()),
        )

        config = available_models[selected_model]
        model_kind = config["kind"]
        model_path = str(config["path"])
        threshold = config["threshold"]
        model_name = selected_model

        st.success(f"Selected: {selected_model}")

        if threshold is not None:
            st.caption(f"Prediction threshold: {threshold:.3f}")

        st.markdown("---")
        st.subheader("Measurement and screening settings")

        calibration = st.number_input(
            "Image scale (pixels per mm; 0 = unknown)",
            min_value=0.0,
            value=0.0,
            step=1.0,
            help="Enter a measured scale only when the image contains a reliable calibration reference.",
        )

        low_area = st.number_input(
            "Low-to-medium area threshold (%)",
            min_value=0.0,
            value=1.0,
        )

        high_area = st.number_input(
            "Medium-to-high area threshold (%)",
            min_value=0.01,
            value=5.0,
        )

        medium_width = st.number_input(
            "Medium width threshold (px)",
            min_value=0.0,
            value=3.0,
        )

        high_width = st.number_input(
            "High width threshold (px)",
            min_value=0.01,
            value=8.0,
        )

        st.caption("Severity thresholds are screening defaults, not engineering standards.")

    uploaded_file = st.file_uploader(
        "Upload a rock image",
        type=["png", "jpg", "jpeg", "bmp"],
        accept_multiple_files=False,
    )

    if uploaded_file is None:
        st.info("Upload a PNG, JPEG, or BMP image to begin.")

    else:
        try:
            original = np.asarray(
                Image.open(BytesIO(uploaded_file.getvalue())).convert("RGB")
            )

            if original.shape[0] * original.shape[1] > 30_000_000:
                raise ValueError("Image exceeds the 30-megapixel processing limit.")

            predictor = load_predictor(model_kind, model_path, threshold)

            with st.spinner(f"Running {selected_model} segmentation..."):
                probability, low_resolution_mask = predictor.predict(original)

            output_height, output_width = original.shape[:2]

            fracture_probability = cv2.resize(
                probability.astype(np.float32),
                (output_width, output_height),
                interpolation=cv2.INTER_LINEAR,
            )

            mask = cv2.resize(
                low_resolution_mask.astype(np.uint8),
                (output_width, output_height),
                interpolation=cv2.INTER_NEAREST,
            ).astype(bool)

            overlay = make_overlay(original, mask)

            measurements = fracture_measurements(
                mask,
                pixels_per_mm=calibration if calibration > 0 else None,
            )

            severity = classify_severity(
                measurements,
                low_area_percent=low_area,
                high_area_percent=high_area,
                medium_width_px=medium_width,
                high_width_px=high_width,
            )

            confidence_percent = float(
                np.mean(
                    np.maximum(
                        fracture_probability,
                        1 - fracture_probability,
                    )
                ) * 100
            )

            st.subheader("Segmentation results")
            st.caption(f"Model used: {selected_model}")

            figure, axes = plt.subplots(1, 3, figsize=(15, 5))

            axes[0].imshow(original)
            axes[0].set_title("Original image")

            axes[1].imshow(mask, cmap="gray")
            axes[1].set_title("Predicted fracture mask")

            axes[2].imshow(overlay)
            axes[2].set_title("Fracture overlay")

            for axis in axes:
                axis.axis("off")

            figure.tight_layout()
            st.pyplot(figure, clear_figure=True)
            plt.close(figure)

            st.subheader("Fracture analysis")

            st.warning(
                f"{severity} severity screening result. This configurable heuristic "
                "is not a professional geotechnical safety assessment."
            )

            columns = st.columns(4)

            columns[0].metric("Fracture area", f"{measurements['area_px']:,} px")
            columns[1].metric("Fractured region", f"{measurements['area_percent']:.4f}%")
            columns[2].metric(
                "Approx. skeleton length",
                f"{measurements['length_px_approx']:,} px",
            )
            columns[3].metric("Mean pixel confidence", f"{confidence_percent:.2f}%")

            width_columns = st.columns(3)

            width_columns[0].metric(
                "Mean width",
                f"{measurements['mean_width_px']:.2f} px",
            )
            width_columns[1].metric(
                "Maximum width",
                f"{measurements['max_width_px']:.2f} px",
            )
            width_columns[2].metric(
                "Connected regions",
                str(measurements["component_count"]),
            )

            if calibration > 0:
                st.caption(
                    f"Calibrated estimates: length {measurements['length_mm_approx']:.3f} mm; "
                    f"mean width {measurements['mean_width_mm']:.3f} mm; "
                    f"maximum width {measurements['max_width_mm']:.3f} mm; "
                    f"area {measurements['area_mm2']:.3f} mmÂ²."
                )

            st.caption(
                "Mean pixel confidence is the average maximum class probability, "
                "not a calibrated probability that the whole fracture map is correct."
            )

            pdf_bytes = create_analysis_pdf(
                original,
                mask,
                overlay,
                uploaded_file.name,
                measurements,
                severity,
                confidence_percent,
                model_name,
            )

            st.download_button(
                "Download analysis report (PDF)",
                data=pdf_bytes,
                file_name=f"{Path(uploaded_file.name).stem}_fracture_report.pdf",
                mime="application/pdf",
            )

        except Exception as error:
            st.error(f"Could not analyze the uploaded image: {error}")

    st.markdown("---")
    st.subheader("Model evaluation")

    st.write(
        "The original checkpoint can be evaluated using the bundled test arrays. "
        "Experimental model results are also available in the project evaluation scripts."
    )

    if model_kind == "legacy" and st.button(
        "Evaluate original checkpoint on bundled test set"
    ):
        try:
            predictor = load_predictor(model_kind, model_path, threshold)
            progress = st.progress(0.0)

            with st.spinner("Evaluating test images..."):
                results = evaluate_bundled_legacy_test(predictor, progress)

            cols = st.columns(5)

            for col, key in zip(
                cols,
                ("accuracy", "precision", "recall", "f1", "iou"),
            ):
                col.metric(key.upper(), f"{results[key]:.4f}")

            st.caption(
                "Metrics use fracture as the positive class and aggregate all test pixels."
            )

        except Exception as error:
            st.error(f"Evaluation failed: {error}")


if __name__ == "__main__":
    main()

