# Rock Fracture Detection and Segmentation Using U-Net and Deep Learning

## Abstract

This project focuses on rock fracture detection and segmentation using U-Net and deep learning techniques. It extends an existing TensorFlow-based rock fracture segmentation system with experimental model training, image analysis, and an interactive Streamlit application.

Three experimental U-Net models were trained and evaluated: Balanced U-Net, Dice Loss U-Net, and Stratified U-Net. Their performance was measured using Precision, Recall, F1-score, and Intersection over Union (IoU). The Balanced U-Net achieved the highest experimental validation F1-score of 0.2739, while the Dice Loss U-Net achieved the highest test recall of 0.5716.

The application allows users to upload rock images, select a segmentation model, generate fracture masks and overlays, calculate approximate fracture measurements, and generate PDF reports. The project also retains the original model checkpoint and provides an optional Keras U-Net training pipeline for future use with a larger labeled dataset.

The current experimental dataset contains 2,048 training patches, 48 validation patches, and four test images. Since the test annotations are limited, further training and evaluation using a larger, independently labeled dataset are required to improve model reliability.

## 1. Introduction

Fractures influence rock-mass strength, permeability, and stability. Manual
inspection of images can be time-consuming and subjective. Semantic
segmentation offers a way to label likely fracture pixels consistently, while
image processing can derive approximate geometric measurements from the mask.
The software is a research and educational screening tool; it does not replace
field measurements, a calibrated imaging setup, or engineering assessment.

## 2. Existing Project Analysis

The original project implements rock fracture segmentation using a TensorFlow-based deep learning architecture. Its network definitions are available in `network.py` and `utils.py`, while `main.py` restores the original model checkpoint for inference.

The original implementation uses U-Net-style encoder and decoder connections with atrous spatial pyramid pooling. The `datamaker.py` script prepares image data for model processing.

This project extends the original implementation with three experimental U-Net models:

1. **Balanced U-Net:** Trained using balanced fracture and background patches.
2. **Dice Loss U-Net:** Trained using Dice-based loss to address class imbalance.
3. **Stratified U-Net:** Trained using different fracture-size categories.

The original model checkpoint is retained separately from the experimental checkpoints because their network configurations and weights are different.

The `fracture_inference.py` module supports model inference, while `streamlit_app.py` provides an interactive interface for selecting available models, uploading rock images, viewing predicted fracture masks, and analyzing fracture measurements.

An additional Keras U-Net training pipeline is also included for future experiments with a larger, independently labeled dataset.

## 3. Objectives and implemented scope

1. Accept an uploaded image and perform segmentation using a trained model.
2. Display original, predicted binary mask, and an overlay comparison.
3. Measure fracture pixel area, approximate skeleton length, mean/max width,
   connected components, and percentage of the image covered by fractures.
4. Optionally convert pixel measurements to millimetres using a user-supplied
   pixels-per-millimetre scale.
5. Apply transparent, configurable Low/Medium/High screening thresholds.
6. Report the mean maximum per-pixel class probability as a confidence
   indicator, explicitly distinguishing it from calibrated confidence.
7. Generate a downloadable PDF with images, measurements, model, severity,
   and limitations.
8. Train a separate U-Net from at least 2,500 unique image/mask pairs.
9. Report binary pixel Accuracy, Precision, Recall, F1, and IoU on labeled
   evaluation data.

## 4. System design

### 4.1 Legacy inference

The original model 3 graph is restored using TensorFlow's v1 compatibility
interface. Uploaded RGB images follow the legacy preprocessing convention:
resize to 1100 x 1100, apply CLAHE to the value channel in HSV, and center-crop
to 1024 x 1024. This preserves the input dimensions and contrast-processing
expected by the original network.

### 4.2 Expanded Keras U-Net

`keras_unet.py` defines a conventional four-level encoder/decoder U-Net. Each
level uses two convolution, batch-normalization, and ReLU operations.
Max-pooling reduces spatial size; transposed convolutions upsample decoder
features; concatenated skip connections retain fine spatial information. A
one-channel sigmoid output represents per-pixel fracture probability.

The model is optimized with Adam and a combined binary-cross-entropy plus Dice
loss. Training performs paired geometric flips online and uses validation loss
for best-checkpoint selection, early stopping, and learning-rate reduction.
`fracture_dataset.py` decodes files lazily, so the complete dataset need not be
loaded into host memory at once.

Training requires unique paired files under `dataset/train/images` and
`dataset/train/masks`, matched by filename stem. The default minimum is 2,500
pairs. The supplied repository contains 23 test examples, so these must not be
reused as training data. The pipeline does not manufacture or download data.
Where images are crops from the same source, validation should be grouped by
source image or specimen to avoid leakage; the optional independent `val/`
directory supports that setup.

### 4.3 Fracture measurements

Given a binary mask \(M\) with image height \(H\) and width \(W\):

- Area in pixels is the number of foreground pixels, \(\sum M\).
- Fractured area percentage is \(100 \sum M / (H W)\).
- Approximate length is the pixel count in a one-pixel morphological skeleton.
- Distance transform values at skeleton pixels estimate local half-width;
  twice their mean and maximum estimate average and maximum crack widths.
- Connected components count separate 8-connected fracture regions.

These are image-space approximations. A user-provided scale \(s\) in
pixels/mm gives \(L_{mm}=L_{px}/s\), \(w_{mm}=w_{px}/s\), and
\(A_{mm^2}=A_{px}/s^2\). Perspective, image distortion, surface roughness,
segmentation errors, and skeleton discretization affect the estimates.

### 4.4 Severity and confidence

The application exposes the area percentage thresholds and width thresholds
used by its rule-based severity screen. High is reported when either high
threshold is reached; Medium when either medium threshold is reached; otherwise
Low. Defaults (1%/5% area and 3/8 pixels width) are software defaults, not
validated geotechnical standards. Users should calibrate them with domain
experts and labeled specimens before interpreting results.

The displayed confidence score is the image-wide mean of each pixel's maximum
class probability. It summarizes model output but is not statistically
calibrated confidence and does not guarantee correctness.

### 4.5 Evaluation

Fracture is treated as the positive class. With true positives \(TP\), false
positives \(FP\), false negatives \(FN\), and true negatives \(TN\):

- Accuracy = \((TP+TN)/(TP+FP+FN+TN)\)
- Precision = \(TP/(TP+FP)\)
- Recall = \(TP/(TP+FN)\)
- F1 = \(2 \cdot Precision \cdot Recall/(Precision+Recall)\)
- IoU = \(TP/(TP+FP+FN)\)

Undefined precision/recall/F1 denominators are reported as zero. IoU is one
when both the ground truth and prediction contain no positive pixels. The
Streamlit evaluation button calculates these metrics over all pixels in the
bundled legacy test set. `evaluate_model.py` evaluates the Keras model on a
separate paired test directory.

## 5. Project structure

```text
Rock-fracture-segmentation-with-Tensorflow-master/
├── images/                      # Existing labeled sample/test images
├── logs/                        # Existing legacy checkpoints (model1-model6)
├── result_fig/                  # Existing visualizations and preview output
├── tests/
│   ├── test_fracture_analysis.py
│   ├── test_fracture_dataset.py
│   ├── test_fracture_report.py
│   └── test_keras_unet.py
├── datamaker.py                 # Existing legacy data preparation
├── evaluate_model.py            # Keras held-out-set metrics
├── fracture_analysis.py         # Measurements, severity, metrics
├── fracture_dataset.py          # Paired dataset validation and tf.data pipeline
├── fracture_inference.py        # Legacy and Keras inference adapters
├── fracture_report.py           # PDF report generation
├── keras_unet.py                # Optional modern Keras U-Net
├── main.py                      # Existing checkpoint evaluation and preview
├── network.py / utils.py        # Existing model implementation (retained)
├── requirements.txt
├── streamlit_app.py             # Interactive upload, analysis and evaluation
└── train_keras_unet.py          # 2,500-pair U-Net training entry point
```

Training and evaluation data are user-provided and are not included:

```text
dataset/
├── train/
│   ├── images/
│   └── masks/
├── val/                         # Optional independent validation set
│   ├── images/
│   └── masks/
└── test/                        # Held-out evaluation pairs
    ├── images/
    └── masks/
```

## 6. Installation and execution on Windows 11

TensorFlow 2.10.1 is used to retain compatibility with the legacy checkpoint
and native Windows support. Use 64-bit Python 3.10 in VS Code:

```powershell
py -3.10 -m venv .venv-app
.\.venv-app\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Start the application:

```powershell
streamlit run streamlit_app.py
```

Train the expanded model after placing the labeled pairs:

```powershell
python train_keras_unet.py --dataset-root dataset/train --validation-root dataset/val
```

Omit `--validation-root` to create a reproducible 80/20 split. The default
`--min-pairs 2500` prevents accidentally training on the small bundled test
set. A lower value can be used only for a controlled code smoke test, not to
claim the requested dataset scale.

Evaluate the Keras model on a separate held-out set:

```powershell
python evaluate_model.py --model models/rock_fracture_unet.h5 `
  --image-dir dataset/test/images --mask-dir dataset/test/masks
```

Run the unit tests:

```powershell
python -m unittest discover -s tests -v
```

For native Windows GPU use with TensorFlow 2.10.1, the system must have a
compatible NVIDIA driver and CUDA 11.2/cuDNN 8.1 DLLs correctly installed.
When they are unavailable, inference and training run on CPU. For newer
TensorFlow versions, use WSL2 for supported NVIDIA GPU execution on Windows.

## 7. Verification and Experimental Results

### 7.1 Experimental Setup

Three experimental U-Net models were trained using the existing rock-fracture dataset and 224 × 224 image patches.

1. **Balanced U-Net:** Uses weighted cross-entropy loss and balanced training patches.
2. **Dice Loss U-Net:** Uses Dice-based loss to address foreground-background class imbalance.
3. **Stratified U-Net:** Uses fracture-size categories to create a more varied training dataset.

The experimental dataset contained 2,048 training patches, 48 validation patches, and four full-resolution test images.

### 7.2 Validation Results

| Model | Threshold | Precision | Recall | F1-score | IoU |
|---|---:|---:|---:|---:|---:|
| Balanced U-Net | 0.432 | 0.2832 | 0.2652 | 0.2739 | 0.1587 |
| Dice Loss U-Net | 0.425 | Not recorded | Not recorded | 0.1760 | 0.0965 |
| Stratified U-Net | 0.400 | 0.1756 | 0.4095 | 0.2458 | 0.1401 |

The Balanced U-Net achieved the highest validation F1-score of 0.2739.

### 7.3 Test Results

| Model | Threshold | Precision | Recall | F1-score | IoU |
|---|---:|---:|---:|---:|---:|
| Balanced U-Net | 0.430 | 0.0668 | 0.4413 | 0.1160 | 0.0616 |
| Dice Loss U-Net | 0.425 | 0.0471 | 0.5716 | 0.0870 | 0.0455 |
| Stratified U-Net | 0.400 | 0.0530 | 0.4492 | 0.0948 | 0.0498 |

The Dice Loss U-Net achieved the highest test recall, while the Balanced U-Net achieved the highest test F1-score and IoU among the three experimental models.

### 7.4 Original Model Baseline

The previously recorded original model-3 baseline was:

| Metric | Original Model 3 |
|---|---:|
| Pixel Accuracy | 0.9833 |
| Precision | 0.5253 |
| Recall | 0.5633 |
| F1-score | 0.5436 |
| IoU | 0.3733 |

These baseline results were obtained using a different evaluation procedure and should not be directly compared with the experimental test results.

### 7.5 Streamlit Application Testing

The experimental checkpoints were integrated into the Streamlit application. The application was tested using an uploaded rock image and produced fracture masks, overlays, and image-space measurements.

The application supports model selection, fracture-area calculation, approximate skeleton length, crack-width estimation, connected-component counting, and PDF report generation.

### 7.6 Result Interpretation

The test dataset contains only four images, and only one has annotated fractures. Incomplete annotations and class imbalance limit the reliability of the test metrics. Some predicted fractures may not be represented in the available ground-truth masks.

The experiments demonstrate a working model-training and inference pipeline. However, additional independently labeled rock images are required to improve generalization and establish reliable performance.## 8. Limitations and responsible interpretation

1. Existing example images are test samples and are insufficient for robust
   generalization claims.
2. The Keras training pipeline enforces 2,500 unique pairs but cannot verify
   the correctness or representativeness of labels.
3. Image-space geometry is not physical geometry without calibration and
   perspective control.
4. Severity cutoffs are configurable screening rules, not certified safety
   classifications.
5. Mean maximum softmax/sigmoid confidence is not calibrated uncertainty.
6. Legacy inference requires substantial memory for 1024-pixel images and may
   be slow on CPU.
7. Evaluation should use representative, independently held-out specimens and
   should report the split methodology, resolution, thresholds, and per-class
   metrics.

## 9. Conclusion

This project implements rock fracture detection and segmentation using U-Net and deep learning techniques. It retains the original TensorFlow model and extends the system with three experimental models: Balanced U-Net, Dice Loss U-Net, and Stratified U-Net.

The project also includes an interactive Streamlit application for image upload, fracture segmentation, visualization, approximate geometric measurements, and PDF report generation.

Experimental evaluation shows that different training strategies produce different segmentation results. The Balanced U-Net achieved the highest validation F1-score, while the Dice Loss U-Net achieved the highest test recall among the experimental models.

Although the implementation demonstrates the complete experimental workflow, the limited dataset and incomplete test annotations restrict the reliability of the results. Future work includes collecting at least 2,500 unique labeled image/mask pairs, improving fracture annotations, and conducting further independent testing.