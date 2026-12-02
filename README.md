# Rock-fracture-segmentation-with-Tensorflow

Author's implementation of [A deep convolutional neural network for rock fracture image segmentation](https://link.springer.com/article/10.1007/s12145-021-00650-1)

In this project, [Labelme](https://github.com/wkentaro/labelme) is used for data labeling and [DenseCRF](https://github.com/lucasb-eyer/pydensecrf) is used for postprocessing.
These two libraries must be installed.

## Legacy model requirements

The original graph code uses TensorFlow's v1 compatibility API. For the
Windows-compatible environment used by the expanded application, use Python
3.10 and TensorFlow 2.10.1 as pinned in `requirements.txt`. The optional
`postprocess.py` DenseCRF workflow additionally needs `pydensecrf`, which is
not part of the Streamlit application dependencies.

## How to run
This repository does not provide train data, only test data used for test in the paper. 
Test data is in the ``images`` folder and has been created through [Labelme](https://github.com/wkentaro/labelme).

First, download this repository.
```
git clone https://github.com/Montherapy/Rock-fracture-segmentation-with-Tensorflow.git
```
Then, we can get preprocessed images in the ``images`` folder by applying CLAHE (Contrast Limited Adaptive Histogram Equalization).
```
python preprocess.py
```
Input data ``x_test.npy`` and labels ``y_test.npy`` can be obtained through the following process.
```
python datamaker.py
```
The default setting is to create test input, and if you want to train with your own labeled data, you can modify it to create train input by adjusting the ``data_type`` parameter in the ``datamaker.py``.

The segmentation result of the network can be obtained through ``main.py``, and the softmax value is created for postprocessing.
```
python main.py
```
The included model 5 checkpoint contains non-finite batch-normalization values, so ``main.py`` uses the finite model 3 checkpoint for testing. If you use the ``train`` function instead of the ``test`` function in ``main.py``, it switches to training mode.

Postprocessing and the resulting images can be obtained as follows.
```
python postprocess.py
```
The resulting image is saved in the ``result_fig`` folder.

## Segmentation result example

![image](./result_fig/result_image1.jpg)
![image](./result_fig/result_image2.jpg)
![image](./result_fig/result_image3.jpg)

## Interactive fracture-analysis features

The original TensorFlow checkpoint and scripts remain available. The optional
Streamlit interface uses the included checkpoint when no expanded Keras model
exists, and automatically prefers `models/rock_fracture_unet.h5` after the
new U-Net has been trained.

### Windows 11 setup

Use Python 3.10 (TensorFlow 2.10.1 is the last release supporting native
Windows GPU execution). From this project directory:

```powershell
py -3.10 -m venv .venv-app
.\.venv-app\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For TensorFlow 2.10.1 GPU acceleration on native Windows, install the matching
CUDA 11.2 and cuDNN 8.1 libraries and configure their DLL paths. Without these
libraries, TensorFlow runs on CPU. Newer TensorFlow releases generally require
WSL2 for NVIDIA GPU execution on Windows.

### Run the interactive app

```powershell
streamlit run streamlit_app.py
```

Upload a PNG, JPEG, or BMP rock image. The app displays the input, predicted
fracture mask, and red overlay; reports pixel-space area, approximate skeleton
length, width, connected regions, average per-pixel confidence, and configurable
Low/Medium/High screening severity; and offers a PDF download. Enter a
calibration in pixels per millimetre only when the image contains a reliable
scale reference. Measurements in physical units are estimates. Severity is a
configurable heuristic, not a validated geotechnical safety rating.

When using the included checkpoint, choose **Evaluate original checkpoint on
bundled test set** to calculate pixel Accuracy, Precision, Recall, F1, and IoU.
The bundled 23 images are test data and must not be used as training data.

### Train the expanded U-Net

Supply at least 2,500 **unique, correctly paired, labeled** images and binary
masks. The required layout is:

```text
dataset/
  train/
    images/  # rock_0001.png, rock_0002.png, ...
    masks/   # rock_0001.png, rock_0002.png, ...
  val/       # optional independent validation split
    images/
    masks/
```

Each image must have exactly one mask with the same filename stem. Fracture
pixels in masks can be encoded as 1 or 255; background pixels are 0. If `val/`
is omitted, the trainer makes a deterministic 80/20 split from `train/`. Prefer
separating validation by source rock/sample rather than by adjacent crops.

```powershell
python train_keras_unet.py --dataset-root dataset/train --validation-root dataset/val
```

`--validation-root` may be omitted. By default, training refuses fewer than
2,500 paired images and saves the best model to
`models/rock_fracture_unet.h5`. After training, the app automatically uses
that model. Evaluate it on a separate held-out set:

```powershell
python evaluate_model.py --model models/rock_fracture_unet.h5 `
  --image-dir dataset/test/images --mask-dir dataset/test/masks
```

The trainer uses online horizontal/vertical flips, binary-cross-entropy plus
Dice loss, and saves validation history. Training does not create, download,
or fabricate images; the existing repository does not include 2,500 training
pairs.

### Tests

```powershell
python -m unittest discover -s tests -v
```

The academic implementation report is in [PROJECT_REPORT.md](./PROJECT_REPORT.md).
