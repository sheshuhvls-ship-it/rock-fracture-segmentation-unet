
import os
from pathlib import Path

import cv2
import numpy as np

# -------------------------------------------------
# Experimental dataset preparation
# 16 training images, 3 validation images, 4 test images
# -------------------------------------------------

ROOT = Path(__file__).resolve().parent
IMAGE_DIR = ROOT / "images"
OUTPUT_DIR = ROOT / "experimental_data"

PATCH_SIZE = 224
TILE_SIZE = 256
SEED = 42

# Fixed split: source image IDs, not individual patches
rng = np.random.RandomState(SEED)
image_ids = rng.permutation(np.arange(1, 24))

train_ids = image_ids[:16].tolist()
val_ids = image_ids[16:19].tolist()
test_ids = image_ids[19:23].tolist()

def load_pair(image_id):
    image_path = IMAGE_DIR / f"img_he_{image_id}.png"
    mask_path = IMAGE_DIR / f"img_label_{image_id}" / "label.png"

    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

    if image is None or mask is None:
        raise FileNotFoundError(f"Could not load image pair {image_id}")

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    if image.shape[:2] != (1100, 1100):
        image = cv2.resize(image, (1100, 1100),
                           interpolation=cv2.INTER_AREA)

    if mask.shape != (1100, 1100):
        mask = cv2.resize(mask, (1100, 1100),
                          interpolation=cv2.INTER_NEAREST)

    # Match the original datamaker.py: remove 38 pixels on each edge
    image = image[38:-38, 38:-38]
    mask = mask[38:-38, 38:-38]

    # Channel 0 = fracture, channel 1 = background
    fracture = (mask > 0).astype(np.uint8)
    background = 1 - fracture
    labels = np.stack([fracture, background], axis=-1)

    return image, labels


def make_training_patches():
    images, masks = [], []

    for image_id in train_ids:
        image, label = load_pair(image_id)

        for row in range(4):
            for col in range(4):
                y = row * TILE_SIZE
                x = col * TILE_SIZE

                img_tile = image[y:y + TILE_SIZE, x:x + TILE_SIZE]
                mask_tile = label[y:y + TILE_SIZE, x:x + TILE_SIZE]

                # Two random 224x224 crops from each tile
                for _ in range(2):
                    top = rng.randint(0, TILE_SIZE - PATCH_SIZE + 1)
                    left = rng.randint(0, TILE_SIZE - PATCH_SIZE + 1)

                    img_patch = img_tile[
                        top:top + PATCH_SIZE,
                        left:left + PATCH_SIZE
                    ]
                    mask_patch = mask_tile[
                        top:top + PATCH_SIZE,
                        left:left + PATCH_SIZE
                    ]

                    # Original plus horizontal, vertical and both flips
                    for img_aug, mask_aug in [
                        (img_patch, mask_patch),
                        (np.flip(img_patch, axis=0),
                         np.flip(mask_patch, axis=0)),
                        (np.flip(img_patch, axis=1),
                         np.flip(mask_patch, axis=1)),
                        (np.flip(img_patch, axis=(0, 1)),
                         np.flip(mask_patch, axis=(0, 1)))
                    ]:
                        images.append(img_aug.copy())
                        masks.append(mask_aug.copy())

    return np.asarray(images, dtype=np.uint8), np.asarray(masks, dtype=np.uint8)


def make_validation_patches():
    images, masks = [], []

    for image_id in val_ids:
        image, label = load_pair(image_id)

        # One center crop from each 256x256 tile; no augmentation
        for row in range(4):
            for col in range(4):
                y = row * TILE_SIZE + 16
                x = col * TILE_SIZE + 16

                images.append(
                    image[y:y + PATCH_SIZE, x:x + PATCH_SIZE].copy()
                )
                masks.append(
                    label[y:y + PATCH_SIZE, x:x + PATCH_SIZE].copy()
                )

    return np.asarray(images, dtype=np.uint8), np.asarray(masks, dtype=np.uint8)


def make_full_resolution_test():
    images, masks = [], []

    for image_id in test_ids:
        image, label = load_pair(image_id)
        images.append(image)
        masks.append(label)

    return np.asarray(images, dtype=np.uint8), np.asarray(masks, dtype=np.uint8)


def save_array(name, array):
    path = OUTPUT_DIR / f"{name}.npy"
    np.save(path, array)
    print(f"Saved {path.name}: shape={array.shape}, dtype={array.dtype}")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Training source IDs:", sorted(train_ids))
    print("Validation source IDs:", sorted(val_ids))
    print("Test source IDs:", sorted(test_ids))

    print("\nCreating training patches...")
    x_train, y_train = make_training_patches()
    save_array("x_train", x_train)
    save_array("y_train", y_train)

    print("\nCreating validation patches...")
    x_val, y_val = make_validation_patches()
    save_array("x_val", x_val)
    save_array("y_val", y_val)

    print("\nCreating full-resolution test data...")
    x_test, y_test = make_full_resolution_test()
    save_array("x_test", x_test)
    save_array("y_test", y_test)

    print("\nDataset preparation completed.")
    print("Training patches:", len(x_train))
    print("Validation patches:", len(x_val))
    print("Held-out test images:", len(x_test))
    print("Original x_test.npy and y_test.npy were not modified.")


if __name__ == "__main__":
    main()
