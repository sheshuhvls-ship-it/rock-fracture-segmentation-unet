
import os
import numpy as np
import tensorflow.compat.v1 as tf

tf.disable_eager_execution()

from network import Net

# --------------------------------------------------
# SETTINGS
# --------------------------------------------------

X_PATH = "experimental_data/x_val.npy"
Y_PATH = "experimental_data/y_val.npy"

CHECKPOINT = (
    "logs/experimental_model3/"
    "rock_fracture_unet_balanced-10"
)

BATCH_SIZE = 2

# Fine threshold comparison using validation data only
THRESHOLDS = [
    0.430, 0.431, 0.432, 0.433, 0.434,
    0.435, 0.436, 0.437, 0.438, 0.439,
    0.440, 0.441, 0.442, 0.443, 0.444,
    0.445, 0.446, 0.447, 0.448, 0.449
]


# --------------------------------------------------
# LOAD VALIDATION DATA
# --------------------------------------------------

print("\nLoading validation dataset...")

if not os.path.exists(X_PATH):
    raise FileNotFoundError("Validation images not found: " + X_PATH)

if not os.path.exists(Y_PATH):
    raise FileNotFoundError("Validation masks not found: " + Y_PATH)

if not os.path.exists(CHECKPOINT + ".index"):
    raise FileNotFoundError("Model checkpoint not found: " + CHECKPOINT)

x_val = np.load(X_PATH)
y_val = np.load(Y_PATH)

print("Validation images:", x_val.shape)
print("Validation masks:", y_val.shape)

actual = y_val[..., 0] == 1

empty_patch_mask = ~np.any(actual, axis=(1, 2))

print("Total patches:", len(x_val))
print("Patches containing fractures:", int(np.sum(~empty_patch_mask)))
print("Empty patches:", int(np.sum(empty_patch_mask)))
print("Total actual fracture pixels:", int(np.sum(actual)))


# --------------------------------------------------
# RESTORE MODEL AND PREDICT
# --------------------------------------------------

tf.reset_default_graph()

net = Net(
    network_type=3,
    size=224,
    firstfilter=16,
    channels=3,
    n_class=2,
    class_weights=[1.0, 1.0],
    norm_kwargs={"norm_type": "batch_norm"}
)

probabilities_tensor = tf.nn.softmax(
    net.logits,
    axis=-1
)

saver = tf.train.Saver()

all_probabilities = []

print("\nRestoring Balanced U-Net...")

with tf.Session() as sess:

    saver.restore(sess, CHECKPOINT)

    print("Checkpoint restored successfully.")

    for start in range(0, len(x_val), BATCH_SIZE):

        batch = x_val[start:start + BATCH_SIZE].astype(np.float32)

        probabilities = sess.run(
            probabilities_tensor,
            feed_dict={
                net.inputs: batch,
                net.keep_prob: 1.0,
                net.is_training: False
            }
        )

        all_probabilities.append(probabilities[..., 0])

        print(
            "Processed patches: {}/{}".format(
                min(start + BATCH_SIZE, len(x_val)),
                len(x_val)
            )
        )

predicted_probabilities = np.concatenate(
    all_probabilities,
    axis=0
)


# --------------------------------------------------
# METRIC CALCULATION
# --------------------------------------------------

def calculate_metrics(predicted, actual):

    tp = np.logical_and(predicted, actual).sum()
    fp = np.logical_and(predicted, ~actual).sum()
    fn = np.logical_and(~predicted, actual).sum()

    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)

    f1 = (
        2 * precision * recall /
        (precision + recall + 1e-8)
    )

    iou = tp / (tp + fp + fn + 1e-8)

    return precision, recall, f1, iou, tp, fp, fn


# --------------------------------------------------
# VALIDATION THRESHOLD COMPARISON
# --------------------------------------------------

print("\n\nVALIDATION THRESHOLD COMPARISON")
print("=" * 90)

results = []

for threshold in THRESHOLDS:

    predicted = predicted_probabilities >= threshold

    precision, recall, f1, iou, tp, fp, fn = (
        calculate_metrics(predicted, actual)
    )

    empty_predictions = predicted[empty_patch_mask]

    empty_fp_pixels = int(np.sum(empty_predictions))

    empty_patch_count = int(
        np.sum(np.any(empty_predictions, axis=(1, 2)))
    )

    empty_pixel_count = int(empty_predictions.size)

    empty_fp_rate = (
        100.0 * empty_fp_pixels / empty_pixel_count
        if empty_pixel_count else 0.0
    )

    results.append({
        "threshold": threshold,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "iou": iou,
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "empty_fp": empty_fp_pixels,
        "empty_patches": empty_patch_count,
        "empty_fp_rate": empty_fp_rate
    })

    print("\nThreshold:", threshold)
    print("Precision: {:.4f}".format(precision))
    print("Recall:    {:.4f}".format(recall))
    print("F1 Score:  {:.4f}".format(f1))
    print("IoU:       {:.4f}".format(iou))
    print("TP:", int(tp))
    print("FP:", int(fp))
    print("FN:", int(fn))

    print(
        "False-positive pixels in empty patches:",
        empty_fp_pixels
    )

    print(
        "Empty patches with predictions: {}/{}".format(
            empty_patch_count,
            int(np.sum(empty_patch_mask))
        )
    )

    print(
        "Empty-patch false-positive pixel rate: {:.4f}%".format(
            empty_fp_rate
        )
    )

    print("-" * 60)


# --------------------------------------------------
# BEST VALIDATION THRESHOLD
# --------------------------------------------------

best_result = max(results, key=lambda item: item["f1"])

print("\n\nBEST THRESHOLD BY VALIDATION F1")
print("=" * 60)

print("Threshold:", best_result["threshold"])
print("Precision: {:.4f}".format(best_result["precision"]))
print("Recall:    {:.4f}".format(best_result["recall"]))
print("F1 Score:  {:.4f}".format(best_result["f1"]))
print("IoU:       {:.4f}".format(best_result["iou"]))
print("False positives:", best_result["fp"])
print("False negatives:", best_result["fn"])

print("\nNo model checkpoint has been modified.")
print("No test dataset has been used.")
print("\nValidation analysis completed successfully.")
