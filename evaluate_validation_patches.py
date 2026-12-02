
import os
import csv
import numpy as np
import tensorflow.compat.v1 as tf

tf.disable_eager_execution()

from network import Net


# ==================================================
# SETTINGS
# ==================================================

TEST_X = "experimental_data/x_test.npy"
TEST_Y = "experimental_data/y_test.npy"

MODEL_CONFIG = [
    {
        "name": "Previous Balanced Model",
        "checkpoint": "logs/experimental_model3/rock_fracture_unet_balanced-10",
        "threshold": 0.430
    },
    {
        "name": "Dice Loss Model",
        "checkpoint": "logs/experimental_dice_model3/rock_fracture_unet_dice-10",
        "threshold": 0.425
    },
    {
        "name": "Stratified U-Net Model",
        "checkpoint": r"C:\rock_unet_checkpoints\rock_fracture_unet_stratified-7",
        "threshold": 0.400
    }
]

PATCH_SIZE = 224
BATCH_SIZE = 2

OUTPUT_DIR = "result_fig"
CSV_OUTPUT = os.path.join(
    OUTPUT_DIR,
    "test_model_comparison.csv"
)


# ==================================================
# LOAD TEST DATA
# ==================================================

print("\nLoading untouched test dataset...")

if not os.path.exists(TEST_X):
    raise FileNotFoundError("Test image file not found: " + TEST_X)

if not os.path.exists(TEST_Y):
    raise FileNotFoundError("Test mask file not found: " + TEST_Y)

x_test = np.load(TEST_X)
y_test = np.load(TEST_Y)

print("Test images:", x_test.shape)
print("Test masks:", y_test.shape)

if len(x_test) != len(y_test):
    raise ValueError("Number of test images and masks do not match.")

if x_test.shape[1:3] != y_test.shape[1:3]:
    raise ValueError("Test image and mask dimensions do not match.")


# ==================================================
# PREPARE IMAGE PATCHES
# ==================================================

def prepare_patches(image):

    height, width = image.shape[:2]

    pad_h = (PATCH_SIZE - height % PATCH_SIZE) % PATCH_SIZE
    pad_w = (PATCH_SIZE - width % PATCH_SIZE) % PATCH_SIZE

    padded = np.pad(
        image,
        ((0, pad_h), (0, pad_w), (0, 0)),
        mode="reflect"
    )

    patches = []

    for row in range(0, padded.shape[0], PATCH_SIZE):
        for col in range(0, padded.shape[1], PATCH_SIZE):

            patch = padded[
                row:row + PATCH_SIZE,
                col:col + PATCH_SIZE
            ]

            patches.append(patch)

    return np.asarray(patches), height, width


# ==================================================
# CALCULATE EVALUATION METRICS
# ==================================================

def calculate_metrics(probabilities, actual, threshold):

    predicted = probabilities >= threshold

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

    return (
        precision,
        recall,
        f1,
        iou,
        int(tp),
        int(fp),
        int(fn)
    )


# ==================================================
# EVALUATE ONE MODEL
# ==================================================

def evaluate_one_model(config):

    print("\n" + "=" * 50)
    print("MODEL:", config["name"])
    print("=" * 50)

    checkpoint = config["checkpoint"]

    if not os.path.exists(checkpoint + ".index"):
        raise FileNotFoundError(
            "Checkpoint not found: " + checkpoint
        )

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
    all_actual = []

    with tf.Session() as sess:

        saver.restore(sess, checkpoint)

        print("Checkpoint restored successfully.")

        for image_index in range(len(x_test)):

            patches, height, width = prepare_patches(
                x_test[image_index]
            )

            patch_predictions = []

            for start in range(0, len(patches), BATCH_SIZE):

                batch = patches[
                    start:start + BATCH_SIZE
                ].astype(np.float32)

                probs = sess.run(
                    probabilities_tensor,
                    feed_dict={
                        net.inputs: batch,
                        net.keep_prob: 1.0,
                        net.is_training: False
                    }
                )

                patch_predictions.extend(probs[..., 0])

            patch_predictions = np.asarray(
                patch_predictions
            )

            rows = int(np.ceil(height / PATCH_SIZE))
            cols = int(np.ceil(width / PATCH_SIZE))

            reconstructed = np.zeros(
                (rows * PATCH_SIZE, cols * PATCH_SIZE),
                dtype=np.float32
            )

            index = 0

            for row in range(rows):
                for col in range(cols):

                    reconstructed[
                        row * PATCH_SIZE:(row + 1) * PATCH_SIZE,
                        col * PATCH_SIZE:(col + 1) * PATCH_SIZE
                    ] = patch_predictions[index]

                    index += 1

            reconstructed = reconstructed[:height, :width]

            all_probabilities.append(
                reconstructed.reshape(-1)
            )

            all_actual.append(
                (y_test[image_index, ..., 0] == 1).reshape(-1)
            )

            print(
                "Evaluated test image {}/{}".format(
                    image_index + 1,
                    len(x_test)
                )
            )

    probabilities = np.concatenate(all_probabilities)
    actual = np.concatenate(all_actual)

    metrics = calculate_metrics(
        probabilities,
        actual,
        config["threshold"]
    )

    precision, recall, f1, iou, tp, fp, fn = metrics

    print("\nTEST RESULTS")
    print("-" * 40)
    print("Threshold: ", config["threshold"])
    print("Precision: {:.4f}".format(precision))
    print("Recall:    {:.4f}".format(recall))
    print("F1 Score:  {:.4f}".format(f1))
    print("IoU:       {:.4f}".format(iou))
    print("TP:", tp)
    print("FP:", fp)
    print("FN:", fn)
    print("-" * 40)

    return metrics


# ==================================================
# RUN ALL THREE MODELS
# ==================================================

results = []

for config in MODEL_CONFIG:

    metrics = evaluate_one_model(config)
    results.append(metrics)


# ==================================================
# FINAL MODEL COMPARISON
# ==================================================

print("\n\nFINAL MODEL COMPARISON")
print("=" * 60)

for config, metrics in zip(MODEL_CONFIG, results):

    precision, recall, f1, iou, tp, fp, fn = metrics

    print("\n" + config["name"])
    print("Threshold: ", config["threshold"])
    print("Precision: {:.4f}".format(precision))
    print("Recall:    {:.4f}".format(recall))
    print("F1 Score:  {:.4f}".format(f1))
    print("IoU:       {:.4f}".format(iou))


# ==================================================
# SAVE RESULTS TO CSV
# ==================================================

os.makedirs(OUTPUT_DIR, exist_ok=True)

with open(
    CSV_OUTPUT,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "Model",
        "Threshold",
        "Precision",
        "Recall",
        "F1 Score",
        "IoU",
        "TP",
        "FP",
        "FN"
    ])

    for config, metrics in zip(MODEL_CONFIG, results):

        precision, recall, f1, iou, tp, fp, fn = metrics

        writer.writerow([
            config["name"],
            config["threshold"],
            precision,
            recall,
            f1,
            iou,
            tp,
            fp,
            fn
        ])


# ==================================================
# FINISH
# ==================================================

print("\n" + "=" * 60)
print("ALL THREE MODELS EVALUATED SUCCESSFULLY")
print("CSV report saved:", CSV_OUTPUT)
print("=" * 60)
