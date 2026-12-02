
import os
import numpy as np
import tensorflow.compat.v1 as tf
import matplotlib.pyplot as plt

from network import Net

tf.disable_v2_behavior()

# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

DATA_DIR = "experimental_data"

CHECKPOINT = (
    "logs/experimental_model3/"
    "rock_fracture_unet_balanced-10"
)

OUTPUT_DIR = "result_fig/validation_results"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# --------------------------------------------------
# 2. Load validation data
# --------------------------------------------------

x_val = np.load(os.path.join(DATA_DIR, "x_val.npy"))
y_val = np.load(os.path.join(DATA_DIR, "y_val.npy"))

threshold_path = os.path.join(
    DATA_DIR,
    "selected_validation_threshold.txt"
)

with open(threshold_path, "r") as file:
    threshold = float(file.read().strip())

print("Validation images:", len(x_val))
print("Selected threshold:", threshold)

# --------------------------------------------------
# 3. Build the existing Balanced U-Net
# --------------------------------------------------

net = Net(
    network_type=3,
    size=224,
    firstfilter=16,
    channels=3,
    n_class=2,
    norm_kwargs={"norm_type": "batch_norm"}
)

# --------------------------------------------------
# 4. Restore checkpoint and generate predictions
# --------------------------------------------------

predictions = []

with tf.Session() as sess:

    saver = tf.train.Saver()

    saver.restore(sess, CHECKPOINT)

    print("Balanced U-Net checkpoint restored.")

    for start in range(0, len(x_val), 2):

        batch = x_val[start:start + 2]

        pred = sess.run(
            net.result,
            feed_dict={
                net.inputs: batch.astype(np.float32),
                net.keep_prob: 1.0,
                net.is_training: False
            }
        )

        predictions.append(pred)

        print(
            "Predicted patches:",
            min(start + len(batch), len(x_val)),
            "/",
            len(x_val)
        )

predictions = np.concatenate(predictions, axis=0)

print("\nPredictions generated:", predictions.shape)

# --------------------------------------------------
# 5. Save prediction probabilities
# --------------------------------------------------

prediction_path = os.path.join(
    OUTPUT_DIR,
    "validation_predictions.npy"
)

np.save(prediction_path, predictions)

print("Saved prediction probabilities:", prediction_path)

# --------------------------------------------------
# 6. Generate visual comparison images
# --------------------------------------------------

for i in range(len(x_val)):

    original = x_val[i]

    # Channel 0 represents fracture
    ground_truth = y_val[i, :, :, 0] > 0

    # Threshold-based fracture prediction
    predicted = predictions[i, :, :, 0] >= threshold

    fig, axes = plt.subplots(1, 4, figsize=(16, 4))

    # Original image
    axes[0].imshow(original)
    axes[0].set_title("Original Image")

    # Ground truth
    axes[1].imshow(ground_truth, cmap="gray")
    axes[1].set_title("Ground Truth")

    # Predicted mask
    axes[2].imshow(predicted, cmap="gray")
    axes[2].set_title(
        f"Predicted Mask ({threshold:.3f})"
    )

    # Red overlay
    overlay = original.astype(np.float32).copy()

    overlay[predicted] = (
        0.5 * overlay[predicted]
        + 0.5 * np.array([255, 0, 0])
    )

    overlay = np.clip(overlay, 0, 255).astype(np.uint8)

    axes[3].imshow(overlay)
    axes[3].set_title("Red Overlay")

    for ax in axes:
        ax.axis("off")

    plt.tight_layout()

    output_path = os.path.join(
        OUTPUT_DIR,
        f"validation_result_{i + 1:02d}.png"
    )

    plt.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig)

print("\nAll validation visualizations completed!")
print("Total visualizations:", len(x_val))
print("Prediction probabilities saved successfully.")
