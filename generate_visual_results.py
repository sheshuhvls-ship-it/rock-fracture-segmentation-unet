
import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow.compat.v1 as tf

tf.disable_eager_execution()

from network import Net

# --------------------------------------------------
# SETTINGS
# --------------------------------------------------

CHECKPOINT = (
    "logs/experimental_model3/"
    "rock_fracture_unet_balanced-10"
)

THRESHOLD = 0.430
OUTPUT_DIR = "result_fig/final_visual_results"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# --------------------------------------------------
# LOAD TEST DATA
# --------------------------------------------------

print("Loading test images and masks...")

x_test = np.load("experimental_data/x_test.npy")
y_test = np.load("experimental_data/y_test.npy")

print("Test images:", x_test.shape)
print("Test masks:", y_test.shape)

# --------------------------------------------------
# BUILD MODEL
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

# --------------------------------------------------
# PREPARE IMAGE PATCHES
# --------------------------------------------------

def prepare_patches(image):

    height, width = image.shape[:2]

    pad_h = (224 - height % 224) % 224
    pad_w = (224 - width % 224) % 224

    padded = np.pad(
        image,
        ((0, pad_h), (0, pad_w), (0, 0)),
        mode="reflect"
    )

    patches = []

    for row in range(0, padded.shape[0], 224):
        for col in range(0, padded.shape[1], 224):

            patches.append(
                padded[row:row + 224, col:col + 224]
            )

    return np.asarray(patches), height, width


# --------------------------------------------------
# PREDICT FULL IMAGE
# --------------------------------------------------

def predict_image(sess, image):

    patches, height, width = prepare_patches(image)

    patch_predictions = []

    for start in range(0, len(patches), 2):

        batch = patches[start:start + 2].astype(np.float32)

        probs = sess.run(
            probabilities_tensor,
            feed_dict={
                net.inputs: batch,
                net.keep_prob: 1.0,
                net.is_training: False
            }
        )

        patch_predictions.extend(probs[..., 0])

    rows = int(np.ceil(height / 224))
    cols = int(np.ceil(width / 224))

    reconstructed = np.zeros(
        (rows * 224, cols * 224),
        dtype=np.float32
    )

    index = 0

    for row in range(rows):
        for col in range(cols):

            reconstructed[
                row * 224:(row + 1) * 224,
                col * 224:(col + 1) * 224
            ] = patch_predictions[index]

            index += 1

    return reconstructed[:height, :width]


# --------------------------------------------------
# GENERATE VISUAL RESULTS
# --------------------------------------------------

print("\nRestoring best model...")

with tf.Session() as sess:

    saver.restore(sess, CHECKPOINT)

    print("Model restored successfully.")

    for i in range(len(x_test)):

        print("\nProcessing image", i + 1)

        original = x_test[i].copy()

        ground_truth = y_test[i, ..., 0] == 1

        probability = predict_image(sess, original)

        prediction = probability >= THRESHOLD

        # Convert original image to display format
        display_image = np.clip(
            original,
            0,
            255
        ).astype(np.uint8)

        # Create red fracture overlay
        overlay = display_image.copy()

        overlay[prediction] = (
            0.5 * overlay[prediction] +
            0.5 * np.array([255, 0, 0])
        ).astype(np.uint8)

        # Create four-panel figure
        fig, axes = plt.subplots(
            2, 2,
            figsize=(14, 12)
        )

        axes[0, 0].imshow(display_image)
        axes[0, 0].set_title("Original Rock Image")

        axes[0, 1].imshow(
            ground_truth,
            cmap="gray",
            vmin=0,
            vmax=1
        )
        axes[0, 1].set_title("Ground Truth Mask")

        axes[1, 0].imshow(
            prediction,
            cmap="gray",
            vmin=0,
            vmax=1
        )
        axes[1, 0].set_title(
            "Predicted Fracture Mask"
        )

        axes[1, 1].imshow(overlay)
        axes[1, 1].set_title(
            "Detected Fracture Overlay"
        )

        for ax in axes.flat:
            ax.axis("off")

        fig.suptitle(
            "Rock Fracture Segmentation - Test Image {}".format(i + 1),
            fontsize=15
        )

        plt.tight_layout()

        output_path = os.path.join(
            OUTPUT_DIR,
            "rock_fracture_result_{}.png".format(i + 1)
        )

        plt.savefig(
            output_path,
            dpi=200,
            bbox_inches="tight"
        )

        plt.close(fig)

        print("Saved:", output_path)

print("\nAll visual results generated successfully!")
print("Output folder:", OUTPUT_DIR)

