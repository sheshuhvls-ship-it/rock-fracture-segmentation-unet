import os
import numpy as np
import tensorflow.compat.v1 as tf

tf.disable_eager_execution()

from network import Net

# --------------------------------------------------
# 1. SETTINGS
# --------------------------------------------------

DATA = "experimental_data"

EPOCHS = 10
BATCH_SIZE = 2
LEARNING_RATE = 0.0001
KEEP_PROB = 0.8

# Separate checkpoint for this experiment
CHECKPOINT_DIR = r"C:\rock_unet_checkpoints"

CHECKPOINT_PATH = os.path.join(
    CHECKPOINT_DIR,
    "rock_fracture_unet_stratified"
)

os.makedirs(CHECKPOINT_DIR, exist_ok=True)

np.random.seed(42)
tf.set_random_seed(42)

# --------------------------------------------------
# 2. LOAD STRATIFIED TRAINING DATA
# --------------------------------------------------

print("\nLoading stratified training data...")

x_train = np.load(
    os.path.join(DATA, "x_train_stratified.npy")
)

y_train = np.load(
    os.path.join(DATA, "y_train_stratified.npy")
)

x_val = np.load(
    os.path.join(DATA, "x_val.npy")
)

y_val = np.load(
    os.path.join(DATA, "y_val.npy")
)

print("Training images:", x_train.shape)
print("Training masks:", y_train.shape)
print("Validation images:", x_val.shape)
print("Validation masks:", y_val.shape)

assert len(x_train) == len(y_train)
assert len(x_val) == len(y_val)
assert x_train.shape[1:] == (224, 224, 3)
assert y_train.shape[1:] == (224, 224, 2)

# --------------------------------------------------
# 3. BUILD U-NET
# --------------------------------------------------

print("\nBuilding stratified U-Net model...")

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

# --------------------------------------------------
# 4. COMBINED LOSS FUNCTION
# --------------------------------------------------

logits = net.logits
labels = net.labels

probabilities = tf.nn.softmax(logits, axis=-1)

# Weighted Cross-Entropy
pixel_ce = tf.nn.softmax_cross_entropy_with_logits_v2(
    labels=labels,
    logits=logits
)

pixel_weights = (
    labels[..., 0] * 10.0 +
    labels[..., 1] * 1.0
)

weighted_ce = tf.reduce_mean(
    pixel_ce * pixel_weights
)

# Dice Loss for fracture class
predicted_fracture = probabilities[..., 0]
actual_fracture = labels[..., 0]

intersection = tf.reduce_sum(
    predicted_fracture * actual_fracture
)

dice_score = (
    2.0 * intersection + 1.0
) / (
    tf.reduce_sum(predicted_fracture) +
    tf.reduce_sum(actual_fracture) + 1.0
)

dice_loss = 1.0 - dice_score

loss_tensor = (
    0.5 * weighted_ce +
    0.5 * dice_loss
)

print("Loss: Weighted Cross-Entropy + Dice Loss")

# --------------------------------------------------
# 5. OPTIMIZER
# --------------------------------------------------

optimizer = tf.train.AdamOptimizer(
    learning_rate=LEARNING_RATE
)

gradients = optimizer.compute_gradients(loss_tensor)

clipped_gradients = []

for grad, variable in gradients:
    if grad is not None:
        clipped_gradients.append(
            (tf.clip_by_norm(grad, 1.0), variable)
        )

update_ops = tf.get_collection(
    tf.GraphKeys.UPDATE_OPS
)

with tf.control_dependencies(update_ops):
    train_op = optimizer.apply_gradients(
        clipped_gradients
    )

saver = tf.train.Saver(max_to_keep=3)

# --------------------------------------------------
# 6. VALIDATION FUNCTION
# --------------------------------------------------

def evaluate_model(sess):

    all_probabilities = []
    all_actual = []

    for i in range(len(x_val)):

        probs = sess.run(
            probabilities,
            feed_dict={
                net.inputs: x_val[i:i+1].astype(np.float32),
                net.keep_prob: 1.0,
                net.is_training: False
            }
        )

        all_probabilities.append(
            probs[0, ..., 0].reshape(-1)
        )

        all_actual.append(
            (y_val[i, ..., 0] == 1).reshape(-1)
        )

    p = np.concatenate(all_probabilities)
    actual = np.concatenate(all_actual)

    best_result = None

    for threshold in np.arange(0.10, 0.901, 0.025):

        predicted = p >= threshold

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

        result = (
            f1,
            threshold,
            precision,
            recall,
            iou
        )

        if best_result is None or f1 > best_result[0]:
            best_result = result

    return best_result


# --------------------------------------------------
# 7. TRAINING
# --------------------------------------------------

print("\nStarting stratified U-Net training...")

best_f1 = -1.0

with tf.Session() as sess:

    sess.run(tf.global_variables_initializer())

    total_batches = int(
        np.ceil(len(x_train) / BATCH_SIZE)
    )

    for epoch in range(EPOCHS):

        indices = np.random.permutation(
            len(x_train)
        )

        epoch_losses = []

        print(
            "\nEpoch {}/{}".format(
                epoch + 1,
                EPOCHS
            )
        )

        for batch_number, start in enumerate(
            range(0, len(x_train), BATCH_SIZE)
        ):

            batch_ids = indices[
                start:start + BATCH_SIZE
            ]

            batch_x = x_train[batch_ids].astype(
                np.float32
            )

            batch_y = y_train[batch_ids].astype(
                np.float32
            )

            feed_dict = {
                net.inputs: batch_x,
                net.labels: batch_y,
                net.keep_prob: KEEP_PROB,
                net.is_training: True
            }

            _, batch_loss = sess.run(
                [train_op, loss_tensor],
                feed_dict=feed_dict
            )

            epoch_losses.append(float(batch_loss))

            if (batch_number + 1) % 16 == 0:
                print(
                    "Batch {}/{} - Loss: {:.6f}".format(
                        batch_number + 1,
                        total_batches,
                        batch_loss
                    )
                )

        average_loss = float(np.mean(epoch_losses))

        print(
            "Average training loss: {:.6f}".format(
                average_loss
            )
        )

        # Validation
        print("\nEvaluating validation data...")

        f1, threshold, precision, recall, iou = (
            evaluate_model(sess)
        )

        print("\nVALIDATION RESULTS")
        print("----------------------------")
        print("Best threshold: {:.3f}".format(threshold))
        print("Precision:      {:.4f}".format(precision))
        print("Recall:         {:.4f}".format(recall))
        print("F1 score:       {:.4f}".format(f1))
        print("Fracture IoU:   {:.4f}".format(iou))
        print("----------------------------")

        # Save best validation checkpoint
        if f1 > best_f1:

            best_f1 = f1

            saver.save(
                sess,
                CHECKPOINT_PATH,
                global_step=epoch + 1
            )

            with open(
                os.path.join(
                    CHECKPOINT_DIR,
                    "best_threshold.txt"
                ),
                "w"
            ) as file:
                file.write(str(threshold))

            print("New best stratified model saved!")

print("\nStratified training completed!")
print("Best validation F1:", best_f1)
print("Checkpoint folder:", CHECKPOINT_DIR)
