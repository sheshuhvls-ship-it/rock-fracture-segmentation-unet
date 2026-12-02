import numpy as np
import tensorflow.compat.v1 as tf
from network import Net

tf.disable_eager_execution()
tf.reset_default_graph()

net = Net(
    network_type=3,
    size=224,
    firstfilter=16,
    channels=3,
    n_class=2,
    class_weights=[0.99, 0.01],
    norm_kwargs={"norm_type": "batch_norm"}
)

saver = tf.train.Saver()
checkpoint = tf.train.latest_checkpoint("logs/experimental_model3")

x = np.load("experimental_data/x_val.npy")

print("Checkpoint:", checkpoint)

with tf.Session() as sess:
    saver.restore(sess, checkpoint)

    predictions = sess.run(
        net.result,
        feed_dict={
            net.inputs: x[:4].astype(np.float32),
            net.keep_prob: 1.0,
            net.is_training: False
        }
    )

    p = predictions[..., 0]

    print("Minimum probability:", p.min())
    print("Maximum probability:", p.max())
    print("Mean probability:", p.mean())
    print("Pixels above 0.5:", (p > 0.5).sum())
    print("Pixels above 0.3:", (p > 0.3).sum())
    print("Predicted fracture pixels:", (predictions.argmax(axis=-1) == 0).sum())