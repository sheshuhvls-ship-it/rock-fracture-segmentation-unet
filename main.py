# coding: utf-8

import os
from pathlib import Path
import webbrowser

os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

from network import Net
from trainer import Trainer
import numpy as np
from PIL import Image, ImageDraw


network_type = 3
first_filter = 64
class_weight = [0.7, 0.3]
norm_type = "batch_norm"
epochs = 15
learning_rate = 0.001
batch_size = 5
keep_prob = 0.8
checkpoint_path = "logs/model%d" % network_type
restore_path = checkpoint_path if os.path.exists(checkpoint_path + ".index") else None
save_path = None


def save_prediction_preview(images, labels, softmax, path="result_fig/prediction_preview.jpg"):
	preview_size = 360
	padding = 16
	header_height = 42
	num_images = min(3, len(images))
	columns = ("Input image", "Ground-truth fractures", "Predicted fractures")
	canvas = Image.new("RGB", (padding * 4 + preview_size * 3,
							   padding + num_images * (header_height + preview_size + padding)), "white")
	draw = ImageDraw.Draw(canvas)

	for col, title in enumerate(columns):
		draw.text((padding + col * (preview_size + padding), 8), title, fill="black")

	for row in range(num_images):
		y = padding + row * (header_height + preview_size + padding) + header_height
		image = np.asarray(images[row])
		if image.ndim == 2:
			image = np.repeat(image[..., np.newaxis], 3, axis=2)
		if image.shape[-1] > 3:
			image = image[..., :3]
		if image.dtype != np.uint8:
			image = np.clip(image, 0, 255).astype(np.uint8)
		input_image = Image.fromarray(image).resize((preview_size, preview_size))
		ground_truth = np.asarray(labels[row, ..., 0]) > 0.5
		prediction = np.argmax(softmax[row], axis=-1) == 0

		for col, mask in enumerate((None, ground_truth, prediction)):
			tile = input_image.copy()
			if mask is not None:
				mask_image = Image.fromarray(mask.astype(np.uint8) * 255).resize(
					(preview_size, preview_size), Image.Resampling.NEAREST)
				overlay = Image.new("RGB", tile.size, (255, 32, 32))
				tile = Image.composite(Image.blend(tile, overlay, 0.55), tile, mask_image)
			x = padding + col * (preview_size + padding)
			canvas.paste(tile, (x, y))
			draw.rectangle((x, y, x + preview_size - 1, y + preview_size - 1), outline="gray")

	os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
	canvas.save(path, quality=92)
	print("Prediction preview saved to %s" % path)
	if not webbrowser.open(Path(path).resolve().as_uri()):
		raise RuntimeError("Could not open prediction preview in the default browser: %s" % path)


def train():
	x_tr = np.load('./x_train.npy')
	y_tr = np.load('./y_train.npy')
	network = Net(network_type, 224, first_filter, class_weights=class_weight, norm_kwargs={'norm_type': norm_type})
	trainer = Trainer(network, x_tr, y_tr)

	trainer.training(epochs, learning_rate, batch_size, keep_prob, restore_path, save_path)

def test():
	if restore_path is None:
		raise FileNotFoundError("No checkpoint found at %s" % checkpoint_path)

	x_test = np.load("./x_test.npy")
	y_test = np.load("./y_test.npy")
	network = Net(network_type, 1024, first_filter, class_weights=class_weight, norm_kwargs={'norm_type': norm_type})
	trainer = Trainer(network)
	trainer.evaluate(x_test, y_test, restore_path)
	softmax, prediction = trainer.get_output(x_test, restore_path)
	if not np.isfinite(softmax).all():
		raise ValueError("Model produced non-finite probabilities; output was not saved.")
	np.save("softmax_output.npy", softmax)
	save_prediction_preview(x_test, y_test, softmax)

if __name__ == "__main__":
	test()
