
import numpy as np
from pathlib import Path

DATA = Path("experimental_data")

print("Loading original training data...")

x = np.load(DATA / "x_train.npy")
y = np.load(DATA / "y_train.npy")

fracture_counts = y[..., 0].sum(axis=(1, 2))

positive = np.where(fracture_counts > 0)[0]
negative = np.where(fracture_counts == 0)[0]

rng = np.random.default_rng(42)

# Select 128 fracture-containing patches
positive_ids = rng.choice(positive, size=128, replace=True)

# Select 128 background-only patches
negative_ids = rng.choice(negative, size=128, replace=False)

selected_ids = np.concatenate([positive_ids, negative_ids])
rng.shuffle(selected_ids)

x_balanced = x[selected_ids]
y_balanced = y[selected_ids]

np.save(DATA / "x_train_balanced.npy", x_balanced)
np.save(DATA / "y_train_balanced.npy", y_balanced)

print("\nBalanced dataset created successfully!")
print("Training patches:", len(x_balanced))
print("Patches containing fractures:",
      int((y_balanced[..., 0].sum(axis=(1, 2)) > 0).sum()))
print("Patches without fractures:",
      int((y_balanced[..., 0].sum(axis=(1, 2)) == 0).sum()))
print("Fracture pixels:", int(y_balanced[..., 0].sum()))
