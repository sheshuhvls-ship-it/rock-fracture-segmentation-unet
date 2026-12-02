import numpy as np
from pathlib import Path

DATA = Path("experimental_data")
SEED = 123

print("Loading original training data...")
x = np.load(DATA / "x_train.npy")
y = np.load(DATA / "y_train.npy")

counts = y[..., 0].sum(axis=(1, 2))

thin = np.where((counts >= 1) & (counts <= 50))[0]
medium = np.where((counts > 50) & (counts <= 500))[0]
large = np.where(counts > 500)[0]
background = np.where(counts == 0)[0]

rng = np.random.default_rng(SEED)

def sample(ids, size):
    if len(ids) == 0:
        raise ValueError("A sampling category is empty.")
    return rng.choice(ids, size=size, replace=(len(ids) < size))

selected = np.concatenate([
    sample(thin, 64),
    sample(medium, 64),
    sample(large, 64),
    sample(background, 128)
])

rng.shuffle(selected)

np.save(DATA / "x_train_stratified.npy", x[selected])
np.save(DATA / "y_train_stratified.npy", y[selected])

print("\nStratified dataset created.")
print("Total patches:", len(selected))
print("Thin samples:", 64)
print("Medium samples:", 64)
print("Large samples:", 64)
print("Background samples:", 128)
print("Unique original patches:", len(np.unique(selected)))
print("Saved x_train_stratified.npy and y_train_stratified.npy")
