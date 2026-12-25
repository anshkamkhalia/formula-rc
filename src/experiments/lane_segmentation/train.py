import os
import cv2 as cv
import numpy as np
import tensorflow as tf
from src.experiments.lane_segmentation.lane_net import build_lane_net
from src.experiments.lane_segmentation.loss import bce_dice_loss

# training hyperparams
EPOCHS = 150
LR = 2e-4
BATCH = 8
VAL_SPLIT = 0.1
SEED = 42

SIM_DIR = "lane_seg_data/lane_sim"
REAL_DIR = "lane_seg_data/lane_real"

img_size = (160,128)

def load_samples(root):
    images, masks = [], []
    for name in sorted(os.listdir(f"{root}/images")):
        if not name.endswith(".png"):
            continue

        img = cv.imread(f"{root}/images/{name}")
        mask = cv.imread(f"{root}/masks/{name}", cv.IMREAD_GRAYSCALE)

        img, mask = cv.resize(img, img_size), cv.resize(mask, img_size)

        if img is None or mask is None:
            raise FileNotFoundError(f"missing/unreadable image or mask: {root}, {name}")

        img = cv.cvtColor(img, cv.COLOR_BGR2RGB)
        images.append(img.astype(np.float32) / 255.0)
        masks.append((mask > 0).astype(np.float32)[..., None])
    return images, masks

# load data
sim_X, sim_y = load_samples(SIM_DIR)
real_X, real_y = load_samples(REAL_DIR)
X = np.stack(sim_X + real_X)
y = np.stack(sim_y + real_y)

# shuffle before validation_split
perm = np.random.default_rng(SEED).permutation(len(X))
X, y = X[perm], y[perm]

print(f"sim: {len(sim_X)}, real: {len(real_X)}, X: {X.shape}, y: {y.shape}")
print(f"lane pixel fraction: {y.mean():.4f}")

# model
lane = build_lane_net()
if os.path.exists("checkpoints/best_lane_net.weights.h5"):
    print("\n\nloading checkpoing\n\n")
    lane.load_weights("checkpoints/best_lane_net.weights.h5")

lane.compile(
    optimizer=tf.keras.optimizers.Adam(LR),
    loss=bce_dice_loss,
    metrics=[tf.keras.metrics.BinaryIoU(target_class_ids=[1], name="lane_iou")],
)

# fit
lane.fit(
    X,
    y,
    batch_size=BATCH,
    validation_split=VAL_SPLIT,
    epochs=EPOCHS,
    callbacks=[
        tf.keras.callbacks.ModelCheckpoint("checkpoints/best_lane_net.weights.h5", save_best_only=True, save_weights_only=True, monitor="val_lane_iou", mode="max"),
    ],
)