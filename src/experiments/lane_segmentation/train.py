import tensorflow as tf
from src.experiments.lane_segmentation.lane_net import build_lane_net
import os
import cv2 as cv

# training hyperparams
EPOCHS = 100
LR = 1e-4
BATCH = 32
SHUFFLE = True
VAL_SPLIT = 0.1

lane = build_lane_net() # load model
lane.compile(
    optimizer=tf.keras.optimizers.Adam(LR),
    loss=tf.keras.losses.BinaryFocalCrossentropy,
)

# load data
X = []
y = []
dir = "lane_seg_data"
X_files = os.listdir(os.path.join(dir, "X"))
y_files = os.listdir(os.path.join(dir, "y"))
for x_img,y_img in zip(X_files, y_files):
    x_i = cv.imread(f"{dir}/{x_img}")
    y_i = cv.imread(f"{dir}/{y_img}")
    X.append(x_i)
    y.append(y_i)

# fit
lane.fit(
    X,
    y,
    batch_size=BATCH,
    shuffle=SHUFFLE,
    validation_split=VAL_SPLIT,
    epochs=EPOCHS,
)
    
