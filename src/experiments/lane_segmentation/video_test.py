import tensorflow as tf
import numpy as np
import cv2 as cv
from src.experiments.lane_segmentation.lane_net import build_lane_net
import os

lane_net = build_lane_net()
lane_net.load_weights("checkpoints/best_lane_net.weights.h5")

os.makedirs("lane_seg_test_video", exist_ok=True)

out = cv.VideoWriter(
    "lane_seg_test_video/video.mp4",
    fourcc=cv.VideoWriter.fourcc(*'avc1'),
    fps=60.0,
    frameSize=(320,128),
    isColor=False
)

cap = cv.VideoCapture("vae_data/2017_0113_123356_004.mp4")

while True:
    ret, frame = cap.read()
    if not ret: break

    frame = cv.resize(frame, (160,128))
    frame = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
    inp = frame[np.newaxis, :].astype(np.float32) / 255.0
    l_map = lane_net(inp)
    l_map = tf.math.sigmoid(l_map) 
    l_map = (np.array(l_map)[0, :, :, 0] * 255).astype(np.uint8)
    gray = frame if frame.ndim == 2 else cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    merged = np.hstack([gray, l_map])

    out.write(merged)

cap.release()
out.release()