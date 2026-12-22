import cv2 as cv
import numpy as np
import os

out_dir = "vae_data/vae_real"
input_vid = "vae_data/2017_0113_123356_004.mp4"
os.makedirs(out_dir, exist_ok=True)

cap = cv.VideoCapture(input_vid)
i = 0
while True:
    ret, frame = cap.read()
    if not ret: break

    cv.imwrite(os.path.join(out_dir, f"frame_real_{i}.jpeg"), frame)
    i += 1