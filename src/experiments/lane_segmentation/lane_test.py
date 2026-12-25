import tensorflow as tf
import numpy as np
import cv2 as cv
from src.experiments.lane_segmentation.lane_net import build_lane_net
import os

lane_net = build_lane_net()
lane_net.load_weights("checkpoints/best_lane_net.weights.h5")

# no labels for this data
sim = "vae_data/vae_sim" 
real = "vae_data/vae_real"
sim_imgs = [f for f in os.listdir(sim) if f.endswith(".jpeg")]
real_imgs = [f for f in os.listdir(real) if f.endswith(".jpeg")]

def next_img():
    domain = np.random.choice(["real"]) # label
    if domain == "real":
        img_pth = np.random.choice(real_imgs)
        img = cv.imread(os.path.join(real, img_pth))
        frame = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
        img = cv.resize(img, (160,128))
        inp = img[np.newaxis, :].astype(np.float32) / 255.0
        l_map = lane_net(inp)
        l_map = tf.math.sigmoid(l_map) 
        l_map = (np.array(l_map)[0, :, :, 0] * 255).astype(np.uint8)
        gray = img if img.ndim == 2 else cv.cvtColor(img, cv.COLOR_BGR2GRAY)
        merged = np.hstack([gray, l_map])

        return merged, domain

    else:
        img_pth = np.random.choice(sim_imgs)
        img = cv.imread(os.path.join(sim, img_pth))
        frame = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
        img = cv.resize(img, (160,128))
        inp = img[np.newaxis, :].astype(np.float32) / 255.0
        l_map = lane_net(inp)
        l_map = tf.math.sigmoid(l_map) 
        l_map = (np.array(l_map)[0, :, :, 0] * 255).astype(np.uint8)
        gray = img if img.ndim == 2 else cv.cvtColor(img, cv.COLOR_BGR2GRAY)
        merged = np.hstack([gray, l_map])
        
        return merged, domain

while True:
    display, domain = next_img()
    cv.imshow("domain", display)
    cv.waitKey(0)

