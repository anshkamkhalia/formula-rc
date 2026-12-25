import tensorflow as tf
import os
from src.super.bc_trainer_super import BCTrainerSuper
import numpy as np
from src.super.driver import build_driver
from src.experiments.lane_segmentation.lane_net import build_lane_net
import cv2 as cv

class BCTrainLaneSeg(BCTrainerSuper):

    def __init__(self, input_shape, model):
        super().__init__(input_shape, model)
        self.lane_net = build_lane_net()
        self.lane_net.load_weights("checkpoints/lane_net.weights.h5")

    def process_obs(self, frame):

        frame = np.squeeze(frame, axis=0)              
        frame = cv.resize(frame, (160,128))
        inp = frame[np.newaxis, :].astype(np.float32) / 255.0
        l_map = self.lane_net(inp)
        l_map = tf.math.sigmoid(l_map) 
        l_map = (np.array(l_map)[0, :, :, 0] * 255).astype(np.uint8)
        return l_map[..., np.newaxis]  # (128, 160, 1)

if __name__ == "__main__":
    model = build_driver(input_shape=(128, 160, 6))
    if os.path.exists("checkpoints/best_bc_lane_segmentation.weights.h5"):
        model.load_weights("checkpoints/best_bc_lane_segmentation.weights.h5")
        print("loading weights")
    else:
        print("loading new")
    train = BCTrainLaneSeg(input_shape=(128, 160, 6), model=model)
    train.train(method="lane_segmentation")