import tensorflow as tf
import os
from src.super.bc_trainer_super import BCTrainerSuper
import numpy as np
from src.super.latent_driver import build_latent_driver
from src.experiments.vae.vae.vae import VAE

class BCTrainVAE(BCTrainerSuper):

    def __init__(self, input_shape, model):
        super().__init__(input_shape, model)
        self.vae = VAE()
        self.vae((tf.zeros((2, 120, 160, 3)), tf.constant([0, 1])), training=False)
        self.vae.load_weights("checkpoints/vae.weights.h5")

    def process_obs(self, arr):
        input_arr = np.asarray(arr, dtype=np.float32) / 255.0
        mu = self.vae.encode(input_arr)[0]
        return np.asarray(mu)[0]

if __name__ == "__main__":
    model = build_latent_driver(input_shape=(6, 64))
    if os.path.exists("checkpoints/best_bc_vae.weights.h5"):
        model.load_weights("checkpoints/best_bc_vae.weights.h5")
        print("loading weights")
    else:
        print("loading new")
    train = BCTrainVAE(input_shape=(6, 64), model=model)
    train.train(method="vae")