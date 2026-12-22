import os
import cv2 as cv
import numpy as np
import tensorflow as tf
from src.experiments.vae.vae.vae import VAE

SIM_PATH = "vae_data/npzs/sim.npy"
REAL_PATH = "vae_data/npzs/real.npy"
WEIGHTS_PATH = "checkpoints/vae.weights.h5"
VAL_FRAC = 0.05
N_RECON_SAMPLES = 8
HALF = 64
RECON_DIR = "vae_recons"
os.makedirs(RECON_DIR, exist_ok=True)

rng = np.random.default_rng(42)

def load_val(path):
    data = np.load(path, mmap_mode="r")
    idx = rng.permutation(len(data))
    n_val = max(1, int(len(data) * VAL_FRAC))
    val = np.asarray(data[idx[:n_val]])
    del data
    return val

sim_val = load_val(SIM_PATH)
real_val = load_val(REAL_PATH)
n_recon = min(N_RECON_SAMPLES, len(sim_val), len(real_val))
recon_sim_idx = rng.choice(len(sim_val), size=n_recon, replace=False)
recon_real_idx = rng.choice(len(real_val), size=n_recon, replace=False)
print(f"sim val: {len(sim_val)} | real val: {len(real_val)}")

def to_float(x):
    return tf.cast(x, tf.float32) / 255.0

def to_uint8(x):
    return np.clip(x.numpy() * 255.0, 0, 255).astype(np.uint8)

def batch_with_domains(xs, xr):
    x = tf.concat([xs, xr], axis=0)
    d = tf.concat([tf.zeros(tf.shape(xs)[:1], tf.int32),
                   tf.ones(tf.shape(xr)[:1], tf.int32)], axis=0)
    return x, d

vae = VAE()
vae((tf.zeros((2, 120, 160, 3)), tf.constant([0, 1])), training=False)
vae.load_weights(WEIGHTS_PATH)

def log_reconstructions(tag="test"):
    # rows: sim orig, sim->sim, sim->real, real orig, real->real, real->sim
    rows = []
    for orig, src in ((sim_val[recon_sim_idx], 0), (real_val[recon_real_idx], 1)):
        mu, _ = vae.encode(to_float(orig), training=False)
        same = vae.decode(mu, tf.fill([n_recon], src), training=False)
        cross = vae.decode(mu, tf.fill([n_recon], 1 - src), training=False)
        rows += [orig, to_uint8(same), to_uint8(cross)]

    grid = np.concatenate([np.concatenate(list(r), axis=1) for r in rows], axis=0)
    path = os.path.join(RECON_DIR, f"{tag}.png")
    cv.imwrite(path, cv.cvtColor(grid, cv.COLOR_BGR2RGB))
    print(f"saved reconstructions to {path}")

if __name__ == "__main__":
    log_reconstructions("best_checkpoint")