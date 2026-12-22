import math
import os

import cv2 as cv
import numpy as np
import tensorflow as tf
from tqdm import tqdm

from src.experiments.vae.vae.vae import VAE

SIM_PATH = "vae_data/npzs/sim.npy"
REAL_PATH = "vae_data/npzs/real.npy"

# configs
BATCH_SIZE = 128 # half sim, half real
HALF = BATCH_SIZE // 2
EPOCHS = 100
LR = 1e-3
VAL_FRAC = 0.05
RECONSTRUCTION_LOG_EPOCHS = 3
N_RECON_SAMPLES = 8
RECON_DIR = "vae_recons"
CKPT_DIR = "checkpoints"
WARMUP_EPOCHS = 10 # ramps both beta and mmd weight
BETA_TARGET = 0.1
LAMBDA_MMD = 500.0

os.makedirs(RECON_DIR, exist_ok=True)
os.makedirs(CKPT_DIR, exist_ok=True)
AUTOTUNE = tf.data.AUTOTUNE

rng = np.random.default_rng(42)

def split(data):
    idx = rng.permutation(len(data))
    n_val = max(1, int(len(data) * VAL_FRAC))
    return data[idx[n_val:]], data[idx[:n_val]]

sim_train, sim_val = split(np.load(SIM_PATH))
real_train, real_val = split(np.load(REAL_PATH))
print(f"sim: {len(sim_train)} train / {len(sim_val)} val | real: {len(real_train)} train / {len(real_val)} val")
for name, arr in (("sim", sim_train), ("real", real_train)):
    print(name, arr.dtype, arr.shape, arr.min(), arr.max())

n_train_batches = math.ceil(max(len(sim_train), len(real_train)) / HALF)
n_val_batches = math.ceil(max(len(sim_val), len(real_val)) / HALF)
WARMUP_STEPS = WARMUP_EPOCHS * n_train_batches

n_recon = min(N_RECON_SAMPLES, len(sim_val), len(real_val))
recon_sim_idx = rng.choice(len(sim_val), size=n_recon, replace=False)
recon_real_idx = rng.choice(len(real_val), size=n_recon, replace=False)

vae = VAE()
optimizer = tf.keras.optimizers.Adam(LR)
beta = tf.Variable(0.0, trainable=False, name="scheduled_beta")
mmd_weight = tf.Variable(0.0, trainable=False, name="scheduled_mmd")
vae((tf.zeros((2, 120, 160, 3)), tf.constant([0, 1])), training=False)
optimizer.build(vae.trainable_variables)

def to_float(x):
    return tf.cast(x, tf.float32) / 255.0

def to_uint8(x):
    return np.clip(x.numpy() * 255.0, 0, 255).astype(np.uint8)

def mmd_rbf(a, b, bandwidths=(0.25, 0.5, 1.0, 2.0, 4.0)):
    dim = tf.cast(tf.shape(a)[1], tf.float32)

    def kernel(x, y):
        d = tf.reduce_sum(tf.square(x[:, None, :] - y[None, :, :]), axis=-1) / dim
        return tf.add_n([tf.exp(-d / (2.0 * s * s)) for s in bandwidths])

    return (tf.reduce_mean(kernel(a, a)) + tf.reduce_mean(kernel(b, b))
            - 2.0 * tf.reduce_mean(kernel(a, b)))

def loss_fn(x, recon, mu, logvar, beta_w, mmd_w):
    recon_loss = tf.reduce_mean(tf.reduce_sum(tf.square(x - recon), axis=[1, 2, 3]))
    kl_loss = tf.reduce_mean(-0.5 * tf.reduce_sum(1.0 + logvar - tf.square(mu) - tf.exp(logvar), axis=1))

    mu_sim, mu_real = tf.split(mu, 2, axis=0)
    mmd = mmd_rbf(mu_sim, mu_real)

    total = recon_loss + beta_w * kl_loss + mmd_w * LAMBDA_MMD * mmd
    return total, recon_loss, kl_loss, mmd

def make_ds(sim, real, shuffle):
    def branch(arr):
        ds = tf.data.Dataset.from_tensor_slices(arr)
        if shuffle:
            ds = ds.shuffle(len(arr), reshuffle_each_iteration=True)
        return ds.repeat().batch(HALF, drop_remainder=True)

    return (tf.data.Dataset.zip((branch(sim), branch(real)))
            .map(lambda s, r: (to_float(s), to_float(r)), num_parallel_calls=AUTOTUNE)
            .prefetch(AUTOTUNE))

train_iter = iter(make_ds(sim_train, real_train, shuffle=True))
val_ds = make_ds(sim_val, real_val, shuffle=False).take(n_val_batches)

METRICS = ["loss", "recon", "kl", "mmd"]
train_m = {k: tf.keras.metrics.Mean() for k in METRICS}
val_m = {k: tf.keras.metrics.Mean() for k in METRICS}

def batch_with_domains(xs, xr):
    x = tf.concat([xs, xr], axis=0)
    d = tf.concat([tf.zeros(tf.shape(xs)[:1], tf.int32), tf.ones(tf.shape(xr)[:1], tf.int32)], axis=0)
    return x, d

@tf.function
def train_step(xs, xr):
    x, d = batch_with_domains(xs, xr)
    with tf.GradientTape() as tape:
        recon, mu, logvar = vae((x, d), training=True)
        vals = loss_fn(x, recon, mu, logvar, beta, mmd_weight)
    grads = tape.gradient(vals[0], vae.trainable_variables)
    optimizer.apply_gradients(zip(grads, vae.trainable_variables))
    for k, v in zip(METRICS, vals):
        train_m[k].update_state(v)

@tf.function
def val_step(xs, xr):
    # fixed full weights so val loss is comparable across epochs
    x, d = batch_with_domains(xs, xr)
    recon, mu, logvar = vae((x, d), training=False)
    vals = loss_fn(x, recon, mu, logvar, BETA_TARGET, 1.0)
    for k, v in zip(METRICS, vals):
        val_m[k].update_state(v)

def log_reconstructions(epoch):
    rows = []
    for orig, src in ((sim_val[recon_sim_idx], 0), (real_val[recon_real_idx], 1)):
        mu, _ = vae.encode(to_float(orig), training=False)
        same = vae.decode(mu, tf.fill([n_recon], src), training=False)
        cross = vae.decode(mu, tf.fill([n_recon], 1 - src), training=False)
        rows += [orig, to_uint8(same), to_uint8(cross)]

    grid = np.concatenate([np.concatenate(list(r), axis=1) for r in rows], axis=0)
    path = os.path.join(RECON_DIR, f"epoch_{epoch + 1:03d}.png")
    cv.imwrite(path, cv.cvtColor(grid, cv.COLOR_BGR2RGB))
    tqdm.write(f"saved reconstructions to {path}")

def fmt(m):
    r = {k: float(v.result()) for k, v in m.items()}
    return f"{r['loss']:.2f} (recon {r['recon']:.2f}, kl {r['kl']:.2f}, mmd {r['mmd']:.4f})"

best_val = float("inf")
global_step = 0

for epoch in range(EPOCHS):
    for m in (*train_m.values(), *val_m.values()):
        m.reset_state()

    pbar = tqdm(range(n_train_batches), desc=f"epoch {epoch + 1}/{EPOCHS}", unit="batch")
    for step in pbar:
        ramp = min(1.0, global_step / WARMUP_STEPS)
        beta.assign(BETA_TARGET * ramp)
        mmd_weight.assign(ramp)

        xs, xr = next(train_iter)
        train_step(xs, xr)
        global_step += 1

        if step % 10 == 0:
            pbar.set_postfix(loss=f"{train_m['loss'].result():.1f}",
                             recon=f"{train_m['recon'].result():.1f}",
                             mmd=f"{train_m['mmd'].result():.4f}")

    for xs, xr in tqdm(val_ds, total=n_val_batches, desc="  val", unit="batch", leave=False):
        val_step(xs, xr)

    if epoch % RECONSTRUCTION_LOG_EPOCHS == 0 or epoch == EPOCHS - 1:
        log_reconstructions(epoch)

    tqdm.write(f"epoch {epoch + 1}/{EPOCHS} | train {fmt(train_m)} | val {fmt(val_m)}")

    if val_m["loss"].result() < best_val:
        best_val = float(val_m["loss"].result())
        vae.save_weights(os.path.join(CKPT_DIR, "vae_best.weights.h5"))