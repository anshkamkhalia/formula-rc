import os
import numpy as np

data_path = "bc_data"
out_path = os.path.join(data_path, "merged.npz")
tmp_path = out_path + ".tmp"

frames, speeds, actions = [], [], []
inputs = []

for file in sorted(os.listdir(data_path)):
    if not file.endswith(".npz"):
        continue
    path = os.path.join(data_path, file)
    with np.load(path) as d:
        f = d["frames"]
        n = f.shape[0]
        if f.shape[1:] == (6, 120, 160, 3):
            f = np.moveaxis(f, 1, 3).reshape(n, 120, 160, 18)
        elif f.shape[1:] != (120, 160, 18):
            raise ValueError(f"{file}: unexpected frames shape {f.shape}")
        frames.append(f.astype(np.uint8))
        speeds.append(d["speeds"].astype(np.float32))
        actions.append(d["actions"].astype(np.float32))
    inputs.append(path)
    print(f"{file}: {n} samples")

assert inputs, f"no npz files in {data_path}"

frames = np.concatenate(frames)
speeds = np.concatenate(speeds)
actions = np.concatenate(actions)
print(frames.shape, speeds.shape, actions.shape)

with open(tmp_path, "wb") as fh:
    np.savez(fh, frames=frames, speeds=speeds, actions=actions)
os.replace(tmp_path, out_path)


for path in inputs:
    if os.path.abspath(path) != os.path.abspath(out_path):
        os.remove(path)

print(f"wrote {frames.shape[0]} samples to {out_path}")