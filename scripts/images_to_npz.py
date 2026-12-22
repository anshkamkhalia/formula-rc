import os
import cv2 as cv
import numpy as np

EXTS = {".png", ".jpg", ".jpeg", ".bmp"}

for mode in ("sim", "real"):
    img_dir = f"vae_data/vae_{mode}"
    files = sorted(f for f in os.listdir(img_dir) if os.path.splitext(f)[1].lower() in EXTS)

    imgs = []
    for f in files:
        img = cv.imread(os.path.join(img_dir, f))
        if img is None:
            print(f"skip (unreadable): {f}")
            continue
        if img.shape[:2] != (120, 160):
            img = cv.resize(img, (160, 120), interpolation=cv.INTER_AREA)
        imgs.append(cv.cvtColor(img, cv.COLOR_BGR2RGB))

    data = np.stack(imgs).astype(np.uint8)
    os.makedirs("vae_data/npzs", exist_ok=True)
    np.save(f"vae_data/npzs/{mode}.npy", data)
    print(f"{mode}: saved {data.shape}")