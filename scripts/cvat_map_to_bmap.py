from pathlib import Path
import numpy as np
from PIL import Image

masks = Path("lane_seg_data/lane_sim/masks")

files = sorted(masks.rglob("*.png"))
if not files:
    raise SystemExit(f"No PNGs found in {masks.resolve()}")

for p in files:
    with Image.open(p) as im:
        rgb = np.array(im.convert("RGB"))
    mask = rgb.any(axis=2).astype(np.uint8)
    Image.fromarray(mask).save(p)
    if not mask.any():
        print("empty mask:", p.name)

print(f"converted {len(files)} masks")