import os
import cv2 as cv

img_name_dir = "lane_seg_data/lane_sim/masks"
names = [f for f in os.listdir(img_name_dir) if f.endswith(".png")]
out_dir = "lane_seg_data/lane_sim/images"
lib_dir = "vae_data/vae_sim"

os.makedirs(out_dir, exist_ok=True)

for name in names:
    read_name = name.replace(".png", ".jpeg")
    img = cv.imread(f"{lib_dir}/{read_name}")
    cv.imwrite(f"{out_dir}/{name}", img)