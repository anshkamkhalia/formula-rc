from pathlib import Path
import cv2
import numpy as np

data = np.load("calib/ssd_calib.npz")
K = next(data[k] for k in ("mtx", "K", "camera_matrix", "cameraMatrix") if k in data)
D = next(data[k] for k in ("dist", "D", "dist_coeffs", "distCoeffs") if k in data)

for path in sorted(Path("vae_data/vae_real").iterdir()):
    if path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}:
        continue
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        continue
    img = cv2.undistort(img, K, D)
    img = cv2.resize(img, (160,120))
    cv2.imwrite(str(path), img)