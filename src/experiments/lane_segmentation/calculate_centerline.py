import numpy as np
import cv2 as cv
import os

MASK_DIR = "lane_seg_data/lane_real/masks"

def get_centerline(mask, degree=2, min_rows=10):
    ys, centers = [], []
    for y in range(mask.shape[0]):
        xs = np.flatnonzero(mask[y])
        if xs.size:
            ys.append(y)
            centers.append((xs[0] + xs[-1]) / 2)

    if len(ys) < max(min_rows, degree + 1):
        return None

    coeffs = np.polyfit(ys, centers, degree)

    y_fit = np.arange(ys[0], ys[-1] + 1)
    x_fit = np.polyval(coeffs, y_fit)
    x_fit = np.clip(x_fit, 0, mask.shape[1] - 1)

    return np.column_stack((np.rint(x_fit), y_fit)).astype(np.int32)

for name in sorted(os.listdir(MASK_DIR)):
    mask = cv.imread(os.path.join(MASK_DIR, name), cv.IMREAD_GRAYSCALE)
    if mask is None:
        continue

    mask = cv.resize(mask, (160, 128))
    mask = np.where(mask > 0, 255, 0).astype(np.uint8)

    vis = cv.cvtColor(mask, cv.COLOR_GRAY2BGR)
    centerline = get_centerline(mask)
    if centerline is not None:
        cv.polylines(vis, [centerline.reshape(-1, 1, 2)], False, (255, 0, 0), 2)

    cv.imshow("centerline", cv.resize(vis, None, fx=4, fy=4,))
    if cv.waitKey(0) & 0xFF == ord("q"):
        break

cv.destroyAllWindows()