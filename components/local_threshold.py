import numpy as np
import cv2

def local_threshold(frame, window_size, k=2):
    local_mean = cv2.blur(frame, (window_size, window_size))
    local_mean_square = cv2.blur(frame ** 2, (window_size, window_size))
    local_var = local_mean_square - (local_mean ** k)
    local_std = np.sqrt(np.maximum(local_var, 0))

    outlier_mask = frame > (local_mean + 2.5 * local_std)

    result = np.zeros_like(frame)
    result[outlier_mask] = frame[outlier_mask]

    return result