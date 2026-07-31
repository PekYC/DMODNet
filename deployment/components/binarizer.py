import numpy as np

def binarizer(frame, k):
    global_mean = np.mean(frame)
    global_std = np.std(frame)

    threshold = global_mean + k * global_std

    output = (frame > threshold).astype(np.uint8) * 255

    return output