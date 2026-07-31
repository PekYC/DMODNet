import numpy as np

def contraster(frame, pivot, scale):
    frame = frame.astype(np.float32)
    scaled_frame = scale * (frame - pivot) + pivot
    output = np.clip(scaled_frame, 0, 255).astype(np.uint8)

    return output
    