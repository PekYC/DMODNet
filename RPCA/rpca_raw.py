import numpy as np
import cv2
import os
from components.rpca import robust_pca
from components.local_threshold import local_threshold
from components.contraster import contraster
from components.binarizer import binarizer

image_folder = "data/detect_voc/car/JPEGImages"
number_of_frames = 260
frequency_factor = 4
N = number_of_frames // (10 * frequency_factor)
matrix_size = number_of_frames // N

original_shape = None
for i in range(N):
    frames = []
    for j in range(1, matrix_size+1):
        img_path = os.path.join(image_folder, f"{j+i*matrix_size:>06}.jpg")
        frame = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        frame = cv2.resize(frame, (frame.shape[1] // 2, frame.shape[0] // 2))

        if original_shape is None:
            original_shape = frame.shape

        # Flattening video to single column and combining
        frames.append(frame.flatten())

    V = np.column_stack(frames).astype(np.float32)

    B, F = robust_pca(V)

    for j in range(matrix_size):
        foreground_frame = F[:, j].reshape(original_shape)
        foreground_frame = np.abs(foreground_frame)

        output_image = cv2.resize(foreground_frame, (1024, 1024))

        os.makedirs("rpca_raw", exist_ok=True)
        global_frame_num = j + (i * matrix_size) + 1
        save_path = os.path.join("rpca_raw", f"{global_frame_num:>06}.jpg")
        
        print(f"Saved {global_frame_num:>06}.jpg")
        cv2.imwrite(save_path, output_image)