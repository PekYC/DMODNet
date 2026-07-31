import cv2
import numpy as np
import os
from components.amfd import amfd
from components.binarizer import binarizer

image_folder = "data/detect_voc/car/JPEGImages"
number_of_frames = 260
threshold_factor = 4

output = []

prev_frame = cv2.imread(os.path.join(image_folder, f"{1:>06}.jpg"))
curr_frame = cv2.imread(os.path.join(image_folder, f"{2:>06}.jpg"))

for i in range(2, number_of_frames):
    next_frame = cv2.imread(os.path.join(image_folder, f"{i+1:>06}.jpg"))

    prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
    curr_gray = cv2.cvtColor(curr_frame, cv2.COLOR_BGR2GRAY)
    next_gray = cv2.cvtColor(next_frame, cv2.COLOR_BGR2GRAY)

    frame = amfd(prev_gray, curr_gray, next_gray)

    # Binarization
    frame = binarizer(frame, threshold_factor)
    
    # Opening — Eroding and Closing
    kernel = np.ones((2, 2), np.uint8)

    eroded = cv2.erode(frame, kernel, iterations=1)
    frame = cv2.dilate(eroded, kernel, iterations=1)

    # Saving
    os.makedirs("amfd_erode", exist_ok=True)
    save_path = os.path.join("amfd_erode", f"{i:>06}.jpg")
    frame = cv2.resize(frame, (1024, 1024))
    print(f"Saved {i}.jpg")
    cv2.imwrite(save_path, frame)

    prev_frame = curr_frame
    curr_frame = next_frame

