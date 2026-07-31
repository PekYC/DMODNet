import numpy as np
import cv2
import os
from components.rpca import robust_pca
from components.local_threshold import local_threshold
from components.contraster import contraster
from components.binarizer import binarizer

input_folder = "rpca_raw"

images = sorted([img for img in os.listdir(input_folder) if img.endswith(".jpg")])

for image in images:
    frame = cv2.imread(os.path.join(input_folder, image), cv2.IMREAD_GRAYSCALE)

    frame = local_threshold(frame, 25)
    frame = contraster(frame, 50, 2)
    output_image = binarizer(frame, 20)

    # output_image = cv2.imread(os.path.join(input_folder, image), cv2.IMREAD_COLOR)

    # contours, hierarchy = cv2.findContours(frame, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # min_size = 5
    # for contour in contours:
    #     x, y, w, h = cv2.boundingRect(contour)

    #     center_x = x + (w // 2)
    #     center_y = y + (h // 2)

    #     w = max(w, min_size)
    #     h = max(h, min_size)

    #     new_x = center_x - (w // 2)
    #     new_y = center_y - (h // 2)
    #     cv2.rectangle(output_image, (new_x*2, new_y*2), (new_x*2+w, new_y*2+h), (0, 0, 255), 1)

    os.makedirs("rpca_binarised", exist_ok=True)
    save_path = os.path.join("rpca_binarised", image)
    output_image = cv2.resize(output_image, (1024, 1024))
    cv2.imwrite(save_path, output_image)