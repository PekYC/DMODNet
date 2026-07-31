"""
Compares two folders of binary masks and highlights the 
tp, fp, and fn in a new image folder.
"""

import os
import cv2
import numpy as np

gt_folder = ""
pred_folder = ""
output_folder = ""

gt_images = sorted(os.listdir(gt_folder))
pred_images = sorted(os.listdir(pred_folder))

for gt_path, pred_path in zip(gt_images, pred_images):
    gt_image = cv2.imread(os.path.join(gt_folder, gt_path), cv2.IMREAD_GRAYSCALE)
    pred_image = cv2.imread(os.path.join(pred_folder, pred_path), cv2.IMREAD_GRAYSCALE)

    gt_mask = gt_image > 127
    pred_mask = pred_image > 127

    true_positive = pred_mask & gt_mask
    false_positive = pred_mask & ~gt_mask
    false_negative = gt_mask & ~pred_mask

    output_image = np.zeros((*gt_image.shape, 3), dtype=np.uint8)

    output_image[false_positive] = [255, 0, 0]
    output_image[false_negative] = [0, 0, 255]
    output_image[true_positive] = [0, 255, 0]

    # Save the new drawn image
    cv2.imwrite(os.path.join(output_folder, pred_path), output_image)
    print(f"Processed and saved: {pred_path}")
