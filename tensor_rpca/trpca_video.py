"""
Runs a TRPCA on a single patch to get background.
"""

import torch
import cv2
import os 
import numpy as np
from tensor_rpca.tensor_rpca import TRPCA

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TRPCA = TRPCA()

# --- 1. MODEL SETUP ---
NUM_FRAMES = 30
INTERVAL = 3
SPAN = (NUM_FRAMES - 1) * INTERVAL + 1

clip_name = "clip_019_d_patch_19041"
input_patch = f"virat/for_test/002"
output_dir = f"output/virat"

os.makedirs(output_dir, exist_ok=True)

images = sorted(os.listdir(input_patch))[:SPAN:INTERVAL]
original_image = None

flattened_frames = []
for i, file in enumerate(images):
    img = cv2.imread(os.path.join(input_patch, file), cv2.IMREAD_GRAYSCALE)
    display_image = cv2.resize(img, (512, 512), interpolation=cv2.INTER_AREA)
    cv2.imwrite(f"{output_dir}/frame_{i}.jpg", display_image)
    img = cv2.resize(img, (512, 512))
    tensor_img = torch.from_numpy(img).float() / 255.0
    flattened_frames.append(tensor_img)

# Create the Observation Matrix O
flattened_frames = np.array(flattened_frames)
flattened_frames = np.transpose(flattened_frames, (1, 2, 0))
O_matrix = torch.from_numpy(flattened_frames)
O_matrix = O_matrix.to(device) 

B, F = TRPCA.ADMM(O_matrix)

for i in range(5):
    F_extracted = F[:, :, i].detach().cpu().numpy()
    F_abs = np.abs(F_extracted)
    F_img = np.clip(F_abs * 255.0, 0, 255).astype(np.uint8)
    cv2.imwrite(f"{output_dir}/foreground_{i}.jpg", F_img)

    
    B_extracted = B[:, :, i].detach().cpu().numpy()
    B_img = np.clip(B_extracted * 255.0, 0, 255).astype(np.uint8)
    cv2.imwrite(f"{output_dir}/background_{i}.jpg", B_img)

# reshaped = F[:, -1].reshape((512, 512))
# heatmap_array = reshaped.detach().cpu().numpy()

# clipped_image = np.clip(heatmap_array, a_min=0.0, a_max=1.0)
# clipped_image = (clipped_image * 255).astype(np.uint8)
# cv2.imwrite(f"{output_dir}/foreground.jpg", clipped_image)

# background = B[:, -1].reshape((512, 512))
# bmap_array = background.detach().cpu().numpy()

# blipped = np.clip(bmap_array, a_min=0.0, a_max=1.0)
# blipped = (blipped * 255).astype(np.uint8)
# cv2.imwrite(f"{output_dir}/background.jpg", blipped)

# Post processing
# edited_image = binarizer(clipped_image, 3)
# edited_image = closer(edited_image, 2)
# cv2.imwrite(f"{output_dir}/edited_foreground.jpg", edited_image)

# contours, _ = cv2.findContours(edited_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
# detections = []

# for contour in contours:
#     x, y, w, h = cv2.boundingRect(contour)
#     detections.append([x, y, x+w, y+h])

# print(detections[:5])

# detections = np.array(detections) if len(detections) > 0 else np.empty((0, 4))
# track_bbs_ids = mot_tracker.update(detections)

# print(track_bbs_ids[:5])

# for tracked_object in track_bbs_ids:
#     x1, y1, x2, y2 = map(int, tracked_object[:4])
#     cv2.rectangle(display_image, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 1)

# cv2.imwrite(f"{output_dir}/final.jpg", display_image)
