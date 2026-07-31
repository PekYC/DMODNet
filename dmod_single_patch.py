"""
Runs a DMOD model on a single patch to get background.
"""

import torch
import cv2
import os 
import numpy as np
from main import natural_sort_key, DMODNet
from components.sort import Sort
from components.binarizer import binarizer
from components.morpher import closer, opener
from components.local_threshold import local_threshold
from components.contraster import contraster

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- 1. MODEL SETUP ---
NUM_ITERATIONS = 10
NUM_FRAMES = 10
INTERVAL = 2
SPAN = (NUM_FRAMES - 1) * INTERVAL + 1

model = DMODNet(num_iterations=NUM_ITERATIONS, evaluation=True, return_all=False, return_background=True)
model_weights_path = f"dmodnet_{NUM_ITERATIONS}_{NUM_FRAMES}_{INTERVAL}_new_lr_50.pth"
state_dict = torch.load(model_weights_path, map_location=device)
model.load_state_dict(state_dict)
model.to(device)
model.eval()

mot_tracker = Sort(max_age=5, min_hits=5, iou_threshold=0.1)

clip_name = "clip_019_d_patch_19041"
# input_patch = f"virat/for_test/001"
# output_dir = f"output/virat/001"
input_patch = f"dataset/train/Split_Inputs/019"
output_dir = f"output/dmod_processed/019_interpolate"

os.makedirs(output_dir, exist_ok=True)

images = sorted(os.listdir(input_patch))[:SPAN:INTERVAL]
original_image = None

flattened_frames = []
for i, file in enumerate(images):
    img = cv2.imread(os.path.join(input_patch, file), cv2.IMREAD_GRAYSCALE)
    img = cv2.resize(img, (512, 512))
    if i == NUM_FRAMES-1:
        cv2.imwrite(f"{output_dir}/0frame_{i}.jpg", img)
    display_image = cv2.imread(os.path.join(input_patch, file), cv2.IMREAD_COLOR)
    display_image = cv2.resize(display_image, (512, 512))
    tensor_img = torch.from_numpy(img).float() / 255.0
    flattened = tensor_img.view(-1, 1)
    flattened_frames.append(flattened)

# Create the Observation Matrix O
O_matrix = torch.cat(flattened_frames, dim=1)
O_matrix = O_matrix.unsqueeze(0) 
O_matrix = O_matrix.to(device) 

with torch.no_grad():
    background, foreground = model(O_matrix)

reshaped = background.view(-1, 1, 512, 512)
raw_heatmap = reshaped.squeeze()
heatmap_array = raw_heatmap.detach().cpu().numpy()

clipped_image = np.clip(heatmap_array, a_min=0.0, a_max=1.0)
clipped_image = (clipped_image * 255).astype(np.uint8)
cv2.imwrite(f"{output_dir}/1background.jpg", clipped_image)


# ========= Post processing ================
reshaped = foreground.view(-1, 1, 512, 512)
raw_heatmap = reshaped.squeeze()
heatmap_array = raw_heatmap.detach().cpu().numpy()

clipped_image = np.clip(heatmap_array, a_min=0.0, a_max=1.0)
clipped_image = (clipped_image * 255).astype(np.uint8)
cv2.imwrite(f"{output_dir}/2foreground.jpg", clipped_image)

# Thresholing
threshold_image = local_threshold(clipped_image, 7)
cv2.imwrite(f"{output_dir}/3edited_threshold.jpg", threshold_image)

# Binarise
binary_image = cv2.normalize(threshold_image, None, 0, 255, cv2.NORM_MINMAX)
_, binary_image = cv2.threshold(binary_image, 100, 255, cv2.THRESH_BINARY)
cv2.imwrite(f"{output_dir}/4edited_binary.jpg", binary_image)

# Dilated
dilated_image = cv2.dilate(binary_image, np.ones((3, 3), np.uint8), iterations=1)
cv2.imwrite(f"{output_dir}/5edited_dilate.jpg", dilated_image)

contours, _ = cv2.findContours(dilated_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
detections = []

for contour in contours:
    x, y, w, h = cv2.boundingRect(contour)
    detections.append([x, y, x+w, y+h])

for tracked_object in detections:
    x1, y1, x2, y2 = map(int, tracked_object[:4])
    cv2.rectangle(display_image, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 1)

cv2.imwrite(f"{output_dir}/6final_v1.jpg", display_image)

