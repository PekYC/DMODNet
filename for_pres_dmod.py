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
model_weights_path = f"dmodnet_{NUM_ITERATIONS}_{NUM_FRAMES}_{INTERVAL}_new_data.pth"
state_dict = torch.load(model_weights_path, map_location=device)
model.load_state_dict(state_dict)
model.to(device)
model.eval()

mot_tracker = Sort(max_age=10, min_hits=3, iou_threshold=0.3)

clip_name = "clip_019_d_patch_19041"
input_patch = f"virat/for_test/001"
output_dir = f"output/virat/001"
# input_patch = f"dataset/train/Split_Inputs/005"
# output_dir = f"output/last/005"

os.makedirs(output_dir, exist_ok=True)

images = sorted(os.listdir(input_patch))[:SPAN:INTERVAL]
original_image = None

flattened_frames = []
for i, file in enumerate(images):
    img = cv2.imread(os.path.join(input_patch, file), cv2.IMREAD_GRAYSCALE)
    img = cv2.resize(img, (512, 512))
    if i == NUM_FRAMES-1:
        cv2.imwrite(f"{output_dir}/frame_{i}.jpg", img)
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
cv2.imwrite(f"{output_dir}/background.jpg", clipped_image)

# Post processing
reshaped = foreground.view(-1, 1, 512, 512)
raw_heatmap = reshaped.squeeze()
heatmap_array = raw_heatmap.detach().cpu().numpy()

clipped_image = np.clip(heatmap_array, a_min=0.0, a_max=1.0)
clipped_image = (clipped_image * 255).astype(np.uint8)
cv2.imwrite(f"{output_dir}/foreground.jpg", clipped_image)

filtersize = (3, 3)
kernel = cv2.getStructuringElement(cv2.MORPH_RECT, filtersize)
hat_image = cv2.morphologyEx(clipped_image, cv2.MORPH_TOPHAT, kernel)
cv2.imwrite(f"{output_dir}/edited_whitehat.jpg", hat_image)

threshold_image = local_threshold(clipped_image, 7)
threshold_image = cv2.normalize(threshold_image, None, 0, 255, cv2.NORM_MINMAX)
_, threshold_image = cv2.threshold(threshold_image, 100, 255, cv2.THRESH_BINARY)
cv2.imwrite(f"{output_dir}/edited_threshold.jpg", threshold_image)
threshold_opened_image = opener(threshold_image, 3)
cv2.imwrite(f"{output_dir}/edited_threshold_opened.jpg", threshold_opened_image)


edited_image = binarizer(clipped_image, 3)
edited_image = closer(edited_image, 2)
cv2.imwrite(f"{output_dir}/edited_binary_closed.jpg", edited_image)

contours, _ = cv2.findContours(edited_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
detections = []

for contour in contours:
    x, y, w, h = cv2.boundingRect(contour)
    detections.append([x, y, x+w, y+h])

print(detections[:5])

detections = np.array(detections) if len(detections) > 0 else np.empty((0, 4))
track_bbs_ids = mot_tracker.update(detections)

print(track_bbs_ids[:5])

display_copy = display_image.copy()
display_copy_v3 = display_image.copy()
for tracked_object in track_bbs_ids:
    x1, y1, x2, y2 = map(int, tracked_object[:4])
    cv2.rectangle(display_copy, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 1)

cv2.imwrite(f"{output_dir}/final_v1.jpg", display_copy)
print()


contours, _ = cv2.findContours(threshold_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
detections = []

for contour in contours:
    x, y, w, h = cv2.boundingRect(contour)
    detections.append([x, y, x+w, y+h])

print(detections[:5])

detections = np.array(detections) if len(detections) > 0 else np.empty((0, 4))
track_bbs_ids = mot_tracker.update(detections)

print(track_bbs_ids[:5])

for tracked_object in track_bbs_ids:
    x1, y1, x2, y2 = map(int, tracked_object[:4])
    cv2.rectangle(display_image, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 1)

cv2.imwrite(f"{output_dir}/final_v2.jpg", display_image)


contours, _ = cv2.findContours(threshold_opened_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
detections = []

for contour in contours:
    x, y, w, h = cv2.boundingRect(contour)
    detections.append([x, y, x+w, y+h])

print(detections[:5])

detections = np.array(detections) if len(detections) > 0 else np.empty((0, 4))
track_bbs_ids = mot_tracker.update(detections)

print(track_bbs_ids[:5])

for tracked_object in track_bbs_ids:
    x1, y1, x2, y2 = map(int, tracked_object[:4])
    cv2.rectangle(display_copy_v3, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 1)

cv2.imwrite(f"{output_dir}/final_v3.jpg", display_copy_v3)
