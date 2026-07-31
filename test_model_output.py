"""
Runs a DMOD model on a single patch to test post-processing techniques.
"""

import torch
import cv2
import os 
import numpy as np
from main import natural_sort_key, DMODNet
from components.binarizer import binarizer
from components.morpher import closer, opener
from components.local_threshold import local_threshold
from components.contraster import contraster

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- 1. MODEL SETUP ---
model = DMODNet(num_iterations=20, evaluation=True, return_all=False)
model_weights_path = "dmodnet_20_11_new_data.pth"
state_dict = torch.load(model_weights_path, map_location=device)
model.load_state_dict(state_dict)
model.to(device)
model.eval()

clip_name = "clip_019_d_patch_19041"
input_patch = f"new_data/train/inputs/patch_50_00066"
output_dir = f"output/cooked"

os.makedirs(output_dir, exist_ok=True)

images = sorted(os.listdir(input_patch))

flattened_frames = []
for file in images:
    img = cv2.imread(os.path.join(input_patch, file), cv2.IMREAD_GRAYSCALE)
    img = cv2.resize(img, (512, 512))
    tensor_img = torch.from_numpy(img).float() / 255.0
    flattened = tensor_img.view(-1, 1)
    flattened_frames.append(flattened)

# Create the Observation Matrix O
O_matrix = torch.cat(flattened_frames, dim=1)
O_matrix = O_matrix.unsqueeze(0) 
O_matrix = O_matrix.to(device) 

with torch.no_grad():
    predicted_output = model(O_matrix)

reshaped = predicted_output.view(-1, 1, 512, 512)
raw_heatmap = reshaped.squeeze()
heatmap_array = raw_heatmap.detach().cpu().numpy()

clipped_image = np.clip(heatmap_array, a_min=0.0, a_max=1.0)
clipped_image = (clipped_image * 255).astype(np.uint8)
cv2.imwrite(f"{output_dir}/raw.jpg", clipped_image)

# Full-range scaling from min to max values
min_val = np.min(heatmap_array)
max_val = np.max(heatmap_array)
if max_val > min_val:
    scaled_image = ((heatmap_array - min_val) / (max_val - min_val) * 255).astype(np.uint8)
else:
    scaled_image = np.zeros_like(heatmap_array, dtype=np.uint8)
cv2.imwrite(f"{output_dir}/scaled_image.jpg", scaled_image)

# Post-processing
# closed_image = closer(visible_image, 2)
# cv2.imwrite(f"{output_dir}/closed_image.jpg", usable_image)
# final_image = local_threshold(usable_image, 15)
# cv2.imwrite(f"{output_dir}/test5.jpg", final_image)

# # Retry
# retry_image = closer(visible_image, 3)
# cv2.imwrite(f"{output_dir}/test6.jpg", retry_image)
# binarised_image = binarizer(retry_image, 3)
# cv2.imwrite(f"{output_dir}/test7.jpg", binarised_image)
# contrasted_imaged = contraster(retry_image, 150, 2)
# cv2.imwrite(f"{output_dir}/test8.jpg", contrasted_imaged)
# final_final_image = binarizer(contrasted_imaged, 10)
# cv2.imwrite(f"{output_dir}/test9.jpg", final_final_image)
# final_for_real_image = cv2.dilate(final_final_image, (3, 3), iterations=1)
# cv2.imwrite(f"{output_dir}/test10.jpg", final_for_real_image)

# # Final work flow
# output_image = closer(visible_image, 3)
# output_image = contraster(output_image, 150, 2)
# output_image = binarizer(output_image, 10)
# output_image = opener(output_image, 3)

# cv2.imwrite(f"{output_dir}/final.jpg", output_image)

# # absolute try
# absolute_image = np.abs(heatmap_array)
# absolute_visible = (absolute_image * 255).astype(np.uint8)
# cv2.imwrite(f"{output_dir}/absolute.jpg", absolute_visible)