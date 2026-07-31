import torch
import cv2
import os
import numpy as np # Needed for array manipulation
from outdated.main import natural_sort_key, DMODNet
from components.binarizer import binarizer
from components.morpher import closer, opener
from components.local_threshold import local_threshold

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- 1. MODEL SETUP ---
model = DMODNet(num_iterations=20)
model_weights_path = "dmodnet_20.pth"
state_dict = torch.load(model_weights_path, map_location=device)
model.load_state_dict(state_dict)
model.to(device)
model.eval()

# --- 2. BATCH PROCESSING DIRECTORIES ---
base_test_path = "dataset/test/Images"
base_output_path = "output/dmodnet_20_newer"

# Ensure the main output directory exists
os.makedirs(base_output_path, exist_ok=True)

# Get a sorted list of all patch folders inside the test directory
patch_folders = sorted(os.listdir(base_test_path), key=natural_sort_key)

# Iterate through every patch folder
for patch_name in patch_folders:
    patch_path = os.path.join(base_test_path, patch_name)
    
    # Skip if it's a stray file instead of a folder
    if not os.path.isdir(patch_path):
        continue
        
    print(f"Processing: {patch_name}...")
    
    frame_files = sorted(os.listdir(patch_path), key=natural_sort_key)[:5]
    
    # Skip empty folders
    if len(frame_files) == 0:
        continue

    # --- 3. DATA PREPARATION FOR THIS PATCH ---
    flattened_frames = []
    for file in frame_files:
        img = cv2.imread(os.path.join(patch_path, file), cv2.IMREAD_GRAYSCALE)
        img = cv2.resize(img, (512, 512))
        tensor_img = torch.from_numpy(img).float() / 255.0
        flattened = tensor_img.view(-1, 1)
        flattened_frames.append(flattened)

    # Create the Observation Matrix O
    O_matrix = torch.cat(flattened_frames, dim=1)
    O_matrix = O_matrix.unsqueeze(0) 
    O_matrix = O_matrix.to(device) 

    # --- 4. PREDICTION ---
    with torch.no_grad():
        predicted_output = model(O_matrix)

    # Get the RAW continuous numbers
    raw_heatmap = predicted_output.squeeze().cpu().numpy()

    num_pixels = 512 * 512
    num_frames = len(frame_files)

    # Safely reconstruct the shape 
    if raw_heatmap.size == (num_pixels * num_frames):
        raw_heatmap = raw_heatmap.reshape(num_pixels, num_frames)
    elif raw_heatmap.size == num_pixels:
        raw_heatmap = raw_heatmap.reshape(num_pixels, 1)
        # If it only output 1 aggregate frame, overwrite the naming list
        frame_files = ["aggregated_output_mask.png"] 

    # --- 5. SAVING THE HEATMAP ---
    for i, file_name in enumerate(frame_files):
        frame_column = raw_heatmap[:, i]
        frame_2d = frame_column.reshape(512, 512)
        
        # MAGIC FIX: Normalize whatever the network output is to span a visible 0-255 spectrum.
        # visible_heatmap = cv2.normalize(frame_2d, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8U)
        # frame_2d = local_threshold(frame_2d, 25)
        # frame_2d = opener(frame_2d, 2)
        # visible_heatmap = binarizer(frame_2d, 20)


        save_path = os.path.join(base_output_path, f"{patch_name}_heatmap_{file_name}")
        cv2.imwrite(save_path, frame_2d)

print("\nFinished processing all patches successfully! Check the 'best_model_predictions' directory.")