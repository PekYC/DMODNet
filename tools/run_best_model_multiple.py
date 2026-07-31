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
base_test_path = "dataset/test/Split_Inputs/003"
base_output_path = "output/dmodnet_20_bg_003l"

# Ensure the main output directory exists
os.makedirs(base_output_path, exist_ok=True)

# Get a sorted list of all patch folders inside the test directory
all_files = [f for f in os.listdir(base_test_path) if f.endswith(".jpg")]
all_files = sorted(all_files, key=natural_sort_key)

skipped = 0

# Iterate through every patch folder
for i in range(0, len(all_files), 5):
    chunk_files = all_files[i:i+5]

    if len(chunk_files) < 5:
        skipped = len(chunk_files)
        print(f"skipping {skipped}")
        break

    flattened_frames = []
    for file in chunk_files:
        img_path = os.path.join(base_test_path, file)
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        img = cv2.resize(img, (512, 512))
        tensor_img = torch.from_numpy(img).float() / 255.0
        flattened = tensor_img.view(-1, 1)
        flattened_frames.append(flattened)
        
    # Create the Observation Matrix O: Shape (262144, 5)
    O_matrix = torch.cat(flattened_frames, dim=1)

    # FIX 1: Add a batch dimension -> Shape becomes (1, 262144, 5)
    O_matrix = O_matrix.unsqueeze(0) 

    # FIX 2: Move the data to the GPU (or CPU) to match the model
    O_matrix = O_matrix.to(device) 

    # --- 3. PREDICTION (DIAGNOSTIC MODE) ---
    with torch.no_grad():
        background_heatmap = model(O_matrix, return_background=True)

    background_heatmap = background_heatmap.squeeze().cpu().numpy()
    background_heatmap = background_heatmap.reshape(512, 512)
    background_heatmap = np.clip(background_heatmap, 0.0, 1.0)

    for file in chunk_files:
        img_path = os.path.join(base_test_path, file)
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        img = cv2.resize(img, (512, 512))
        img_normalised = img.astype(np.float32) / 255.0
        
        foreground = img_normalised - background_heatmap
        frame = (foreground * 255.0).clip(0, 255).astype(np.uint8)
        
        # Post-processing
        frame = local_threshold(frame, 25)
        frame = binarizer(frame, 20)
        frame = closer(frame, 2)

        save_path = os.path.join(base_output_path, file)
        cv2.imwrite(f"{base_output_path}/{file}", frame)

print("\nFinished processing all patches successfully! Check the 'best_model_predictions' directory.")