"""
Runs RPCA on a video.
"""

import torch
import cv2
import os 
import subprocess
import numpy as np
from main import natural_sort_key, DMODNet
from RPCA.rpca_gpu import gpu_robust_pca
from components.binarizer import binarizer
from components.morpher import closer, opener
from components.local_threshold import local_threshold
from components.contraster import contraster

# --- 1. IMPORT BYTETRACK (Replaces SORT) ---
from components.byte_tracker import BYTETracker

# --- 2. CONFIGURE BYTETRACK ARGS ---
class TrackerArgs:
    track_thresh = 0.5    # High threshold: Detections above this spawn new tracklets
    track_buffer = 10     # Equivalent to SORT max_age: frames to keep a lost track alive
    match_thresh = 0.8    # Equivalent to SORT iou_threshold
    mot20 = False         # Keep False (prevents aggressive bounding box clipping)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- 3. MODEL SETUP ---
NUM_FRAMES = 10

# Initialize ByteTrack using the dummy args class
args = TrackerArgs()
mot_tracker = BYTETracker(args, frame_rate=30)

fifo_tensor = torch.zeros((512 * 512, NUM_FRAMES), dtype=torch.float32)

input_video = f"dataset/train/Split_Inputs/005"
output_dir = f"output/bytetrack/rpca_10_bytes"

os.makedirs(output_dir, exist_ok=True)

images = sorted([file for file in os.listdir(input_video) if file.endswith(".jpg")])
frames_loaded = 0
print("Model loaded, running predictions")

for i, file in enumerate(images):
    colour_img = cv2.imread(os.path.join(input_video, file), cv2.IMREAD_COLOR)
    orig_h, orig_w = colour_img.shape[:2]
    scale_x = orig_w / 512.0
    scale_y = orig_h / 512.0
    colour_img = cv2.resize(colour_img, (512, 512), interpolation=cv2.INTER_AREA)
    track_img = colour_img.copy()

    gray_img = cv2.imread(os.path.join(input_video, file), cv2.IMREAD_GRAYSCALE)
    img = cv2.resize(gray_img, (512, 512), interpolation=cv2.INTER_NEAREST)
    tensor_img = torch.from_numpy(img).float() / 255.0
    
    fifo_tensor = torch.roll(fifo_tensor, shifts=-1, dims=1)
    fifo_tensor[:, -1] = tensor_img.view(-1)
    frames_loaded += 1

    if frames_loaded >= NUM_FRAMES:
        batch_tensor = fifo_tensor.to(device)

        B, F = gpu_robust_pca(batch_tensor)

        heatmap_array = F[:, -1].reshape((512, 512)).cpu().numpy()

        clipped_image = np.clip(heatmap_array, a_min=0.0, a_max=1.0)
        clipped_image = (clipped_image * 255).astype(np.uint8)

        # Post processing
        edited_image = local_threshold(clipped_image, 7)
        edited_image = cv2.normalize(edited_image, None, 0, 255, cv2.NORM_MINMAX)
        _, edited_image = cv2.threshold(edited_image, 100, 255, cv2.THRESH_BINARY)
        edited_image = opener(edited_image, 3)

        # --- 4. PREPARE DETECTIONS FOR BYTETRACK ---
        contours, _ = cv2.findContours(edited_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        detections = []

        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            detections.append([x, y, x+w, y+h])

        # Safely convert to a NumPy array with the proper float type
        if len(detections) > 0:
            detections = np.array(detections, dtype=float) # Replaced deprecated np.float
            
            # Append 1.0 confidence scores to convert (N, 4) to (N, 5)
            scores = np.ones((detections.shape[0], 1), dtype=float)
            detections_with_scores = np.hstack((detections, scores))
        else:
            # If no objects are found in the frame, safely pass an empty (0, 5) array
            detections_with_scores = np.empty((0, 5), dtype=float)

        # --- 5. RUN THE TRACKER ---
        # Pass the image dimensions natively as (Height, Width) tuples
        img_dim = colour_img.shape[:2]
        online_targets = mot_tracker.update(detections_with_scores, img_dim, img_dim)

        # Reformat ByteTrack output back into a simple SORT-style numpy matrix
        track_bbs_ids = []
        for t in online_targets:
            x1, y1, x2, y2 = t.tlbr
            track_id = t.track_id
            track_bbs_ids.append([x1, y1, x2, y2, track_id])
            
        track_bbs_ids = np.array(track_bbs_ids)

        # --- 6. DRAWING RESULTS ---
        for tracked_object in track_bbs_ids:
            # Extract Box Coordinates
            x1, y1, x2, y2 = map(int, tracked_object[:4])
            # Extract Object ID
            track_id = int(tracked_object[4])
            
            cv2.rectangle(colour_img, (x1, y1), (x2, y2), (0, 0, 255), 1)

        cv2.imwrite(os.path.join(output_dir, file), colour_img)