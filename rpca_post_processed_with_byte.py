"""
Runs a DMOD model, passes through post-processing method:
1. Local thresholding
2. Scaling and binarisation
3. Opening

Compares results with and without SORT.
"""

import torch
import cv2
import os
import subprocess
import numpy as np
from RPCA.rpca_gpu import gpu_robust_pca
from components.sort import Sort
from components.morpher import opener
from components.local_threshold import local_threshold
from components.draw import draw

from components.byte_tracker import BYTETracker

device = torch.device("cuda")

class TrackerArgs:
    track_thresh = 0.5    
    track_buffer = 10     
    match_thresh = 0.8    
    mot20 = False         

# Params
NUM_FRAMES = 10
LT_SIZE = 7 # local_threshold window size
BINARY_THRESHOLD = 100
OPEN_SIZE = 3
INPUT_PATH = "dataset/train/Split_Inputs/006"
OUTPUT_PATH = "output/rpca_processed/006_byte"

args = TrackerArgs()
mot_tracker = BYTETracker(args, frame_rate=30)

os.makedirs(f"{OUTPUT_PATH}/raw", exist_ok=True)
os.makedirs(f"{OUTPUT_PATH}/base", exist_ok=True)
os.makedirs(f"{OUTPUT_PATH}/track", exist_ok=True)

images = sorted([file for file in os.listdir(INPUT_PATH) if file.endswith(".jpg")])
fifo_tensor = torch.zeros((512 * 512, NUM_FRAMES), dtype=torch.float32)
frames_loaded = 0
print("Model loaded, running predictions")
for i, file in enumerate(images):
    colour_img = cv2.imread(os.path.join(INPUT_PATH, file), cv2.IMREAD_COLOR)
    orig_h, orig_w = colour_img.shape[:2]
    scale_x = orig_w / 512.0
    scale_y = orig_h / 512.0
    colour_img = cv2.resize(colour_img, (512, 512), interpolation=cv2.INTER_AREA)
    track_img = colour_img.copy()

    gray_img = cv2.imread(os.path.join(INPUT_PATH, file), cv2.IMREAD_GRAYSCALE)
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

        # Drawing
        final_image_no_tracking = draw(colour_img, edited_image, 1)

        # Tracking
        contours, _ = cv2.findContours(edited_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        detections = []

        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            detections.append([x, y, x+w, y+h])

        if len(detections) > 0:
            detections = np.array(detections, dtype=float)
            scores = np.ones((detections.shape[0], 1), dtype=float)
            detections_with_scores = np.hstack((detections, scores))
        else:
            detections_with_scores = np.empty((0, 5), dtype=float)

        img_dim = colour_img.shape[:2]
        online_targets = mot_tracker.update(detections_with_scores, img_dim, img_dim)

        track_bbs_ids = []
        for t in online_targets:
            x1, y1, x2, y2 = t.tlbr
            track_id = t.track_id
            track_bbs_ids.append([x1, y1, x2, y2, track_id])
            
        track_bbs_ids = np.array(track_bbs_ids)

        for tracked_object in track_bbs_ids:
            x1, y1, x2, y2 = map(int, tracked_object[:4])
            cv2.rectangle(track_img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 1)

        no_track_path = f"{OUTPUT_PATH}/base/{file}"
        track_path = f"{OUTPUT_PATH}/track/{file}"
        raw_path = f"{OUTPUT_PATH}/raw/{file}"
        cv2.imwrite(no_track_path, final_image_no_tracking)
        cv2.imwrite(track_path, track_img)
        cv2.imwrite(raw_path, clipped_image)

ffmpeg_command = f"ffmpeg -y -framerate 10 -pattern_type glob -i '{OUTPUT_PATH}/base/*.jpg' -c:v libx264 -pix_fmt yuv420p '{OUTPUT_PATH}/base/final_output.mp4'"
try:
    # Run the command exactly as if you typed it in the terminal
    subprocess.run(ffmpeg_command, shell=True, check=True)
    print(f"Video successfully generated: final_output.mp4")
except subprocess.CalledProcessError as e:
    print(f"An error occurred while trying to run FFmpeg: {e}")

ffmpeg_command = f"ffmpeg -y -framerate 10 -pattern_type glob -i '{OUTPUT_PATH}/track/*.jpg' -c:v libx264 -pix_fmt yuv420p '{OUTPUT_PATH}/track/final_output.mp4'"
try:
    # Run the command exactly as if you typed it in the terminal
    subprocess.run(ffmpeg_command, shell=True, check=True)
    print(f"Video successfully generated: final_output.mp4")
except subprocess.CalledProcessError as e:
    print(f"An error occurred while trying to run FFmpeg: {e}")
