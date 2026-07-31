"""
Runs RPCA on a folder, outputting a regular video and a tracked video
"""

import torch
import cv2
import os
import subprocess
import numpy as np
from components.byte_tracker import BYTETracker
from RPCA.rpca_gpu import gpu_robust_pca
from components.binarizer import binarizer
from components.morpher import closer
from components.draw import draw

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

NUM_FRAMES = 10
INTERVAL = 2
SPAN = (NUM_FRAMES - 1) * INTERVAL + 1

class TrackerArgs:
    track_thresh = 0.5
    track_buffer = 10
    match_thresh = 0.5
    mot20 = False
args = TrackerArgs()
mot_tracker = BYTETracker(args)
fifo_tensor = torch.zeros((512 * 512, NUM_FRAMES), dtype=torch.float32)

input_video = f"dataset/train/Split_Inputs/005"
output_dir = f"output/bytetrack/rpca_10_byte"

os.makedirs(f"{output_dir}/base", exist_ok=True)
os.makedirs(f"{output_dir}/track", exist_ok=True)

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
        edited_image = binarizer(clipped_image, 3)
        edited_image = closer(edited_image, 2)

        # Drawing
        final_image_no_tracking = draw(colour_img, edited_image, 2)

        # Tracking
        contours, _ = cv2.findContours(edited_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        detections = []

        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            detections.append([x, y, x+w, y+h])

        detections = np.array(detections) if len(detections) > 0 else np.empty((0, 4))
        scores = np.ones((detections.shape[0], 1), dtype=np.float32)
        detections_with_scores = np.hstack((detections, scores))
        online_targets = mot_tracker.update(detections_with_scores, (512, 512), (512, 512))

        track_bbs_ids = []

        for t in online_targets:
            x1, y1, x2, y2 = t.tlbr
            track_id = t.track_id
            
            track_bbs_ids.append([x1, y1, x2, y2, track_id])

        track_bbs_ids = np.array(track_bbs_ids)

        if len(track_bbs_ids) > 0:
            track_bbs_ids = track_bbs_ids[track_bbs_ids[:, 4].argsort()]

        # Tracked drawing
        for tracked_object in track_bbs_ids:
            x1, y1, x2, y2 = map(int, tracked_object[:4])
            cv2.rectangle(track_img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 1)

        no_track_path = f"{output_dir}/base/{file}"
        track_path = f"{output_dir}/track/{file}"
        cv2.imwrite(no_track_path, final_image_no_tracking)
        cv2.imwrite(track_path, track_img)

ffmpeg_command = f"ffmpeg -y -framerate 10 -pattern_type glob -i '{output_dir}/base/*.jpg' -c:v libx264 -pix_fmt yuv420p '{output_dir}/base/final_output.mp4'"
try:
    # Run the command exactly as if you typed it in the terminal
    subprocess.run(ffmpeg_command, shell=True, check=True)
    print(f"Video successfully generated: final_output.mp4")
except subprocess.CalledProcessError as e:
    print(f"An error occurred while trying to run FFmpeg: {e}")

ffmpeg_command = f"ffmpeg -y -framerate 10 -pattern_type glob -i '{output_dir}/track/*.jpg' -c:v libx264 -pix_fmt yuv420p '{output_dir}/track/final_output.mp4'"
try:
    # Run the command exactly as if you typed it in the terminal
    subprocess.run(ffmpeg_command, shell=True, check=True)
    print(f"Video successfully generated: final_output.mp4")
except subprocess.CalledProcessError as e:
    print(f"An error occurred while trying to run FFmpeg: {e}")

