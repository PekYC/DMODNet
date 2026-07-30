"""
Runs a DMOD model, including post-processing and SORT, on a full video
(folder of jpg images), and generates 3 output videos — Raw DMOD predictions,
Without SORT, With SORT.
"""

import torch
import cv2
import os
import subprocess
import numpy as np
from main import DMODNet
from components.sort import Sort
from components.morpher import opener
from components.local_threshold import local_threshold
from components.draw import draw
from scipy.sparse.csgraph import connected_components
import time

device = torch.device("cuda")

# Params
NUM_ITERATIONS = 10
NUM_FRAMES = 10
INTERVAL = 2
LT_SIZE = 7 # local_threshold window size
BINARY_THRESHOLD = 75
OPEN_SIZE = 3
INPUT_PATH = "new_data/for_training/22/img"
OUTPUT_PATH = "output/dmod_processed/022"

model = DMODNet(num_iterations=NUM_ITERATIONS, evaluation=True, return_all=False, return_background=False)
model_weights_path = f"dmodnet_{NUM_ITERATIONS}_{NUM_FRAMES}_{INTERVAL}_new_lr_50.pth"
state_dict = torch.load(model_weights_path, map_location=device)
model.load_state_dict(state_dict)
model.to(device)
model.eval()

mot_tracker = Sort(max_age=5, min_hits=5, iou_threshold=0.1)

os.makedirs(f"{OUTPUT_PATH}/base", exist_ok=True)
os.makedirs(f"{OUTPUT_PATH}/track", exist_ok=True)
os.makedirs(f"{OUTPUT_PATH}/raw", exist_ok=True)

images = sorted([file for file in os.listdir(INPUT_PATH) if file.endswith(".jpg")])

height, width, _ = cv2.imread(os.path.join(INPUT_PATH, images[0])).shape
if height > 1000:
    height = height//2
    width = width//2

if width > 1000:
    width = width//2
    height = height//2

print(width)
print(height)

fifo_tensor = torch.zeros((width * height, NUM_FRAMES), dtype=torch.float32)
frames_loaded = 0
print("Model loaded, running predictions")
start_time = time.time()
for i, file in enumerate(images):
    is_even = (i % 2 == 0)

    if frames_loaded < NUM_FRAMES and not is_even:
        continue

    # Process colour image
    colour_img = cv2.imread(os.path.join(INPUT_PATH, file), cv2.IMREAD_COLOR)
    colour_img = cv2.resize(colour_img, (width, height), interpolation=cv2.INTER_AREA)
    track_img = colour_img.copy()

    # Add gray image to tensor
    if is_even:
        gray_img = cv2.cvtColor(colour_img, cv2.COLOR_BGR2GRAY)
        tensor_img = torch.from_numpy(gray_img).float() / 255.0

        fifo_tensor = torch.roll(fifo_tensor, shifts=-1, dims=1)
        fifo_tensor[:, -1] = tensor_img.view(-1)
        frames_loaded += 1

    if frames_loaded < NUM_FRAMES:
        continue

    if is_even:
        # run prediction
        batch_tensor = fifo_tensor.unsqueeze(0).to(device)
        with torch.no_grad():
            predicted_output = model(batch_tensor)

        heatmap_array = predicted_output.view(height, width).cpu().numpy()
        clipped_image = np.clip(heatmap_array, a_min=0.0, a_max=1.0)
        clipped_image = (clipped_image * 255).astype(np.uint8)

        # Post processing
        edited_image = local_threshold(clipped_image, LT_SIZE)
        edited_image = cv2.normalize(edited_image, None, 0, 255, cv2.NORM_MINMAX)
        _, edited_image = cv2.threshold(edited_image, BINARY_THRESHOLD, 255, cv2.THRESH_BINARY)
        # edited_image = opener(edited_image, 3)
        edited_image = cv2.dilate(edited_image, np.ones((3, 3), np.uint8), iterations=1)

        # Drawing
        final_image_no_tracking = draw(colour_img, edited_image, 1)

        # Tracking
        contours, _ = cv2.findContours(edited_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        detections = []
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            detections.append([x, y, x+w, y+h])

        detections = np.array(detections) if len(detections) > 0 else np.empty((0, 4))
        track_bbs_ids = mot_tracker.update(detections)
    else:
        # run interpolation
        track_bbs_ids = mot_tracker.interpolate()

    # Draw results on colour image
    if len(track_bbs_ids) > 0:
        boxes = track_bbs_ids[:, :4]
        ids = track_bbs_ids[:, 4]

        xx1 = np.maximum(boxes[:, None, 0], boxes[None, :, 0])
        yy1 = np.maximum(boxes[:, None, 1], boxes[None, :, 1])
        xx2 = np.minimum(boxes[:, None, 2], boxes[None, :, 2])
        yy2 = np.minimum(boxes[:, None, 3], boxes[None, :, 3])

        overlaps = (xx2 - xx1 > 0) & (yy2 - yy1 > 0)
        n_components, labels = connected_components(overlaps, directed=False)

        for comp in range(n_components):
            group_indices = np.where(labels == comp)[0]
            group_boxes = boxes[group_indices]

            x1 = int(np.min(group_boxes[:, 0]))
            y1 = int(np.min(group_boxes[:, 1]))
            x2 = int(np.max(group_boxes[:, 2]))
            y2 = int(np.max(group_boxes[:, 3]))

            surviving_id = int(np.min(ids[group_indices]))

            cv2.rectangle(track_img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 1)

    track_path = f"{OUTPUT_PATH}/track/{file}"
    raw_path = f"{OUTPUT_PATH}/raw/{file}"
    no_track_path = f"{OUTPUT_PATH}/base/{file}"
    cv2.imwrite(track_path, track_img)
    cv2.imwrite(raw_path, clipped_image)
    cv2.imwrite(no_track_path, final_image_no_tracking)

end_time = time.time()
print(end_time-start_time)

ffmpeg_command = f"ffmpeg -y -framerate 10 -pattern_type glob -i '{OUTPUT_PATH}/base/*.jpg' -c:v libx264 -pix_fmt yuv420p '{OUTPUT_PATH}/base/interpolate.mp4'"
try:
    # Run the command exactly as if you typed it in the terminal
    subprocess.run(ffmpeg_command, shell=True, check=True)
    print(f"Video successfully generated: no_interpolate.mp4")
except subprocess.CalledProcessError as e:
    print(f"An error occurred while trying to run FFmpeg: {e}")

ffmpeg_command = f"ffmpeg -y -framerate 10 -pattern_type glob -i '{OUTPUT_PATH}/track/*.jpg' -c:v libx264 -pix_fmt yuv420p '{OUTPUT_PATH}/track/interpolate.mp4'"
try:
    # Run the command exactly as if you typed it in the terminal
    subprocess.run(ffmpeg_command, shell=True, check=True)
    print(f"Video successfully generated: no_interpolate.mp4")
except subprocess.CalledProcessError as e:
    print(f"An error occurred while trying to run FFmpeg: {e}")

ffmpeg_command = f"ffmpeg -y -framerate 10 -pattern_type glob -i '{OUTPUT_PATH}/raw/*.jpg' -c:v libx264 -pix_fmt yuv420p '{OUTPUT_PATH}/raw/interpolate.mp4'"
try:
    # Run the command exactly as if you typed it in the terminal
    subprocess.run(ffmpeg_command, shell=True, check=True)
    print(f"Video successfully generated: no_interpolate.mp4")
except subprocess.CalledProcessError as e:
    print(f"An error occurred while trying to run FFmpeg: {e}")

