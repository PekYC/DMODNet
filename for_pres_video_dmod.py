"""
Runs DMOD on a video.
"""

import torch
import cv2
import os 
import subprocess
import numpy as np
from main import natural_sort_key, DMODNet
from components.sort import Sort
from components.rpca import robust_pca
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

model = DMODNet(num_iterations=NUM_ITERATIONS, evaluation=True, return_all=False, return_background=False)
model_weights_path = f"dmodnet_{NUM_ITERATIONS}_{NUM_FRAMES}_{INTERVAL}_new_data.pth"
state_dict = torch.load(model_weights_path, map_location=device)
model.load_state_dict(state_dict)
model.to(device)
model.eval()

mot_tracker = Sort(max_age=10, min_hits=3, iou_threshold=0.3)
fifo_tensor = torch.zeros((512 * 512, NUM_FRAMES), dtype=torch.float32)

input_video = f"virat/for_test/002"
output_dir = f"output/virat/003"
output_raw = f"output/virat/003/raw"
output_processed = f"output/virat/003/processed"

os.makedirs(output_dir, exist_ok=True)
os.makedirs(output_raw, exist_ok=True)
os.makedirs(output_processed, exist_ok=True)

images = sorted([file for file in os.listdir(input_video) if file.endswith(".jpg")])
frames_loaded = 0
print("Model loaded, running predictions")
for i, file in enumerate(images):
    colour_img = cv2.imread(os.path.join(input_video, file), cv2.IMREAD_COLOR)
    orig_h, orig_w = colour_img.shape[:2]
    scale_x = orig_w / 512.0
    scale_y = orig_h / 512.0
    colour_img = cv2.resize(colour_img, (512, 512), interpolation=cv2.INTER_AREA)

    gray_img = cv2.imread(os.path.join(input_video, file), cv2.IMREAD_GRAYSCALE)
    img = cv2.resize(gray_img, (512, 512), interpolation=cv2.INTER_NEAREST)
    tensor_img = torch.from_numpy(img).float() / 255.0
    
    fifo_tensor = torch.roll(fifo_tensor, shifts=-1, dims=1)
    fifo_tensor[:, -1] = tensor_img.view(-1)
    frames_loaded += 1

    if frames_loaded >= NUM_FRAMES:
        batch_tensor = fifo_tensor.unsqueeze(0).to(device)

        with torch.no_grad():
            predicted_output = model(batch_tensor)

        heatmap_array = predicted_output.view(512, 512).cpu().numpy()

        clipped_image = np.clip(heatmap_array, a_min=0.0, a_max=1.0)
        clipped_image = (clipped_image * 255).astype(np.uint8)

        # Saving preds
        cv2.imwrite(os.path.join(output_raw, file), clipped_image)

        # Post processing
        edited_image = binarizer(clipped_image, 3)
        edited_image = closer(edited_image, 2)
        
        # Saving processed
        cv2.imwrite(os.path.join(output_processed, file), edited_image)

        # Tracking
        contours, _ = cv2.findContours(edited_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        detections = []

        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            detections.append([x, y, x+w, y+h])

        detections = np.array(detections) if len(detections) > 0 else np.empty((0, 4))
        track_bbs_ids = mot_tracker.update(detections)

        for tracked_object in track_bbs_ids:
            x1, y1, x2, y2 = map(int, tracked_object[:4])
            cv2.rectangle(colour_img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 1)

        cv2.imwrite(os.path.join(output_dir, file), colour_img)

print("Predicted, generating videos")
ffmpeg_command = f"ffmpeg -y -framerate 10 -pattern_type glob -i '{output_dir}/*.jpg' -c:v libx264 -pix_fmt yuv420p '{output_dir}/final_output.mp4'"

# try:
#     subprocess.run(ffmpeg_command, shell=True, check=True)
#     print(f"Video successfully generated: final_output.mp4")
# except subprocess.CalledProcessError as e:
#     print(f"An error occurred while trying to run FFmpeg: {e}")
