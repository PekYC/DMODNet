"""
Uses RPCA with batch processing on a video
"""

import torch
import cv2
import os
import subprocess
import numpy as np
from components.sort import Sort
from RPCA.rpca_gpu import gpu_robust_pca
from components.binarizer import binarizer
from components.morpher import closer

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

NUM_FRAMES = 40

mot_tracker = Sort(max_age=10, min_hits=3, iou_threshold=0.3)
fifo_tensor = torch.zeros((512 * 512, NUM_FRAMES), dtype=torch.float32)

input_video = f"dataset/train/Split_Inputs/005"
output_dir = f"output/for_pres/batch_processing"

os.makedirs(output_dir, exist_ok=True)

images = sorted([file for file in os.listdir(input_video) if file.endswith(".jpg")])
frames_loaded = 0
background_frame_generated = False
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

    if frames_loaded < NUM_FRAMES:
        fifo_tensor = torch.roll(fifo_tensor, shifts=-1, dims=1)
        fifo_tensor[:, -1] = tensor_img.view(-1)
        frames_loaded += 1
    else:
        if not background_frame_generated:
            batch_tensor = fifo_tensor.to(device)
            B, F = gpu_robust_pca(batch_tensor)

            heatmap_array = B[:, -1].reshape((512, 512)).cpu().numpy()

            clipped_image = np.clip(heatmap_array, a_min=0.0, a_max=1.0)
            background_frame = (clipped_image * 255).astype(np.uint8)
            background_frame_generated = True
        
        print("background generated. calculating foreground")
        foreground = cv2.absdiff(img, background_frame)
        cv2.imwrite(os.path.join(output_dir, "image.jpg"), img)
        cv2.imwrite(os.path.join(output_dir, "background.jpg"), background_frame)
        cv2.imwrite(os.path.join(output_dir, "foreground.jpg"), foreground)

        # Post processing
        edited_image = binarizer(foreground, 3)
        edited_image = closer(edited_image, 2)
        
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

        cv2.imwrite(os.path.join(output_dir, file), foreground)

print("Predicted, generating videos")
ffmpeg_command = f"ffmpeg -y -framerate 10 -pattern_type glob -i '{output_dir}/*.jpg' -c:v libx264 -pix_fmt yuv420p '{output_dir}/final_output.mp4'"

try:
    subprocess.run(ffmpeg_command, shell=True, check=True)
    print(f"Video successfully generated: final_output.mp4")
except subprocess.CalledProcessError as e:
    print(f"An error occurred while trying to run FFmpeg: {e}")