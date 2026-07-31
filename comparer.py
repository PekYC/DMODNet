import numpy as np
import cv2
import os
import sys
import subprocess
from components.rpca import robust_pca
from components.binarizer import binarizer
from components.morpher import closer
from RPCA.rpca_gpu import gpu_robust_pca
from main import natural_sort_key, DMODNet
import time
import torch

video_clip = "47"
image_folder = f"new_data/for_training/{video_clip}/img"
frames_per_patch = 10
batch_size = 1
output_dir = f"eval_metrics/comparer/rolling_solo_10_10/{video_clip}"
dmod_weights = "dmodnet_10_10_2_new_data.pth"

images = sorted(os.listdir(image_folder), key=natural_sort_key)

## Batch Processing Methods

def process_frames_rpca(images, root_dir=image_folder):
    """
    Images: Array of 5, image paths
    Return: Array of 5, predicted foreground
    """
    frames = []
    for img_name in images:
        img_path = os.path.join(root_dir, img_name)
        frame = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        
        if frame is None:
            print(f"Warning: Could not read {img_path}. Skipping.")
            continue

        frame = cv2.resize(frame, (512, 512))

        frames.append(frame.flatten())

    V = np.column_stack(frames).astype(np.float32)

    B, F = robust_pca(V)

    output_frames = []
    for j in range(len(frames)):
        foreground_frame = F[:, j].reshape((512, 512))
        foreground_frame = np.abs(foreground_frame)

        output_frames.append(foreground_frame)

    return output_frames

def process_frames_gpu_rpca(images, device, root_dir=image_folder):
    """
    Images: Array of 5, image paths
    Return: Array of 5, predicted foreground
    """
    frames = []
    for img_name in images:
        img_path = os.path.join(root_dir, img_name)
        frame = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        frame = cv2.resize(frame, (512, 512))
        tensor_img = torch.from_numpy(frame).float() / 255.0
        flattened = tensor_img.view(-1, 1)
        frames.append(flattened)

    O_matrix = torch.cat(frames, dim=1)
    O_matrix = O_matrix.to(device)

    B, F = gpu_robust_pca(O_matrix)
    F_numpy = F.cpu().numpy()

    output_frames = []
    for j in range(len(frames)):
        foreground_frame = F_numpy[:, j].reshape((512, 512))
        foreground_frame = np.abs(foreground_frame)
        foreground_frame = (foreground_frame * 255).astype(np.uint8)

        output_frames.append(foreground_frame)

    return output_frames

def process_frames_dmod(model, device, images, root_dir=image_folder):
    """
    Images: Array of 5, image paths
    Return: Array of 5, predicted foreground
    """
    flattened_frames = []
    for file in images:
        img = cv2.imread(os.path.join(root_dir, file), cv2.IMREAD_GRAYSCALE)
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

    reshaped = predicted_output.squeeze(0)
    reshaped = reshaped.permute(1, 0)
    images_tensor = reshaped.reshape(frames_per_patch, 512, 512)
    heatmap_array = images_tensor.detach().cpu().numpy()

    pred_masks = np.clip(heatmap_array, a_min=0.0, a_max=1.0)
    pred_masks = (pred_masks * 255).astype(np.uint8)
    return pred_masks

def run_rpac(output_dir=output_dir, images=images):
    output_path = os.path.join(output_dir, "rpac")
    os.makedirs(output_path, exist_ok=True)
    total_time = 0

    for i in range(0, len(images) - frames_per_patch + 1, frames_per_patch):
        current_patch_images = images[i:i+frames_per_patch]
        
        start_time = time.perf_counter()
        predicted_frames = process_frames_rpca(current_patch_images)
        end_time = time.perf_counter()

        elapsed = end_time - start_time
        total_time += elapsed

        for j, frame in enumerate(predicted_frames):
            frame_num = i+j+1
            save_path = os.path.join(output_path, f"{frame_num:>06}.jpg")

            cv2.imwrite(save_path, frame)

    output_txt = os.path.join(output_path, "speed.txt")
    with open(output_txt, "w") as file:
        file.write(f"{total_time:.2f} seconds\n")
        file.write(f"{((len(images) // frames_per_patch) * frames_per_patch)/total_time:.2f} fps")

    ffmpeg_command = f"ffmpeg -y -framerate 10 -pattern_type glob -i '{output_path}/*.jpg' -c:v libx264 -pix_fmt yuv420p '{output_path}/final_output.mp4'"
    try:
        # Run the command exactly as if you typed it in the terminal
        subprocess.run(ffmpeg_command, shell=True, check=True)
        print(f"Video successfully generated: final_output.mp4")
    except subprocess.CalledProcessError as e:
        print(f"An error occurred while trying to run FFmpeg: {e}")

def run_gpu_rpac(output_dir=output_dir, images=images):
    output_path = os.path.join(output_dir, "gpu_rpac")
    os.makedirs(output_path, exist_ok=True)
    device = torch.device("cuda")
    
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    total_time_ms = 0
    
    print("Warming up GPU...")
    dummy_images = images[:frames_per_patch]
    _ = process_frames_gpu_rpca(dummy_images, device)
    torch.cuda.synchronize()

    print("Running Predictions")
    for i in range(0, len(images) - frames_per_patch + 1, frames_per_patch):
        current_patch_images = images[i:i+frames_per_patch]
        
        start_event.record()
        predicted_frames = process_frames_gpu_rpca(current_patch_images, device)
        end_event.record()
        torch.cuda.synchronize()

        frame_time = start_event.elapsed_time(end_event)
        total_time_ms += frame_time

        for j, frame in enumerate(predicted_frames):
            frame_num = i+j+1
            save_path = os.path.join(output_path, f"{frame_num:>06}.jpg")

            cv2.imwrite(save_path, frame)

    output_txt = os.path.join(output_path, "speed.txt")
    total_time = total_time_ms / 1000
    with open(output_txt, "w") as file:
        file.write(f"{total_time:.2f} seconds\n")
        file.write(f"{((len(images) // frames_per_patch) * frames_per_patch)/total_time:.2f} fps")

    ffmpeg_command = f"ffmpeg -y -framerate 10 -pattern_type glob -i '{output_path}/*.jpg' -c:v libx264 -pix_fmt yuv420p '{output_path}/final_output.mp4'"
    try:
        # Run the command exactly as if you typed it in the terminal
        subprocess.run(ffmpeg_command, shell=True, check=True)
        print(f"Video successfully generated: final_output.mp4")
    except subprocess.CalledProcessError as e:
        print(f"An error occurred while trying to run FFmpeg: {e}")

def run_dmod(weights=dmod_weights, output_dir=output_dir, images=images):
    output_path = os.path.join(output_dir, "batch")
    os.makedirs(output_path, exist_ok=True)

    device = torch.device("cuda")
    model = DMODNet(num_iterations=11, evaluation=True, return_all=True)
    model.load_state_dict(torch.load(weights, map_location=device))
    model.to(device)
    model.eval()

    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    total_time_ms = 0
    
    print("Warming up GPU...")
    dummy_images = images[:frames_per_patch]
    _ = process_frames_dmod(model, device, dummy_images)
    torch.cuda.synchronize()

    print("Running Predictions")
    for i in range(0, len(images) - frames_per_patch + 1, frames_per_patch):
        current_patch_images = images[i:i+frames_per_patch]
        
        start_event.record()
        predicted_frames = process_frames_dmod(model, device, current_patch_images)
        end_event.record()
        torch.cuda.synchronize()

        frame_time = start_event.elapsed_time(end_event)
        total_time_ms += frame_time

        for j, frame in enumerate(predicted_frames):
            frame_num = i+j+1
            save_path = os.path.join(output_path, f"{frame_num:>06}.jpg")
            cv2.imwrite(save_path, frame)


    output_txt = os.path.join(output_path, "speed.txt")
    total_time = total_time_ms / 1000
    with open(output_txt, "w") as file:
        file.write(f"{total_time:.2f} seconds\n")
        file.write(f"{((len(images) // frames_per_patch) * frames_per_patch)/total_time:.2f} fps\n")

    ffmpeg_command = f"ffmpeg -y -framerate 10 -pattern_type glob -i '{output_path}/*.jpg' -c:v libx264 -pix_fmt yuv420p '{output_path}/final_output.mp4'"
    try:
        # Run the command exactly as if you typed it in the terminal
        subprocess.run(ffmpeg_command, shell=True, check=True)
        print(f"Video successfully generated: final_output.mp4")
    except subprocess.CalledProcessError as e:
        print(f"An error occurred while trying to run FFmpeg: {e}")

## Rolling Window Methods
def run_rolling_dmod(weights=dmod_weights, root_dir=image_folder, output_dir=output_dir, images=images, frames_per_patch=11, batch_size=1):
    output_path = os.path.join(output_dir, "rolling")
    os.makedirs(output_path, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print("Loading model...")
    # Assuming DMODNet is imported
    model = DMODNet(num_iterations=10, evaluation=True, return_all=False)
    model.load_state_dict(torch.load(weights, map_location=device))
    model.to(device)
    model.eval()

    # Create the rolling buffer (kept on GPU to avoid transfer overhead)
    buffer = torch.zeros((1, 512*512, frames_per_patch)).to(device)
    frames_captured = 0
    
    # Manual Batching Accumulators
    batch_tensors = []
    batch_indices = []

    print("Warming up GPU...")
    # Feed dummy frames to fill the initial buffer
    dummy_images = images[:frames_per_patch]
    for dummy_path in dummy_images:
        img = cv2.imread(os.path.join(root_dir, dummy_path), cv2.IMREAD_GRAYSCALE)
        img = cv2.resize(img, (512, 512))
        tensor_img = torch.from_numpy(img).float() / 255.0
        
        # NEW: Flatten to 262144 and roll on dim 2
        tensor_img = tensor_img.view(1, 512 * 512, 1).to(device)
        buffer = torch.roll(buffer, shifts=-1, dims=2)
        buffer[:, :, -1:] = tensor_img

    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    total_time_ms = 0
    torch.cuda.synchronize()
    print("Running Predictions...")

    for i, image_path in enumerate(images):
        # 1. Read & Process exactly 1 new frame
        img = cv2.imread(os.path.join(root_dir, image_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
            
        img = cv2.resize(img, (512, 512))
        tensor_img = torch.from_numpy(img).float() / 255.0
        
        # NEW: Flatten to 262144 and roll on dim 2
        tensor_img = tensor_img.view(1, 512 * 512, 1).to(device)
        buffer = torch.roll(buffer, shifts=-1, dims=2)
        buffer[:, :, -1:] = tensor_img
        frames_captured += 1

        # 3. Only start queueing predictions once the buffer is full
        if frames_captured >= frames_per_patch:
            # Clone the current state of the buffer and add it to our batch list
            batch_tensors.append(buffer.clone())
            
            # Since the model predicts the LAST frame, the current loop index `i` is the target!
            batch_indices.append(i)

            # ==========================================
            # BATCH EXECUTION & POST-PROCESSING
            # ==========================================
            # Execute if we hit BATCH_SIZE or if it is the absolute last image in the folder
            if len(batch_tensors) == batch_size or i == len(images) - 1:
                
                # Stack the 5D tensors along the batch dimension (dim=0)
                # Shape becomes: (Batch, 1, 512, 512, frames_per_patch)
                batch_input = torch.cat(batch_tensors, dim=0)
                start_event.record()
                with torch.no_grad():
                    predictions = model(batch_input) 
                end_event.record()
                torch.cuda.synchronize()

                frame_time = start_event.elapsed_time(end_event)
                total_time_ms += frame_time
                
                current_batch_size = predictions.size(0)
                
                # Safely reshape to (Batch, 512, 512) and move to CPU exactly once per batch
                masks = predictions.view(current_batch_size, 512, 512).cpu().numpy()

                # Process and save the batch
                for b_idx in range(current_batch_size):
                    frame_idx = batch_indices[b_idx]
                    mask = masks[b_idx]
                    
                    pred_mask = np.clip(mask, a_min=0.0, a_max=1.0)
                    visible_mask = (pred_mask * 255).astype(np.uint8)

                    visible_mask = binarizer(visible_mask, 3)
                    visible_mask = closer(visible_mask, 2)
                    
                    save_path = os.path.join(output_path, f"{frame_idx:>06}.jpg")
                    try:
                        cv2.imwrite(save_path, visible_mask)
                    except Exception as e:
                        print(f"Failed to save {save_path}: {e}")
                
                # Clear out the batch lists after successful processing
                batch_tensors.clear()
                batch_indices.clear()

    # Calculate real-world FPS
    total_time = total_time_ms / 1000
    total_frames = frames_captured - frames_per_patch + 1
    
    output_txt = os.path.join(output_path, "speed.txt")
    with open(output_txt, "w") as file:
        file.write(f"{total_time:.2f} seconds\n")
        if total_time > 0:
            file.write(f"{total_frames / total_time:.2f} fps\n")

    ffmpeg_command = f"ffmpeg -y -framerate 10 -pattern_type glob -i '{output_path}/*.jpg' -c:v libx264 -pix_fmt yuv420p '{output_path}/final_output.mp4'"
    try:
        subprocess.run(ffmpeg_command, shell=True, check=True)
        print("Video successfully generated: final_output.mp4")
    except subprocess.CalledProcessError as e:
        print(f"An error occurred while trying to run FFmpeg: {e}")

# run_rpac()
# run_gpu_rpac()
# run_dmod()
run_rolling_dmod()



