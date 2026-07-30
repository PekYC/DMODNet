import numpy as np
import cv2
import os
import subprocess
import time
import torch

from components.rpca_gpu import gpu_robust_pca
from main import natural_sort_key, DMODNet

# --- Configuration ---
frames_per_patch = 10
dmod_weights = "dmodnet_10_10_2_new_data.pth"
base_input_dir = "for_test"
base_output_dir = "frames_predicted/test"


# def process_frames_rpca(image_paths):
#     """
#     image_paths: Array of 5 absolute image paths
#     Return: list of 5 predicted foreground frames
#     """
#     frames = []
#     for img_path in image_paths:
#         frame = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        
#         if frame is None:
#             print(f"Warning: Could not read {img_path}. Skipping.")
#             continue

#         frame = cv2.resize(frame, (512, 512))
#         frames.append(frame.flatten())

#     V = np.column_stack(frames).astype(np.float32)
#     B, F = robust_pca(V)

#     output_frames = []
#     for j in range(len(frames)):
#         foreground_frame = F[:, j].reshape((512, 512))
#         foreground_frame = np.abs(foreground_frame)
#         output_frames.append(foreground_frame)

#     return output_frames


def process_frames_dmod(model, device, image_paths):
    """
    image_paths: Array of 5 absolute image paths
    Return: Array of 5 predicted foreground masks
    """
    flattened_frames = []
    for img_path in image_paths:
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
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
    images_tensor = reshaped.reshape(5, 512, 512)
    heatmap_array = images_tensor.detach().cpu().numpy()

    pred_masks = np.clip(heatmap_array, a_min=0.0, a_max=1.0)
    pred_masks = (pred_masks * 255).astype(np.uint8)
    return pred_masks


def run_rpca_clip(device, image_paths, output_dir):
    output_path = os.path.join(output_dir, "rpca")
    os.makedirs(output_path, exist_ok=True)
    total_time = 0
    frames_loaded = 0
    fifo_tensor = torch.zeros((512 * 512, frames_per_patch), dtype=torch.float32)

    for i, file in enumerate(image_paths):
        gray_img = cv2.imread(file, cv2.IMREAD_GRAYSCALE)
        img = cv2.resize(gray_img, (512, 512), interpolation=cv2.INTER_NEAREST)
        tensor_img = torch.from_numpy(img).float() / 255.0
        
        fifo_tensor = torch.roll(fifo_tensor, shifts=-1, dims=1)
        fifo_tensor[:, -1] = tensor_img.view(-1)
        frames_loaded += 1

        if frames_loaded >= frames_per_patch:
            batch_tensor = fifo_tensor.to(device)
        
            start_time = time.perf_counter()
            B, F = gpu_robust_pca(batch_tensor)
            end_time = time.perf_counter()

            elapsed = end_time - start_time
            total_time += elapsed

            save_path = os.path.join(output_path, f"{i:>06}.jpg")
            heatmap_array = F[:, -1].reshape((512, 512)).cpu().numpy()
            clipped_image = np.clip(heatmap_array, a_min=0.0, a_max=1.0)
            clipped_image = (clipped_image * 255).astype(np.uint8)
            cv2.imwrite(save_path, clipped_image)

    processed_frames = (len(image_paths) // frames_per_patch) * frames_per_patch
    fps = processed_frames / total_time if total_time > 0 else 0

    output_txt = os.path.join(output_path, "speed.txt")
    with open(output_txt, "w") as file:
        file.write(f"{total_time:.2f} seconds\n")
        file.write(f"{fps:.2f} fps\n")

    ffmpeg_command = f"ffmpeg -y -framerate 10 -pattern_type glob -i '{output_path}/*.jpg' -c:v libx264 -pix_fmt yuv420p '{output_path}/final_output.mp4'"
    try:
        subprocess.run(ffmpeg_command, shell=True, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
        print(f"RPCA Video successfully generated for clip.")
    except subprocess.CalledProcessError as e:
        print(f"RPCA FFmpeg Error: {e}")
        
    return total_time, fps


def run_dmod_clip(model, device, image_paths, output_dir):
    output_path = os.path.join(output_dir, "dmod")
    os.makedirs(output_path, exist_ok=True)

    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    total_time_ms = 0
    frames_loaded = 0
    fifo_tensor = torch.zeros((512 * 512, frames_per_patch), dtype=torch.float32)

    for i, file in enumerate(image_paths):
        gray_img = cv2.imread(file, cv2.IMREAD_GRAYSCALE)
        img = cv2.resize(gray_img, (512, 512), interpolation=cv2.INTER_NEAREST)
        tensor_img = torch.from_numpy(img).float() / 255.0
        
        fifo_tensor = torch.roll(fifo_tensor, shifts=-1, dims=1)
        fifo_tensor[:, -1] = tensor_img.view(-1)
        frames_loaded += 1

        if frames_loaded >= frames_per_patch:
            batch_tensor = fifo_tensor.unsqueeze(0).to(device)

            start_event.record()
            with torch.no_grad():
                predicted_output = model(batch_tensor)
            end_event.record()
            torch.cuda.synchronize()

            frame_time = start_event.elapsed_time(end_event)
            total_time_ms += frame_time

            save_path = os.path.join(output_path, f"{i:>06}.jpg")
            heatmap_array = predicted_output.view(512, 512).cpu().numpy()
            clipped_image = np.clip(heatmap_array, a_min=0.0, a_max=1.0)
            clipped_image = (clipped_image * 255).astype(np.uint8)
            cv2.imwrite(save_path, clipped_image)

    total_time_sec = total_time_ms / 1000
    processed_frames = (len(image_paths) // frames_per_patch) * frames_per_patch
    fps = processed_frames / total_time_sec if total_time_sec > 0 else 0

    output_txt = os.path.join(output_path, "speed.txt")
    with open(output_txt, "w") as file:
        file.write(f"{total_time_sec:.2f} seconds\n")
        file.write(f"{fps:.2f} fps\n")

    ffmpeg_command = f"ffmpeg -y -framerate 10 -pattern_type glob -i '{output_path}/*.jpg' -c:v libx264 -pix_fmt yuv420p '{output_path}/final_output.mp4'"
    try:
        subprocess.run(ffmpeg_command, shell=True, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
        print(f"DMOD Video successfully generated for clip.")
    except subprocess.CalledProcessError as e:
        print(f"DMOD FFmpeg Error: {e}")
        
    return total_time_sec, fps


def main():
    os.makedirs(base_output_dir, exist_ok=True)
    
    # 1. Initialize DMODNet globally (avoids reloading weights 32 times)
    print("Loading DMODNet Model...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DMODNet(num_iterations=10, evaluation=True, return_all=False)
    model.load_state_dict(torch.load(dmod_weights, map_location=device))
    model.to(device)
    model.eval()
    
    # Warm up GPU once using dummy tensors
    print("Warming up GPU...")
    dummy_input = torch.rand(1, 262144, frames_per_patch).to(device)
    with torch.no_grad():
        _ = model(dummy_input)
    torch.cuda.synchronize()

    # 2. Store summary results
    summary_results = []

    # 3. Loop through clips 001 to 032
    for clip_idx in range(1, 33):
        video_clip = f"{clip_idx:03d}"
        image_folder = os.path.join(base_input_dir, video_clip)
        clip_output_dir = os.path.join(base_output_dir, video_clip)
        
        # Check if the folder exists in your dataset
        if not os.path.exists(image_folder):
            print(f"\n--- Skipping Clip {video_clip} (Folder not found) ---")
            continue
            
        print(f"\n=== Processing Clip {video_clip} ===")
        
        # Get absolute paths of images
        image_files = sorted(os.listdir(image_folder), key=natural_sort_key)
        image_paths = [os.path.join(image_folder, img) for img in image_files if img.endswith(".jpg")]
        
        if len(image_paths) < frames_per_patch:
            print(f"Not enough frames in clip {video_clip}. Skipping.")
            continue

        # Run RPCA
        print("  -> Running RPCA...")
        rpca_time, rpca_fps = run_rpca_clip(device, image_paths, clip_output_dir)
        
        # Run DMOD
        print("  -> Running DMODNet...")
        dmod_time, dmod_fps = run_dmod_clip(model, device, image_paths, clip_output_dir)
        
        # Store metrics
        summary_results.append({
            "clip": video_clip,
            "rpca_time": rpca_time, "rpca_fps": rpca_fps,
            "dmod_time": dmod_time, "dmod_fps": dmod_fps
        })

    # 4. Generate Master Summary File
    summary_path = os.path.join(base_output_dir, "summary_compiled.txt")
    print(f"\nGenerating final summary at {summary_path}")
    
    with open(summary_path, "w") as f:
        f.write("=== RPCA vs DMODNet PERFORMANCE SUMMARY ===\n")
        f.write("="*43 + "\n\n")
        
        for res in summary_results:
            f.write(f"Clip: {res['clip']}\n")
            f.write(f"  RPCA   | Time: {res['rpca_time']:>6.2f}s | FPS: {res['rpca_fps']:>6.2f}\n")
            f.write(f"  DMODNet| Time: {res['dmod_time']:>6.2f}s | FPS: {res['dmod_fps']:>6.2f}\n")
            f.write("-" * 43 + "\n")

if __name__ == "__main__":
    main()