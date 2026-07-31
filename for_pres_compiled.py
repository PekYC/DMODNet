"""
Runs various models on a single patch, comparing the background 
and foreground generated.
"""

import torch
import cv2
import os
import numpy as np
import matplotlib.pyplot as plt
from main import DMODNet
from RPCA.rpca_gpu import gpu_robust_pca

device = torch.device("cuda")
input_video = "dataset/train/Split_Inputs/005"
output_dir = "output/for_pres/example_comparer"
os.makedirs(output_dir, exist_ok=True)

models = [
     {
        "num_iters": 5,
        "num_frames": 5,
        "interval": 3  
     },
     {
        "num_iters": 10,
        "num_frames": 5,
        "interval": 3 
     },
     {
        "num_iters": 10,
        "num_frames": 10,
        "interval": 2 
     },
     {
        "num_iters": 10,
        "num_frames": 15,
        "interval": 2
     },
]

def run_model(params, axes_row):
    num_iters = params["num_iters"]
    num_frames = params["num_frames"]
    interval = params["interval"]
    span = (num_frames - 1) * interval + 1

    model = DMODNet(num_iterations=num_iters, evaluation=True, return_background=True)
    model_weights_path = f"dmodnet_{num_iters}_{num_frames}_{interval}_new_data.pth"
    state_dict = torch.load(model_weights_path, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    images = sorted(os.listdir(input_video))[:span:interval]

    flattened_frames = []
    for file in images:
        img = cv2.imread(os.path.join(input_video, file), cv2.IMREAD_GRAYSCALE)
        img = cv2.resize(img, (512, 512), interpolation=cv2.INTER_AREA)
        tensor_img = torch.from_numpy(img).float() / 255.0
        flattened = tensor_img.view(-1, 1)
        flattened_frames.append(flattened)

    O_matrix = torch.cat(flattened_frames, dim=1)
    O_matrix = O_matrix.unsqueeze(0)
    O_matrix = O_matrix.to(device)

    # ============ DMOD =============

    with torch.no_grad():
        background, foreground = model(O_matrix)

    background_reshaped = background.view(-1, 1, 512, 512)
    background_reshaped = background_reshaped.squeeze()
    background_reshaped = background_reshaped.detach().cpu().numpy()

    background_final = np.clip(background_reshaped, a_min=0.0, a_max=1.0)
    background_final = (background_final * 255).astype(np.uint8)

    axes_row[0].imshow(background_final, cmap="gray")
    axes_row[0].set_title(f"DMOD BG (iters={num_iters})")
    axes_row[0].axis("off")

    foreground_reshaped = foreground.view(-1, 1, 512, 512)
    foreground_reshaped = foreground_reshaped.squeeze()
    foreground_reshaped = foreground_reshaped.detach().cpu().numpy()

    foreground_final = np.clip(foreground_reshaped, a_min=0.0, a_max=1.0)
    foreground_final = (foreground_final * 255).astype(np.uint8)

    axes_row[1].imshow(foreground_final, cmap="gray")
    axes_row[1].set_title(f"DMOD FG (iters={num_iters})")
    axes_row[1].axis("off")

    # ======= RPCA ==========
    O_matrix = O_matrix.squeeze(0)
    B, F = gpu_robust_pca(O_matrix)

    reshaped = F[:, -1].reshape((512, 512))
    heatmap_array = reshaped.detach().cpu().numpy()

    clipped_image = np.clip(heatmap_array, a_min=0.0, a_max=1.0)
    clipped_image = (clipped_image * 255).astype(np.uint8)
    
    axes_row[3].imshow(clipped_image, cmap='gray')
    axes_row[3].set_title("RPCA FG")
    axes_row[3].axis('off')

    background = B[:, -1].reshape((512, 512))
    bmap_array = background.detach().cpu().numpy()

    blipped = np.clip(bmap_array, a_min=0.0, a_max=1.0)
    blipped = (blipped * 255).astype(np.uint8)
    
    axes_row[2].imshow(blipped, cmap='gray')
    axes_row[2].set_title("RPCA BG")
    axes_row[2].axis('off')

def main():
    # Setup Matplotlib Canvas dynamically based on the number of models
    num_rows = len(models)
    num_cols = 4
    
    fig, axes = plt.subplots(nrows=num_rows, ncols=num_cols, figsize=(16, 4 * num_rows))
    fig.suptitle("DMODNet vs RPCA: Background and Foreground Comparison", fontsize=16)

    # Ensure axes is 2D even if there's only one model
    if num_rows == 1:
        axes = [axes]

    # Run execution loop
    for i, params in enumerate(models):
        print(f"Processing sequence {i+1}/{num_rows}...")
        run_model(params, axes[i])

    plt.tight_layout(rect=[0, 0.03, 1, 0.95]) # Leave room for the main title
    
    # Save the canvas
    save_path = os.path.join(output_dir, "model_comparisons_canvas.png")
    plt.savefig(save_path, dpi=150)
    print(f"Presentation canvas saved to: {save_path}")

if __name__ == "__main__":
    main()
