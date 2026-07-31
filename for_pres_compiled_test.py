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
        "num_frames": 5,
        "version": [(5, 3), (10, 3), "rpca"]
    },
    {
        "num_frames": 10,
        "version": [(5, 2), (10, 2), (20, 2), "rpca"]
    },
    {
        "num_frames": 15,
        "version": [(10, 2), "rpca"]
    }
]

def run_model(params, axes, row_idx):
    num_frames = params["num_frames"]
    versions = params["version"]
    interval = 2  # Change if you want to change
    span = (num_frames - 1) * interval + 1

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

    for version in versions:
        if version == "rpca":
            col_idx = 3
            title = f"RPCA ({num_frames} frames)"
        elif version[0] == 5:
            col_idx = 0
            title = f"DMOD 5 layer ({num_frames} frames)"
        elif version[0] == 10:
            col_idx = 1
            title = f"DMOD 10 layer ({num_frames} frames)"
        elif version[0] == 20:
            col_idx = 2
            title = f"DMOD 20 layer ({num_frames} frames)"


        if version == "rpca":
            O_matrix_squeezed = O_matrix.squeeze(0)
            B, F = gpu_robust_pca(O_matrix_squeezed)

            foreground = F[:, -1].reshape((512, 512))
            foreground = foreground.detach().cpu().numpy()

            background = B[:, -1].reshape((512, 512))
            background = background.detach().cpu().numpy()
        else:
            num_iters = version[0]
            model = DMODNet(num_iterations=num_iters, evaluation=True, return_background=True)
            model_weights_path = f"dmodnet_{num_iters}_{num_frames}_{version[1]}_new_data.pth"
            state_dict = torch.load(model_weights_path, map_location=device)
            model.load_state_dict(state_dict)
            model.to(device)
            model.eval()

            with torch.no_grad():
                background, foreground = model(O_matrix)

            foreground = foreground.view(-1, 1, 512, 512)
            foreground = foreground.squeeze().detach().cpu().numpy()

            background = background.view(-1, 1, 512, 512)
            background = background.squeeze().detach().cpu().numpy()

        foreground = np.clip(foreground, a_min=0.0, a_max=1.0)
        foreground = (foreground * 255).astype(np.uint8)

        background = np.clip(background, a_min=0.0, a_max=1.0)
        background = (background * 255).astype(np.uint8)

        separator = np.ones((512, 10), dtype=np.uint8) * 255
        final_img = np.hstack((background, separator, foreground))

        ax = axes[row_idx, col_idx]
        ax.imshow(final_img, cmap="gray")
        ax.set_title(title, fontsize=12)
        ax.axis("off")



def main():
    # Number of rows = number of frames
    num_rows = len(models)

    # Number of cols = number of model types
    num_cols = 4
    
    fig, axes = plt.subplots(nrows=num_rows, ncols=num_cols, figsize=(7 * num_cols, 4.5 * num_rows))
    axes = np.atleast_2d(axes)
    fig.suptitle("DMODNet vs RPCA: Background and Foreground Comparison", fontsize=16)

    # Run execution loop
    for r in range(num_rows):
        for c in range(num_cols):
            axes[r, c].axis('off')

    # Run execution loop passing the column index
    for col_idx, params in enumerate(models):
        print(f"Processing frame sequence {col_idx+1}/{num_rows}...")
        run_model(params, axes, col_idx)

    plt.tight_layout(rect=[0, 0.03, 1, 0.92]) 
    
    # Save the canvas
    save_path = os.path.join(output_dir, "model_comparisons_canvas.png")
    plt.savefig(save_path, dpi=150)
    print(f"Presentation canvas saved to: {save_path}")

if __name__ == "__main__":
    main()
