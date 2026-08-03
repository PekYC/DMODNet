"""
main.py

This is the PyTorch implementation of DMODNet.

The architecture unfolds traditional model-based iterative inference algorithms 
into the sequential layers of a deterministic deep neural network. Specifically, 
it utilizes the Alternating Direction Method of Multipliers (ADMM) to construct 
its iteration layers, separating the input into background and foreground 
(moving object) estimations while keeping parameters lightweight.

This is the code to train the model. When training, remember to change the filepath
for the .pth file in line 482 (EarlyStopping).

Reference:
    "DMODNet: Deep Unfolding Network for Moving Object Detection in Satellite Videos"
    IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing, Vol. 19 (2026).
    DOI/URL: https://ieeexplore.ieee.org/document/11419723
"""

import xml.etree.ElementTree as ET
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision.utils as vutils
from torch.utils.data import Dataset, DataLoader, random_split
import os
import cv2
import re
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from components.morpher import closer, opener
from components.contraster import contraster
from components.binarizer import binarizer

def natural_sort_key(filename):
    return [int(text) if text.isdigit() else text.lower() for text in re.split(r'(\d+)', filename)]

class EarlyStopping:
    def __init__(self, patience=10, min_delta=0, filepath='best_model.pth'):
        """
        Args:
            patience (int): How many epochs to wait after last time validation loss improved.
            min_delta (float): Minimum change in the monitored quantity to qualify as an improvement.
            filepath (str): Path to save the best model.
        """
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = np.inf
        self.early_stop = False
        self.filepath = filepath

    def __call__(self, current_loss, model):
        # Check if the loss has improved by at least the min_delta
        if self.best_loss - current_loss > self.min_delta:
            self.best_loss = current_loss
            self.counter = 0  # Reset the counter
            
            torch.save(model.state_dict(), self.filepath)
            print(f"Loss improved to {self.best_loss:.4f}. Saving model...")
            
        else:
            self.counter += 1
            print(f"EarlyStopping counter: {self.counter} out of {self.patience}")
            
            if self.counter >= self.patience:
                self.early_stop = True

class SatelliteVideoDataset(Dataset):
    def __init__(self, video_folder, annot_folder, frames_per_patch):
        self.video_folder = video_folder
        self.annot_folder = annot_folder
        self.t = frames_per_patch

        self.video_clips = sorted(os.listdir(video_folder))

    def __len__(self):
        return len(self.video_clips)
    
    def __getitem__(self, index):
        clip_name = self.video_clips[index]
        clip_path = os.path.join(self.video_folder, clip_name)

        frame_files = sorted(os.listdir(clip_path), key=natural_sort_key)[:self.t]

        flattened_frames = []
        for file in frame_files:
            img = cv2.imread(os.path.join(clip_path, file), cv2.IMREAD_GRAYSCALE)
            img = cv2.resize(img, (512, 512), interpolation=cv2.INTER_AREA)

            tensor_img = torch.from_numpy(img).float() / 255.0

            flattened = tensor_img.view(-1, 1)
            flattened_frames.append(flattened)

        O_matrix = torch.cat(flattened_frames, dim=1)

        annot_path = os.path.join(self.annot_folder, f"{clip_name}_mask.png")
        annot_image = cv2.imread(annot_path, cv2.IMREAD_GRAYSCALE)
        annot_image = cv2.resize(annot_image, (512, 512), interpolation=cv2.INTER_NEAREST)

        annot_matrix = torch.from_numpy(annot_image).float() / 255.0
        # annot_matrix = (annot_matrix > 0.5).float()
        annot_matrix = annot_matrix.view(-1, 1)

        return O_matrix, annot_matrix

class WeightedMSELoss(nn.Module):
    def __init__(self, pos_weight=1.0):
        super(WeightedMSELoss, self).__init__()
        self.pos_weight = pos_weight

    def forward(self, predictions, targets):
        squared_errors = (predictions - targets) ** 2
        
        weights = torch.ones_like(targets)
        weights[targets == 1.0] = self.pos_weight
        
        weighted_errors = squared_errors * weights
        
        return torch.mean(weighted_errors)

class DiceLoss(nn.Module):
    """
    Modified Binary Dice Loss PyTorch
    Formula: dice_loss = 1 - 2*p*t / (p^2 + t^2)
    """
    def __init__(self):
        super(DiceLoss, self).__init__()
        self.smooth = 1e-5

    def forward(self, predict, target):
        """
        predict: A float32 tensor of shape [1, 1, H, W] (Must be bounded 0 to 1)
        target: A tensor of shape [1, 1, H, W] (0s and 1s)
        """
        predict = torch.clamp(predict, min=0.0, max=1.0)
        
        predict = predict.view(predict.size(0), -1)
        target = target.view(target.size(0), -1)

        intersection = torch.sum(predict * target, dim=1)
        union = torch.sum(predict.pow(2), dim=1) + torch.sum(target.pow(2), dim=1)
        
        dice_coef = (2.0 * intersection + self.smooth) / (union + self.smooth)

        dice_loss = 1.0 - torch.mean(dice_coef)
        
        return dice_loss

class ADMMIteration(nn.Module):
    def __init__(self, num_features):
        super(ADMMIteration, self).__init__()
        # These are the learnable penalty/threshold parameters from the equations
        # Enforcing them to be positive using softplus later during the forward pass is common practice
        self.mu_B = nn.Parameter(torch.tensor(0.24))
        self.mu_F = nn.Parameter(torch.tensor(0.24))
        self.mu_Y = nn.Parameter(torch.tensor(0.24))
        self.lambda_param = nn.Parameter(torch.tensor(0.0004))
        
    def soft_thresholding(self, X, threshold):
        # Solves the L1-norm proximal operator element-wise
        return torch.sign(X) * torch.relu(torch.abs(X) - threshold)

    def forward(self, O, B, F, Y):
        """
        O: Original Observation Matrix
        B, F, Y: Estimates from the previous iteration layer (k)
        """
        # Ensure parameters stay strictly positive
        mu_B = torch.clamp(self.mu_B, min=1e-4)
        mu_F = torch.clamp(self.mu_F, min=1e-4)
        mu_Y = torch.clamp(self.mu_Y, min=1e-4)
        lambda_F = torch.clamp(self.lambda_param, min=1e-4)
        
        # --- Equation 1: Low-Rank Background Update (SVD Layer) ---
        A = O - F + (Y / mu_B)

        eps = 1e-5
        A_safe = A + eps * torch.randn_like(A)
        
        # SVD is executed dynamically in the forward pass
        try:
            U, S, Vh = torch.linalg.svd(A_safe, full_matrices=False)
        except RuntimeError as e:
            print("\n⚠️ [WARNING] GPU SVD Failed. Rerouting poisoned matrix to CPU fallback...")

            A_cpu = A_safe.cpu()

            U_cpu, S_cpu, Vh_cpu = torch.linalg.svd(A_cpu, full_matrices=False)
            U = U_cpu.to(A.device)
            S = S_cpu.to(A.device)
            Vh = Vh_cpu.to(A.device)
        
        # Apply Soft-Thresholding directly to the singular values
        S_thres = self.soft_thresholding(S, 1.0 / mu_B)
        
        # Reconstruct the Background matrix B_(k+1)
        # (Using diag_embed to turn the 1D singular value vector back into a diagonal matrix)
        B_next = U @ torch.diag_embed(S_thres) @ Vh
        
        # --- Equation 2: Sparse Foreground Update ---
        F_input = O - B_next + Y/mu_F
        F_next = self.soft_thresholding(F_input, lambda_F / mu_F)
        
        # --- Equation 3: Multiplier Update ---
        Y_next = Y + mu_Y * (O - B_next - F_next)
        Y_next = Y + mu_Y * (O - B_next - F_next + (Y/mu_Y))
        
        return B_next, F_next, Y_next

class LocalThresholdLayer(nn.Module):
    # Legacy code that didn't really work. Feel free to delete (or experiment if you're curious)
    def __init__(self, k_init=2.0, window_size=11):
        super(LocalThresholdLayer, self).__init__()
        self.k = nn.Parameter(torch.tensor([float(k_init)]))
        self.gate_weight = nn.Parameter(torch.tensor([2.0]))
        self.window_size = window_size
        self.pad = window_size // 2

    def forward(self, x):
        B = x.shape[0]
        x_2d = x.reshape(B, 1, 512, 512)

        local_mean = F.avg_pool2d(x_2d, kernel_size=self.window_size, stride=1, padding=self.pad)
        local_mean_square = F.avg_pool2d(x_2d ** 2, kernel_size=self.window_size, stride=1, padding=self.pad)
        local_var = local_mean_square - (local_mean ** 2)

        local_var = torch.clamp(local_var, min=0.0)
        local_std = torch.sqrt(local_var + 1e-8)
        threshold = local_mean + (self.k * local_std)

        # For the purpose of learning
        steepness = 50.0 
        soft_mask = torch.sigmoid((x_2d - threshold) * steepness)

        threshold_image = x_2d * soft_mask

        alpha = torch.sigmoid(self.gate_weight)
        result_2d = (alpha * threshold_image) + ((1.0 - alpha) * x_2d)
        out = result_2d.reshape(B, 262144, 1)
        return out

class ScaleLayer(nn.Module):
    # Legacy code that didn't really work. Feel free to delete (or experiment if you're curious)
    def __init__(self, initial_scale=15.0, initial_bias=-5.0):
        super(ScaleLayer, self).__init__()
        self.scale_weight = nn.Parameter(torch.tensor([float(initial_scale)]))
        self.bias_weight = nn.Parameter(torch.tensor([float(initial_bias)]))

    def forward(self, x):
        scaled_x = (x * self.scale_weight) + self.bias_weight
        probability_map = torch.sigmoid(scaled_x)
        return probability_map

class DMODNet(nn.Module):
    def __init__(self, num_iterations=5, evaluation=False, return_all=False, return_background=False):
        super(DMODNet, self).__init__()
        self.layers = nn.ModuleList([ADMMIteration(num_features=None) for _ in range(num_iterations)])
        # self.post_process = LocalThresholdLayer(k_init=2.0, window_size=11)
        self.scale_layer = ScaleLayer()
        self.return_all = return_all
        self.evaluation = evaluation
        self.return_background = return_background

    def forward(self, O):
        B = torch.zeros_like(O)
        F = torch.zeros_like(O)
        Y = torch.zeros_like(O)
        
        # Pass the tensors through each iterative algorithm layer sequentially
        for layer in self.layers:
            B, F, Y = layer(O, B, F, Y)
            
        # Typically you return the final foreground mask estimate
        if self.return_background:
            B_last = B[:, :, -1]
            B_last = torch.clamp(B_last, min=0.0)
            F_last = F[:, :, -1]
            if self.evaluation:
                # I don't rmb why I did torch.abs first before torch.clamp when evaluating.
                # The results barely changed, so feel free to delete if you deem unnecessary.
                F_last = torch.abs(F_last)
            F_last = torch.clamp(F_last, min=0.0)
            return B_last, F_last
        if not self.return_all:
            F_center = F[:, :, -1]
            if self.evaluation:
                F_center = torch.abs(F_center)
            F_center = torch.clamp(F_center, min=0.0)
            return F_center
        else:
            if self.evaluation:
                F = torch.abs(F)
            F = torch.clamp(F, min=0.0)
            F_probability = self.scale_layer(F)
            return F_probability
        
def train(model, device, train_loader, optimizer, epoch, args, debug, total_grads):
    model.train()

    weight_multiplier = torch.tensor([100.0]).to(device)
    criterion = DiceLoss()
    
    for batch_idx, (video_patch, annot) in enumerate(train_loader):
        video_patch, annot = video_patch.to(device), annot.to(device)
        
        annot = annot.float()

        optimizer.zero_grad()
        output = model(video_patch)
        
        annot_prob = annot / 255.0

        loss = criterion(output, annot)
        loss.backward()
        
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=args["max_norm"])
        
        total_grad_norm = 0
        for param in model.parameters():
            if param.grad is not None:
                total_grad_norm += param.grad.norm().item()

        total_grads.append(total_grad_norm)    
        optimizer.step()

        if batch_idx == 0:
            # Getting prediction
            reshaped = output.view(-1, 1, 512, 512)[0]
            raw_heatmap = reshaped.squeeze()
            heatmap_array = raw_heatmap.detach().cpu().numpy()
            processed_image = np.clip(heatmap_array, a_min=0.0, a_max=1.0)
            visible_image = (processed_image * 255).astype(np.uint8)

            # Getting annotations
            annot_2d = annot.view(-1, 1, 512, 512)
            loss_val = loss.item() if torch.is_tensor(loss) else loss

            cv2.imwrite(f"{debug}/epoch_{epoch}_prediction-{loss_val}.png", visible_image)
            vutils.save_image(annot_2d[0], f"{debug}/epoch_{epoch}_target.png")

        if batch_idx % 5 == 0:
            print('Train Epoch: {} [{}/{} ({:.0f}%)]\tLoss: {:.6f}'.format(
                epoch, batch_idx * len(video_patch), len(train_loader.dataset),
                100. * batch_idx / len(train_loader), loss.item()))

def test(model, device, test_loader, args):
    model.eval()
    test_loss = 0.0
    
    with torch.no_grad():
        criterion = DiceLoss()

        for video, annot in test_loader:
            video, annot = video.to(device), annot.to(device)
            
            annot = annot.float()
            
            output = model(video)
            annot_prob = annot / 255.0
            
            # Extract the raw float value from the tensor using .item()
            batch_loss = criterion(output, annot)
            test_loss += batch_loss.item()

    # Calculate the average loss across all batches
    num_batches = len(test_loader)
    avg_test_loss = test_loss / num_batches

    print('\nTest set: Average DICE Loss: {:.6f}\n'.format(avg_test_loss))
    return avg_test_loss

def generate_canvas(args, debug):
    fig, ax = plt.subplots(figsize=(10, 6))

    title_str = " | ".join([f"{k}: {v}" for k, v in args.items()])

    ax.set_title(f"DMODNet Run: {title_str}", fontsize=12, fontweight='bold')
    ax.set_xlabel("Epochs / Iterations", fontsize=10)
    ax.set_ylabel("Loss", fontsize=10)
    ax.grid(True, linestyle='--', alpha=0.7)
    
    fig.savefig(f"{debug}/loss_graph.jpg", dpi=300, bbox_inches="tight")

    return fig, ax

def log_loss(losses, canvas, debug):
    lines = canvas.lines
    if lines:
        lines[0].set_ydata(losses)
        lines[0].set_xdata(range(len(losses)))
    else:
        canvas.plot(losses, color="red", linewidth=2, label="Training Loss")
        canvas.legend(loc="upper right")

    canvas.relim()
    canvas.autoscale_view()

    canvas.figure.savefig(f"{debug}/loss_graph.jpg", dpi=300, bbox_inches="tight")
    
    return

def generate_grad(debug):
    fig, ax = plt.subplots(figsize=(10, 6))

    title_str = "gradients"

    ax.set_title(f"DMODNet Run: {title_str}", fontsize=12, fontweight='bold')
    ax.set_xlabel("Epochs / Iterations", fontsize=10)
    ax.set_ylabel("Loss", fontsize=10)
    ax.grid(True, linestyle='--', alpha=0.7)
    
    fig.savefig(f"{debug}/gradients_graph.jpg", dpi=300, bbox_inches="tight")

    return fig, ax

def log_gradient(losses, canvas, debug):
    lines = canvas.lines
    if lines:
        lines[0].set_ydata(losses)
        lines[0].set_xdata(range(len(losses)))
    else:
        canvas.plot(losses, color="red", linewidth=2, label="Training Loss")
        canvas.legend(loc="upper right")

    canvas.relim()
    canvas.autoscale_view()

    canvas.figure.savefig(f"{debug}/gradients_graph.jpg", dpi=300, bbox_inches="tight")
    
    return

def main():
    args = {
        "batch_size": 4,
        "epochs": 50,
        "lr": 1e-4,
        "gamma": 0.85,
        "t_max": 10,
        "max_norm": 0.1,
        "num_iterations": 10,
        "num_frames": 10
    }
    torch.manual_seed(42)

    debug_folder = "_".join([f"{k}-{v}" for k, v in args.items()])
    debug_folder = f"output/debug/{debug_folder}"
    os.makedirs(debug_folder, exist_ok=True)
    fig, loss_graph = generate_canvas(args, debug_folder)
    fig, grad_graph = generate_grad(debug_folder)

    losses = []
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on {device}")

    train_dataset = SatelliteVideoDataset(video_folder="new_data/train_10_2/train/inputs", 
                                          annot_folder="new_data/train_10_2/train/target", 
                                          frames_per_patch=args["num_frames"])
    
    test_dataset = SatelliteVideoDataset(video_folder="new_data/test_10_2/test/inputs", 
                                          annot_folder="new_data/test_10_2/test/target", 
                                          frames_per_patch=args["num_frames"])


    # 4. Pass the newly split subsets into their own DataLoaders
    train_loader = DataLoader(train_dataset, batch_size=args["batch_size"], shuffle=True, num_workers=16, pin_memory=True, persistent_workers=True)
    test_loader = DataLoader(test_dataset, batch_size=args["batch_size"], shuffle=False, num_workers=16, pin_memory=True, persistent_workers=True)

    model = DMODNet(num_iterations=args["num_iterations"]).to(device)
    optimizer = optim.Adam(model.parameters(), lr=args["lr"])
    # scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args["t_max"], eta_min=1e-5)
    scheduler = optim.lr_scheduler.ExponentialLR(optimizer, gamma=args["gamma"])

    best_test_loss = float("inf")
    total_grads = []
    early_stopper = EarlyStopping(patience=10, min_delta=0.0001, filepath='dmodnet_10_10_2_new_lr_log_85.pth')
    for epoch in range(1, args["epochs"]+1):
        train(model, device, train_loader, optimizer, epoch, args, debug_folder, total_grads)
        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]
        current_test_loss = test(model, device, test_loader, args)
        losses.append(current_test_loss)
        log_loss(losses, loss_graph, debug_folder)
        log_gradient(total_grads, grad_graph, debug_folder)
        print(f"Epoch [{epoch}/{args["epochs"]}] - Loss: {current_test_loss:.4f} - LR: {current_lr:.8f}")

        early_stopper(current_test_loss, model)
        if early_stopper.early_stop:
            print("Loss hasn't improved. Stopping early")
            break
        
if __name__ == "__main__":
    main()

    