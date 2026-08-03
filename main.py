"""
main.py

This is the PyTorch implementation of DMODNet.

The architecture unfolds traditional model-based iterative inference algorithms 
into the sequential layers of a deterministic deep neural network. Specifically, 
it utilizes the Alternating Direction Method of Multipliers (ADMM) to construct 
its iteration layers, separating the input into background and foreground 
(moving object) estimations while keeping parameters lightweight.

NOTE: This is only the script to run DMODNet after a weights file (.pth) has 
been created. It does not have the code for training, which can be found at
https://github.com/PekYC/DMODNet/tree/development.

Reference:
    "DMODNet: Deep Unfolding Network for Moving Object Detection in Satellite Videos"
    IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing, Vol. 19 (2026).
    DOI/URL: https://ieeexplore.ieee.org/document/11419723
"""

import torch
import torch.nn as nn


class ADMMIteration(nn.Module):
    def __init__(self, num_features):
        super(ADMMIteration, self).__init__()
        # These are the learnable penalty/threshold parameters from the equations
        # Enforcing them to be positive using softplus later during the forward pass is common practice
        # Initialised at 0.24 as per original paper's parameters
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

class ScaleLayer(nn.Module):
    def __init__(self, initial_scale=15.0, initial_bias=-5.0):
        super(ScaleLayer, self).__init__()
        # The scale layer serves as a "threshold" to binarise the image, 
        # something like the binarising during post-processing, except
        # here we try to find the most optimum threshold value to use
        # (which may not be accurate once we change the sensor). It also
        # doens't fully binarise the image, hence the need for an actual binariser
        # step during the post-processing.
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
            
        # For troubleshooting sake
        if self.return_background:
            B_last = B[:, :, -1]
            B_last = torch.clamp(B_last, min=0.0)
            # B_probability = self.scale_layer(B_last)
            F_last = F[:, :, -1]
            if self.evaluation:
                F_last = torch.abs(F_last)
            F_last = torch.clamp(F_last, min=0.0)
            return B_last, F_last
        if not self.return_all:
            F_center = F[:, :, -1]
            if self.evaluation:
                F_center = torch.abs(F_center)
            F_center = torch.clamp(F_center, min=0.0)
            # F_probability = self.scale_layer(F_center)
            return F_center
        else:
            if self.evaluation:
                F = torch.abs(F)
            F = torch.clamp(F, min=0.0)
            F_probability = self.scale_layer(F)
            return F_probability


    