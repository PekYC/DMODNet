import argparse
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
from components.morpher import closer, opener
from components.contraster import contraster
from components.binarizer import binarizer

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
        Y_next = Y + mu_Y * (O - B_next - F_next + (Y/mu_Y))
        
        return B_next, F_next, Y_next

class LocalThresholdLayer(nn.Module):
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
    def __init__(self, initial_scale=15.0, initial_bias=-5.0):
        super(ScaleLayer, self).__init__()
        self.scale_weight = nn.Parameter(torch.tensor([float(initial_scale)]))
        self.bias_weight = nn.Parameter(torch.tensor([float(initial_bias)]))

    def forward(self, x):
        scaled_x = (x * self.scale_weight) + self.bias_weight
        probability_map = torch.sigmoid(scaled_x)
        return probability_map

class DMODNet(nn.Module):
    def __init__(self, num_iterations=5, evaluation=False, return_all=False):
        super(DMODNet, self).__init__()
        self.layers = nn.ModuleList([ADMMIteration(num_features=None) for _ in range(num_iterations)])
        # self.post_process = LocalThresholdLayer(k_init=2.0, window_size=11)
        self.scale_layer = ScaleLayer()
        self.return_all = return_all
        self.evaluation = evaluation

    def forward(self, O):
        B = torch.zeros_like(O)
        F = torch.zeros_like(O)
        Y = torch.zeros_like(O)
        
        # Pass the tensors through each iterative algorithm layer sequentially
        for layer in self.layers:
            B, F, Y = layer(O, B, F, Y)
            
        # Typically you return the final foreground mask estimate
        if not self.return_all:
            F_center = F[:, :, -1]
            if self.evaluation:
                F_center = torch.abs(F_center)
            F_center = torch.clamp(F_center, min=0.0)
            F_probability = self.scale_layer(F_center)
            return F_probability
            # F_cleaned = self.post_process(F_center)
            # return F_cleaned
        else:
            if self.evaluation:
                F = torch.abs(F)
            F = torch.clamp(F, min=0.0)
            F_probability = self.scale_layer(F)
            return F_probability

    