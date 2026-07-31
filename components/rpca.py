import numpy as np
import cv2
import os
# from lee import lee_filter

def soft_threshold(M, tau):
    """Applies the shrinkage operator to force sparsity (for the foreground)."""
    return np.sign(M) * np.maximum(np.abs(M) - tau, 0)

def singular_value_threshold(M, tau):
    """Truncates singular values to force a low-rank matrix (for the background)."""
    U, S, V = np.linalg.svd(M, full_matrices=False)
    S_thresholded = soft_threshold(S, tau)
    return np.dot(U, np.dot(np.diag(S_thresholded), V))

def robust_pca(V, tol=1e-4, max_iter=100):
    """
    Decomposes Observation Matrix V into Low-Rank Background (B) and Sparse Foreground (F).
    """
    m, n = V.shape
    
    # Initialize variables
    B = np.zeros((m, n))
    F = np.zeros((m, n))
    Y = np.zeros((m, n)) # Lagrange multiplier
    
    # Tuning parameters
    lambda_ = 1 / np.sqrt(max(m, n))
    mu = 1.25 / np.linalg.norm(V, 2)
    rho = 1.5
    
    for i in range(max_iter):
        # 1. Update Low-Rank Background (B)
        B = singular_value_threshold(V - F + (1/mu) * Y, 1/mu)
        
        # 2. Update Sparse Foreground (F)
        F = soft_threshold(V - B + (1/mu) * Y, lambda_ / mu)
        
        # 3. Update Multiplier
        Y = Y + mu * (V - B - F)
        mu = mu * rho
        
        # 4. Check convergence (did the matrices stop changing?)
        err = np.linalg.norm(V - B - F, 'fro') / np.linalg.norm(V, 'fro')
        if err < tol:
            print(f"Converged after {i} iterations.")
            break
            
    return B, F

    
        
