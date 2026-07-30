import torch

def soft_threshold(M, tau):
    """Applies the shrinkage operator to force sparsity (for the foreground)."""
    # torch.clamp replaces np.maximum(..., 0)
    return torch.sign(M) * torch.clamp(torch.abs(M) - tau, min=0.0)

def singular_value_threshold(M, tau):
    """Truncates singular values to force a low-rank matrix (for the background)."""
    # PyTorch's SVD returns Vh (which is V transposed), just like NumPy
    U, S, Vh = torch.linalg.svd(M, full_matrices=False)
    
    S_thresholded = soft_threshold(S, tau)
    
    # The '@' operator is PyTorch's cleaner version of np.dot()
    return U @ torch.diag(S_thresholded) @ Vh

def robust_pca(V, tol=1e-4, max_iter=100, device="cuda"):
    """
    Decomposes Observation Matrix V into Low-Rank Background (B) and Sparse Foreground (F).
    """
    # 0. Move the input matrix to the GPU if it isn't already a tensor
    if not isinstance(V, torch.Tensor):
        V = torch.tensor(V, dtype=torch.float32, device=device)
    else:
        V = V.to(device)

    m, n = V.shape
    
    # Initialize variables directly on the GPU
    B = torch.zeros((m, n), device=device)
    F = torch.zeros((m, n), device=device)
    Y = torch.zeros((m, n), device=device)
    
    # Tuning parameters (Need to be tensors if they interact with tensors in complex ways, 
    # but Python floats work fine for simple multiplication)
    lambda_ = 1.0 / torch.sqrt(torch.tensor(max(m, n), dtype=torch.float32, device=device))
    
    # Matrix 2-norm (Spectral norm)
    mu = 1.25 / torch.linalg.matrix_norm(V, ord=2)
    rho = 1.5
    
    for i in range(max_iter):
        # 1. Update Low-Rank Background (B)
        B = singular_value_threshold(V - F + (1/mu) * Y, 1/mu)
        
        # 2. Update Sparse Foreground (F)
        F = soft_threshold(V - B + (1/mu) * Y, lambda_ / mu)
        
        # 3. Update Multiplier
        Y = Y + mu * (V - B - F)
        mu = mu * rho
        
        # 4. Check convergence (using the Frobenius norm)
        err = torch.linalg.matrix_norm(V - B - F, ord='fro') / torch.linalg.matrix_norm(V, ord='fro')
        
        if err < tol:
            print(f"Converged after {i} iterations.")
            break
            
    return B, F