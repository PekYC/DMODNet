import numpy as np
from matplotlib import pylab as plt
from PIL import Image
import torch
import time

class TRPCA:

    def converged(self, L, E, X, L_new, E_new, eps):
        '''
        judge convered or not
        '''
        condition1 = torch.max(L_new - L) < eps
        condition2 = torch.max(E_new - E) < eps
        condition3 = torch.max(L_new + E_new - X) < eps
        return condition1 and condition2 and condition3

    def SoftShrink(self, X, tau):
        '''
        apply soft thesholding
        '''
        return torch.sign(X) * torch.clamp(torch.abs(X) - tau, min=0.0)

    def SVDShrink(self, X, tau):
        '''
        apply tensor-SVD and soft thresholding
        '''
        D = torch.fft.fft(X, dim=2)
        W_bar = torch.empty_like(D, dtype=torch.complex64, device="cuda")
        # W_bar = torch.empty((X.shape[0], X.shape[1], 0), dtype=torch.complex64, device="cuda")
        for i in range (3):
            if i < 3:
                U, S, V = torch.linalg.svd(D[:, :, i], full_matrices = False)
                
                S = self.SoftShrink(S, tau)
                S = torch.diag(S)
                S = S.to(dtype=U.dtype)
                w = U @ S @ V
                W_bar[:, :, i] = w
                # w = np.dot(np.dot(U, S), V)
                # W_bar = np.append(W_bar, w.reshape(X.shape[0], X.shape[1], 1), axis = 2)
            # if i == 3:
            #     W_bar = np.append(W_bar, (w.conjugate()).reshape(X.shape[0], X.shape[1], 1))
        return torch.fft.ifft(W_bar).real


    def ADMM(self, X, tol=1e-8, max_iter=500, device="cuda"):
        '''
        Solve
        min (nuclear_norm(L)+lambda*l1norm(E)), subject to X = L+E
        L,E
        by ADMM
        '''
        if not isinstance(X, torch.Tensor):
            X = torch.tensor(X, dtype=torch.float32, device=device)
        else:
            X = X.to(device)
            
        m, n, l = X.shape

        # Initialise variables
        L = torch.zeros((m, n, l), device=device)
        E = torch.zeros((m, n, l), device=device)
        Y = torch.zeros((m, n, l), device=device)

        # Turning parameters
        lamb = 1 / torch.sqrt(torch.tensor(max(m,n) * l, dtype=torch.float32, device=device))
        mu = 1.25 / torch.linalg.vector_norm(X, ord=2)
        mu_max = 1e10
        rho = 1.1

        iters = 0
        while True:
            iters += 1
            # update L(recovered image)
            L_new = self.SVDShrink(X - E + (1/mu) * Y, 1/mu)
            # update E(noise)
            E_new = self.SoftShrink(X - L_new + (1/mu) * Y, lamb/mu)
            # update multiplier
            Y += mu * (X - L_new - E_new)
            mu = min(rho * mu, mu_max)
            # Check convergence
            err = torch.linalg.vector_norm(X - L_new - E_new, ord=2) / torch.linalg.vector_norm(X, ord=2)
            if err < tol:
                print(f"Convered after {iters} iterations")
                return L_new, E_new
            # if self.converged(L, E, X, L_new, E_new, tol) or iters >= max_iter:
            #     print(f"Convered after {iters} iterations")
            #     return L_new, E_new
            else:
                L, E = L_new, E_new
                print(torch.max(X - L - E))
        

device = torch.device("cuda")

# Load Data
X = np.array(Image.open(r'frame_0055.jpg'))

start_time = time.time()

# add noise(make some pixels black at the rate of 10%)
k = np.random.rand(X.shape[0], X.shape[1]) > 0.1
K = np.empty((X.shape[0], X.shape[1], 0), np.uint8)
for i in range (3):
    K = np.append(K, k.reshape(X.shape[0], X.shape[1], 1), axis = 2)
X_bar = X * K

# image denoising
TRPCA = TRPCA()
L, E = TRPCA.ADMM(X_bar)
L = L.detach().cpu().numpy()
E = E.detach().cpu().numpy()
L = np.array(L).astype(np.uint8)
E = np.array(E).astype(np.uint8)
end_time = time.time()
print(end_time-start_time)
plt.subplot(131)
plt.imshow(X)
plt.title('original image')
plt.subplot(132)
plt.imshow(X_bar)
plt.title('image with noise')
plt.subplot(133)
plt.imshow(L)
plt.title('recovered image')
plt.show()