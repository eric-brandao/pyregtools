import numpy as np
import matplotlib.pyplot as plt
import scipy
from pyregtools.toyproblems import ImageDeblur
from pyregtools.iterativesolvers import cgls
from pyregtools.regchoice import lcurve_discrete
from pyregtools.utils import nmse_fun

# Small image so we can also construct the explicit matrix.
problem = ImageDeblur(image_name="moon.png", shape=(256, 256))
problem.gaussian_psf(sigma=2.5)
problem.blur_fft()
problem.add_noise(snr=50, seed=42)
b_noisy = problem.b_noisy.ravel(order="C")
b_true = problem.b_true.ravel(order="C")

fig, ax = plt.subplots(1, 3, figsize=(12, 4))
ax[0].imshow(problem.b_true, cmap="gray", vmin=0, vmax=1)
im = ax[1].imshow(problem.psf, cmap="viridis")
ax[1].set_title("Gaussian PSF")
ax[2].imshow(problem.b_noisy, cmap="gray", vmin=0, vmax=1)
ax[2].set_title("Blurred and noisy image")
for a in ax:
    a.axis("off")
fig.colorbar(im, ax=ax[1])
plt.tight_layout()

#%% Setting up for CGLS
M, L = problem.shape
N = M * L
H = problem.H_fft
# Linear Operators (forward and adjoint)
def matvec(x):
    X = x.reshape(M, L)
    B = np.fft.ifft2(H * np.fft.fft2(X))
    return B.real.ravel()

def rmatvec(y):
    Y = y.reshape(M, L)
    X = np.fft.ifft2(np.conj(H) * np.fft.fft2(Y))
    return X.real.ravel()

Aop = scipy.sparse.linalg.LinearOperator(shape=(N, N), matvec=matvec, rmatvec=rmatvec,
    dtype=float)

#%% Running CGLS
num_iterations = 200
x_lop, sol_norms, res_norms = cgls(Aop, b_noisy, max_it=num_iterations) # LOP

#%% Using discrete L-curve to find optimal solution
kl = lcurve_discrete(res_norms, sol_norms, plotit=True)
x_est = np.reshape(x_lop[:,kl], problem.shape, order="C")

#%% Plotting original and deblurred image
fig, ax = plt.subplots(1, 2, figsize=(8, 4))
ax[0].imshow(problem.b_true, cmap="gray", vmin=0, vmax=1)
ax[0].set_title("Original image")
ax[1].imshow(x_est, cmap="gray", vmin=0, vmax=1)
ax[1].set_title("Reconstructed image (CGLS)")
for a in ax:
    a.axis("off")
plt.tight_layout()
plt.show()

