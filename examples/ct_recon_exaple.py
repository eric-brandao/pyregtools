import numpy as np
import matplotlib.pyplot as plt
from pyregtools.toyproblems.ct_recon import CTReconstruction
from pyregtools.regsolvers import csvd, tikhonov
from pyregtools.regchoice import l_curve

#%%
problem = CTReconstruction(shape=(32, 32), size=1.0)
problem.sensing_mtx(angles=np.linspace(0, 180, 32, endpoint=False),  n_rays=48)
problem.create_phantom()
problem.noiseless_meas()
problem.add_noise(photon_count=1e5, seed=0)
problem.plot_true_phantom()
problem.plot_noisy_sinogram()

#%%
u,s,v = csvd(problem.A)
lam_opt = l_curve(u, s, problem.b_noisy, plotit=True)
x_est = tikhonov(u, s, v, problem.b_noisy, lambd_value=lam_opt)
x_est = np.reshape(x_est, problem.shape)
fig, ax = plt.subplots(1, 2, figsize=(8, 4))
ax[0].imshow(problem.x_true, origin="lower")
ax[0].set_title("True")
ax[1].imshow(x_est, origin="lower")
ax[1].set_title("Tikhonov")
plt.tight_layout()
plt.show()