import numpy as np
import matplotlib.pyplot as plt
from pyregtools.toyproblems.sound_field_2D import SoundField2D
from pyregtools.regsolvers import csvd, tikhonov
from pyregtools.regchoice import l_curve

#%% Set up the Foward problem
problem = SoundField2D(c0 = 340, freq = 2000) # instantiate
problem.set_mic_array(x_len = 0.3, z_len = 0.3, n_x = 15, n_z = 15)
problem.smooth_sf(q = -2)
problem.add_noise(snr = 30, seed = 0)
problem.plot_measured_field(coord = problem.coord, pres = problem.b_noisy)

#%% Set up the inverse problem
problem.get_sens_mtx(nwaves = 180)
u, s, v = csvd(problem.A)
lam_opt = l_curve(u, s, problem.b_noisy, plotit = False)
x_est = tikhonov(u, s, v, problem.b_noisy, lam_opt)
problem.plot_solution_field(x_est)

#%% Reconstruction
coord_recon, pres_recon = problem.reconstruct_pres(x_est, x_len = 0.5, z_len = 0.5, 
                                                   n_x = 50, n_z = 50)
problem.plot_measured_field(coord = coord_recon, pres = pres_recon)


ref = SoundField2D(c0 = 340, freq = problem.freq) # instantiate
ref.set_mic_array(x_len = 0.5, z_len = 0.5, n_x = 50, n_z = 50)
ref.smooth_sf(q = -2)
ref.plot_measured_field(coord = ref.coord, pres = ref.b_true)
plt.show()

