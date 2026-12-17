import numpy as np
import matplotlib.pyplot as plt
from pyregtools.toyproblems.multi_decay import MultiDecay
from pyregtools.regsolvers import csvd, tikhonov, cvx_reg
from pyregtools.regchoice import l_curve

#%% Set problem
problem = MultiDecay(t_max = 2, fs = 100) # instantiate
problem.compose_decay(t_decays = (0.5, 1.00), amps = (1.0, 0.25), amp_int_noise = 0.0001)
problem.add_noise(snr = 30) # add some noise

#%% Inverse problem setting
problem.sensing_mtx(time_decay_range = (1e-3, 3), num_cand_decay = 250,
                    include_int_noise = True)
print("Shape of matrix with candidate decays: {}".format(problem.A.shape))

#%% Plotting
problem.plot_edc()
plt.show()


