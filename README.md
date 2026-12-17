# PyRegTools

**Python tools for solving, regularizing and investigating discrete inverse problems.**

<p align="center">
  <img src="https://raw.githubusercontent.com/eric-brandao/pyregtools/master/assets/LogoPyregtools.png"
       alt="PyRegTools logo" width="220">
</p>

<h1 align="center">PyRegTools</h1>

[![Python](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](https://github.com/eric-brandao/pyregtools/blob/main/LICENSE)
[![Documentation](https://readthedocs.org/projects/pyregtools/badge/?version=latest)](https://pyregtools.readthedocs.io/en/latest/)
[![PyPI](https://img.shields.io/pypi/v/pyregtools.svg)](https://pypi.org/project/pyregtools/)

<p align="center">
  Python tools for solving, regularizing and investigating
  discrete inverse problems.
</p>

## Overview

PyRegTools is a Python package for solving discrete ill-posed inverse problems, with particular emphasis on regularization methods, automatic regularization parameter selection and the numerical investigation of inverse problems arising in physics and engineering.

The package consolidates numerical tools developed over more than five years of academic research into a unified and documented computational framework. It supports real- and complex-valued inverse problems and combines classical regularization techniques, iterative solvers and convex optimization methods.

PyRegTools also provides a collection of physically motivated test problems and accompanying Jupyter notebooks, designed to facilitate numerical experimentation, algorithm validation, research and education.

## Motivation

Discrete inverse problems arise in many scientific and engineering applications in which quantities of interest cannot be measured directly and must instead be estimated from indirect and potentially noisy observations.

Such problems are often ill-posed, requiring regularization to obtain stable and physically meaningful solutions. The choice of a suitable regularization method and its associated parameters is therefore an essential part of the inversion process.

PyRegTools was developed to provide an accessible Python framework in which researchers can not only compute regularized solutions but also investigate the behavior of regularization algorithms, the influence of measurement noise and the relationship between the physical forward problem and the quality of the reconstructed solution.

The package draws inspiration from the work of Per Christian Hansen, particularly his book *Discrete Inverse Problems: Insight and Algorithms* and the MATLAB package *Regularization Tools*, while incorporating additional functionality motivated by practical research applications.

## Main features

### Direct and optimization-based solvers

- Least-squares solutions.
- Compact singular value decomposition (SVD).
- Standard-form Tikhonov regularization.
- Truncated singular value decomposition (TSVD).
- Selectively filtered singular value decomposition (SSVD).
- Ridge and Lasso regression.
- Constrained regularization and non-negative solutions through CVXPY.
- Support for real- and complex-valued inverse problems.

### Regularization parameter selection

- L-curve criterion.
- Discrete L-curve corner detection.
- Generalized cross-validation (GCV).
- Discrepancy principle.
- Normalized cumulative periodogram (NCP).

### Iterative regularization

- Landweber iteration.
- Landweber–Cimmino iteration.
- Algebraic Reconstruction Technique (ART).
- Conjugate Gradient Least Squares (CGLS).
- Matrix-free inversion through SciPy's `LinearOperator` interface for supported solvers.
- Solution histories for investigating semi-convergence and early stopping.

### Numerical analysis and visualization

- Discrete Picard condition analysis.
- Regularization path visualization.
- Residual and solution norm analysis.
- Reconstruction error metrics.
- Measurement noise simulation.

## Installation

PyRegTools requires Python 3.12 or later.

### Installation from PyPI

The recommended way to install PyRegTools is through pip:

```bash
pip install pyregtools
```

### Installation from source

To install the latest development version, clone the GitHub repository:

```bash
git clone https://github.com/eric-brandao/pyregtools.git
cd pyregtools
pip install .
```

### Development installation

For developers and contributors, an editable installation is recommended:

```bash
pip install -e ".[dev]"
```

The required dependencies are installed automatically by pip.

## Quick start

The following example illustrates the reconstruction of a density distribution from noisy gravity measurements using Tikhonov regularization and automatic regularization parameter selection through the L-curve criterion.

```python
import numpy as np
import matplotlib.pyplot as plt

from pyregtools.toyproblems import Gravity1D
from pyregtools.regsolvers import csvd, tikhonov
from pyregtools.regchoice import l_curve

# Define the forward problem
problem = Gravity1D(lb=0, ub=1, d=0.5)
problem.sample_rho_mp(L=64)
problem.sample_g(M=64)
problem.sens_mtx()

# Define the source field and simulate measurements
problem.multi_density_sin(
    amplitude=[1.0, 0.5],
    kx=[np.pi, 2*np.pi]
)
problem.noiseless_meas()
problem.add_noise(snr=30, seed=0)

# Compute the compact SVD
u, s, v = csvd(problem.A)

# Select the regularization parameter
lam_opt = l_curve(u, s, problem.b_noisy, plotit=True)

# Compute the regularized solution
x_est = tikhonov(u, s, v, problem.b_noisy, lam_opt)

# Compare the original and reconstructed solutions
plt.figure(figsize=(6, 3))
plt.plot(problem.x, problem.x_true, "--k", label="True")
plt.plot(problem.x, x_est, label="Estimated")
plt.xlabel("Position [m]")
plt.ylabel("Density [kg/m]")
plt.legend()
plt.grid(linestyle="--")
plt.tight_layout()
plt.show()
```

This example illustrates a typical workflow in PyRegTools: defining a physical forward problem, simulating noisy measurements, selecting a regularization parameter and computing a regularized solution.

The regularization routines can also be applied directly to user-defined sensing matrices and measurement vectors, independently of the built-in test problems.

## Physically motivated test problems

PyRegTools provides six test problems representing different physical phenomena and mathematical sources of ill-posedness.

| Test problem | Class | Inverse problem |
|---|---|---|
| Gravity surveying | `Gravity1D` | Reconstruction of a density distribution from gravity measurements. |
| Heat conduction | `TempSemiInfRod` | Estimation of a time-dependent thermal source from remote temperature measurements. |
| Acoustic holography | `SoundField2D` | Sound field reconstruction through plane-wave expansion using microphone array measurements. |
| Multi-exponential decay | `MultiDecay` | Estimation of exponential decay components from time-domain measurements. |
| Image deblurring | `ImageDeblur` | Reconstruction of images from blurred and noisy observations. |
| Computed tomography | `CTReconstruction` | Reconstruction of a spatial attenuation distribution from projection measurements. |

The test problems allow users to investigate the influence of physical parameters, measurement configurations, discretization and noise on the behavior of regularization algorithms.

They provide a controlled environment in which reconstructed solutions can be compared with known reference solutions.

## Tutorials and Jupyter notebooks

A collection of self-contained Jupyter notebooks combines theoretical background, physical modeling and numerical experiments.

| Notebook | Main topics |
|---|---|
| [Gravity surveying](notebooks/gravity_survey.ipynb) | Ill-conditioning, SVD, Picard analysis and classical regularization methods. |
| [Heat conduction](notebooks/temperature_inf_rod.ipynb) | Diffusive inverse problems and regularization. |
| [Sound field reconstruction](notebooks/sound_field_2D.ipynb) | Complex-valued inverse problems and acoustic holography. |
| [Multi-exponential decay](notebooks/multi_exp_decay.ipynb) | Sparse solutions, Lasso regression and cross-validation. |
| [Image deblurring](notebooks/image_deblurring.ipynb) | Large-scale inverse problems and matrix-free iterative solvers. |
| [Computed tomography](notebooks/tomography.ipynb) | Algebraic reconstruction, iterative regularization and stopping criteria. |

The notebooks are intended both as tutorials for new users and as reproducible numerical experiments for investigating the properties of inverse problems and regularization methods.

Additional standalone Python scripts are available in the [examples](examples/) directory.

## Package organization

The package is organized into five main modules:

| Module | Description |
|---|---|
| `pyregtools.regsolvers` | Direct and optimization-based regularization methods. |
| `pyregtools.regchoice` | Regularization parameter-choice methods. |
| `pyregtools.iterativesolvers` | Iterative reconstruction and regularization algorithms. |
| `pyregtools.toyproblems` | Physically motivated test problems and forward models. |
| `pyregtools.utils` | Numerical analysis, error metrics and visualization utilities. |

This modular organization allows users to combine individual functionalities according to the requirements of their own inverse problems.

## Documentation

The complete PyRegTools documentation is available at:

**https://pyregtools.readthedocs.io/en/latest/**

The documentation includes installation instructions, an API reference, mathematical descriptions of the implemented methods, and a collection of Jupyter notebook tutorials covering physically motivated inverse problems.

Standalone Python examples and the original Jupyter notebooks are also available in the GitHub repository.

## Testing and numerical validation

PyRegTools includes automated tests covering numerical solvers, regularization parameter-choice methods, iterative algorithms and physical test problems.

Selected numerical implementations are also compared against reference results generated using Per Christian Hansen's MATLAB Regularization Tools.

The test suite can be executed from the root directory of the repository:

```bash
pip install -e ".[test]"
python -m pytest tests/
```

Reference data and the corresponding MATLAB scripts are available in the [tests](tests/) directory.

## Related software

PyRegTools is inspired by established numerical tools for discrete inverse problems, particularly Regularization Tools, IR Tools and AIR Tools II.

Related packages in the Python ecosystem include PyLops, RegPy and TRIPs-Py, which provide complementary approaches to inverse problems and mathematical regularization.

PyRegTools emphasizes the combination of classical regularization methods, parameter-choice strategies, real- and complex-valued systems, convex optimization and physically motivated numerical experiments within a unified Python framework.

## Contributing

Contributions from researchers, developers and students are welcome.

Potential contributions include:

- Bug reports and numerical corrections.
- Improvements to documentation and examples.
- Additional numerical tests and validation studies.
- Suggestions for regularization methods and parameter-choice strategies.
- New physically motivated test problems.

Questions, suggestions and bug reports can be submitted through the repository's issue tracker.

## Citation

If you use PyRegTools in your research, please cite the software.

Citation metadata is provided in the [CITATION.cff](https://github.com/eric-brandao/pyregtools/blob/master/CITATION.cff) file. A formatted citation and BibTeX entry can also be obtained through the **Cite this repository** option on GitHub.

A permanent DOI and an associated scientific publication will be provided when available.

## References

- Hansen, P. C. (2010). *Discrete Inverse Problems: Insight and Algorithms*. Society for Industrial and Applied Mathematics (SIAM). https://doi.org/10.1137/1.9780898718836

- Hansen, P. C. (2007). Regularization Tools version 4.0 for MATLAB 7.3. *Numerical Algorithms*, 46, 189–194. https://doi.org/10.1007/s11075-007-9136-9

## Acknowledgements

The development of PyRegTools has been motivated by research and teaching activities in inverse problems and acoustical engineering at the Federal University of Santa Maria (UFSM), Brazil.

The author acknowledges the work of Per Christian Hansen and other researchers whose contributions to the theory and numerical treatment of discrete inverse problems have provided the mathematical foundations for many of the methods implemented in this package.

## License

PyRegTools is distributed under the MIT License.
See [LICENSE](LICENSE) for details.

Third-party images included in the package retain their
original licenses. Attribution and licensing information
are provided in
[src/pyregtools/data/photo_lic.txt](src/pyregtools/data/photo_lic.txt).