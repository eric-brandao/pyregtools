# Changelog

All notable changes to PyRegTools will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project follows [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.1.0]

First public release of PyRegTools, consolidating numerical tools developed over several years of research and teaching in discrete inverse problems.

### Added

- Classical regularization methods, including Tikhonov regularization, truncated singular value decomposition (TSVD), and selective singular value decomposition (SSVD).
- Automatic regularization parameter selection using the L-curve, generalized cross-validation, discrepancy principle, and normalized cumulative periodogram.
- Iterative solvers, including Landweber, Landweber–Cimmino, ART, and CGLS.
- Convex optimization-based regularization methods, including constrained formulations and sparsity-promoting solutions.
- Support for real- and complex-valued discrete inverse problems.
- Matrix-free iterative formulations where applicable.
- Tools for investigating singular value spectra, Picard conditions, regularization paths, residual norms, and solution errors.
- Six physically motivated benchmark inverse problems:
  - Gravity surveying.
  - Heat conduction in a semi-infinite rod.
  - Acoustic sound field reconstruction.
  - Multi-exponential decay.
  - Image deblurring.
  - Computed tomography.
- Jupyter notebook tutorials and standalone Python examples.
- Automated tests for numerical methods, benchmark problems, and package functionality.
- Sphinx documentation, including mathematical descriptions and an API reference.
- Python package distribution and installation infrastructure.
- Software licensing and citation metadata.

[Unreleased]: https://github.com/eric-brandao/pyregtools/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/eric-brandao/pyregtools/releases/tag/v0.1.0