.. PyRegTools documentation master file.

PyRegTools
==========

**Python tools for solving, regularizing and investigating
discrete inverse problems.**

PyRegTools is a Python package for solving discrete ill-posed inverse
problems, with particular emphasis on regularization methods, automatic
regularization parameter selection, and numerical investigations of
inverse problems arising in physics and engineering.

The package supports real- and complex-valued inverse problems and
provides classical regularization techniques, iterative solvers,
convex optimization methods, and tools for numerical analysis and
visualization.

PyRegTools also includes a collection of physically motivated benchmark
inverse problems and accompanying Jupyter notebooks, designed to
support numerical experimentation, algorithm validation, research,
and education.

The mathematical foundations of the implemented methods are presented
throughout the API reference and the accompanying tutorials, together
with practical examples and references to the relevant literature.

.. toctree::
   :maxdepth: 2
   :caption: User Guide

   installation
   getting_started

.. toctree::
   :maxdepth: 1
   :caption: API Reference

   api/regsolvers
   api/regchoice
   api/iterativesolvers
   api/toyproblems
   api/utils

.. toctree::
   :maxdepth: 2
   :caption: Tutorials and Examples

   examples

.. toctree::
   :maxdepth: 1
   :caption: Project Information

   citation