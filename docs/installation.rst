Installation
============

Requirements
------------

PyRegTools requires Python 3.12 or newer.

It is recommended to install PyRegTools in a dedicated Python
environment to avoid conflicts with other packages.

Creating a Conda environment
----------------------------

If you use Anaconda or Miniconda, create a new environment with:

.. code-block:: bash

   conda create -n pyregtools python=3.12

Activate the environment with:

.. code-block:: bash

   conda activate pyregtools

Installing PyRegTools
---------------------

Installation from PyPI
~~~~~~~~~~~~~~~~~~~~~~

The recommended way to install PyRegTools is through pip:

.. code-block:: bash

   python -m pip install pyregtools

The required dependencies are installed automatically.

Installation from source
~~~~~~~~~~~~~~~~~~~~~~~~

Alternatively, PyRegTools can be installed directly from its
`GitHub repository <https://github.com/eric-brandao/pyregtools>`_.

Clone the repository:

.. code-block:: bash

   git clone https://github.com/eric-brandao/pyregtools.git
   cd pyregtools

Then install PyRegTools and its dependencies:

.. code-block:: bash

   python -m pip install .

Development installation
~~~~~~~~~~~~~~~~~~~~~~~~

If you intend to modify PyRegTools or contribute to its development,
clone the repository as described above and install the package in
editable mode together with the development dependencies:

.. code-block:: bash

   python -m pip install -e ".[dev]"

This installation includes the tools required for testing, building
the documentation, working with Jupyter notebooks, and preparing
package distributions.

Verifying the installation
--------------------------

To verify that PyRegTools has been installed successfully, run:

.. code-block:: bash

   python -m pip show pyregtools

To check that the package can be imported, run:

.. code-block:: bash

   python -c "import pyregtools; print('PyRegTools imported successfully')"

You can also check for dependency conflicts with:

.. code-block:: bash

   python -m pip check

For practical examples of how to use PyRegTools, see the
:doc:`getting_started` section.