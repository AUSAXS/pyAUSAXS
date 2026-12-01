<h1 align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/AUSAXS/pyAUSAXS/media/title-dark.svg">
  <img alt="pyAUSAXS" src="https://raw.githubusercontent.com/AUSAXS/pyAUSAXS/media/title-light.svg" width="81%">
</picture>
</h1>

[![PyPI](https://img.shields.io/pypi/v/pyausaxs)](https://pypi.org/project/pyausaxs/)
[![Python](https://img.shields.io/badge/python-%E2%89%A53.10-blue)](https://python.org/downloads)
[![downloads](https://img.shields.io/pypi/dm/pyausaxs)](https://pypistats.org/packages/pyausaxs)
[![license](https://img.shields.io/github/license/AUSAXS/pyAUSAXS)](https://github.com/AUSAXS/pyAUSAXS/blob/master/LICENSE)

<div align="center">
<a href="https://ausaxs.github.io/playground/notebook/"><img align="top" alt="Try it in your browser" src="https://raw.githubusercontent.com/AUSAXS/pyAUSAXS/media/btn_playground-auto.svg" width="100%"></a>
</div>
<div align="center">
<a href="https://ausaxs.github.io/why-ausaxs/"><img align="top" alt="Why AUSAXS" src="https://raw.githubusercontent.com/AUSAXS/AUSAXS/media/btn_why-auto.svg" width="33%"></a><a href="https://ausaxs.github.io/pyausaxs/first-steps/"><img align="top" alt="Getting started" src="https://raw.githubusercontent.com/AUSAXS/AUSAXS/media/btn_start-auto.svg" width="33%"></a><a href="https://ausaxs.github.io/pyausaxs/"><img align="top" alt="Docs" src="https://raw.githubusercontent.com/AUSAXS/AUSAXS/media/btn_docs-auto.svg" width="33%"></a>
</div>
<br>

**pyAUSAXS** is the Python package of [AUSAXS](https://github.com/AUSAXS/AUSAXS), a fast small-angle scattering calculator. It predicts
SAXS and SANS profiles of proteins and other biomolecules, fits them to experimental data, and returns every result as a NumPy array.
It runs the same C++ engine as the AUSAXS command-line program, on Linux, macOS and Windows.

**Try it without installing anything:** the [AUSAXS playground](https://ausaxs.github.io/playground/notebook/) runs pyAUSAXS in your
browser, on the example files or on your own structures and data. Nothing leaves your computer.

# Features
- **[SAXS profiles](https://ausaxs.github.io/pyausaxs/scattering-profiles/)** of PDB, mmCIF and XYZ structures, with explicit hydration
  shell and excluded volume, or as a pure Debye sum
- **[SAXS fitting](https://ausaxs.github.io/pyausaxs/fitting/)** to experimental data, or AUSAXS inside your own fit
- **[SANS profiles](https://ausaxs.github.io/applications/sans/)** in any H₂O/D₂O mixture
- **[MD trajectories](https://ausaxs.github.io/pyausaxs/trajectories/)** and ensembles, frame by frame
- **[Gradients](https://ausaxs.github.io/pyausaxs/gradients/)** of the Debye equation with respect to the atomic coordinates, for
  refinement and machine learning
- **[Debye scattering](https://ausaxs.github.io/pyausaxs/shapes/)** of geometric shapes, and of
  [crystals and nanoparticles](https://ausaxs.github.io/applications/crystals/)

AUSAXS is the fastest SAS program available: hundreds of thousands of atoms in seconds on the CPU. See the
[benchmarks](https://ausaxs.github.io/why-ausaxs/#speed).

# Installation
pyAUSAXS needs Python 3.10 or newer, and comes with prebuilt libraries for Linux, macOS and Windows:
```bash
python -m pip install pyausaxs
```
Install `pyausaxs[plots]` to also get matplotlib, or `pyausaxs[all]` for the graphical interface as well. The `ausaxs`
[command-line tools](https://ausaxs.github.io/documentation/) are installed with it. If the installation fails, see the
[troubleshooting](https://ausaxs.github.io/getting-started/troubleshooting/) page.

# Example
Fit hen egg-white lysozyme, [2epe.pdb](https://raw.githubusercontent.com/AUSAXS/AUSAXS/master/tests/files/2epe.pdb), to a SAXS
measurement of it, [2epe.dat](https://raw.githubusercontent.com/AUSAXS/AUSAXS/master/tests/files/2epe.dat):
```python
import pyausaxs as ausaxs
import matplotlib.pyplot as plt

mol = ausaxs.create_molecule("2epe.pdb")
mol.hydrate()                      # place a hydration shell around it
q, I = mol.debye()                 # the SAXS profile, as two NumPy arrays
fit = mol.fit("2epe.dat")          # fit it to the measurement
fit.plot()                         # the data, the fitted profile and the residuals
plt.show()
```
The [first steps](https://ausaxs.github.io/pyausaxs/first-steps/) guide goes through it in detail. Every function and setting is listed in
the [API reference](https://ausaxs.github.io/pyausaxs/reference/), and the [examples](https://github.com/AUSAXS/pyAUSAXS/tree/master/examples)
folder has complete, runnable scripts.

# Contributing
Encountering problems, have feedback or suggestions, or considering contributing? Please check out the
[contributor guidelines](https://github.com/AUSAXS/pyAUSAXS/blob/master/CONTRIBUTING.md).

# References
- [Small-angle X-ray scattering profile calculation for high-resolution models of biomacromolecules](https://doi.org/10.1107/S160057672500562X)  
(_J. Appl. Cryst._ 2025)
- [Validation of electron-microscopy maps using solution small-angle X-ray scattering](https://doi.org/10.1107/S2059798324005497)  
(_Acta Cryst. D_ 2024)
- [Small-angle solution scattering: from fundamental theory to practical approximations](https://doi.org/10.1088/1361-6633/aead1d)  
(_Rep. Prog. Phys._ 2026)

_This project is licenced under the GNU Lesser General Public Licence v3.0. Supported by grants DFF 1026-00209B and DFG HU 1971/3-2._
