# Example: Small-angle neutron scattering (SANS) with pyausaxs
# Make sure you've read the basic example first (1_debye_scattering.py)

import pyausaxs as ausaxs
import matplotlib.pyplot as plt

# Calculations use X-rays unless told otherwise. Switch the probe to neutrons:
ausaxs.settings.scattering(radiation="neutron")

# Hydrogen and deuterium scatter neutrons very differently, so the solvent matters. The default is pure D2O.
# A contrast-variation series calculates the same molecule in several H2O/D2O mixtures.
# The scattering lengths of the atoms are fixed when the structure is read, so set the solvent before creating the molecule.
plt.figure(figsize=(10, 6))
for d2o in [0, 0.42, 1]:
    ausaxs.settings.neutron(d2o_fraction=d2o)
    mol = ausaxs.create_molecule("tests/files/2epe.pdb")
    mol.hydrate()
    q, Iq = mol.debye()
    plt.plot(q, Iq, label=f"{100*d2o:.0f}% D2O")

# This structure has no hydrogens, so AUSAXS adds implicit ones to the atoms that carry them. Their exchangeable part
# (hydrogens bound to N, O or S) takes the isotope composition of the solvent; `exchange_efficiency` sets how much of it does.
#
# For more accurate results, supply a structure with explicit hydrogens and keep them. In D2O, put deuterium on the
# exchangeable sites yourself: explicit hydrogens are used as they are. For example, with PDBFixer (pass a force field,
# or the bonds to hydrogen come out too long):
#
#   from pdbfixer import PDBFixer
#   from openmm.app import ForceField, PDBFile
#   fixer = PDBFixer("tests/files/2epe.pdb")
#   fixer.removeHeterogens(keepWater=False)
#   fixer.addMissingHydrogens(7.0, forcefield=ForceField("amber14-all.xml"))
#   with open("2epe_H.pdb", "w") as f:
#       PDBFile.writeFile(fixer.topology, fixer.positions, f)
#
#   ausaxs.settings.molecule(hydrogens="keep")
#   mol = ausaxs.create_molecule("2epe_H.pdb")
#
# A fit result records the probe and solvent it was made with, see `FitResult.probe()`.

plt.xlabel("q")
plt.ylabel("I(q)")
plt.loglog()
plt.legend()
plt.show()
