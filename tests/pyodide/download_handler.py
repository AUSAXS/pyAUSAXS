# Downloads in Pyodide: the backend has no libcurl, and asks pyAUSAXS for the definition of a residue it does not know.
# Run by run_in_pyodide.mjs. Node.js has no synchronous XMLHttpRequest, so the browser download is replaced by one that
# serves the definition of glycerol from the test files.
import pyausaxs as ausaxs
import pyausaxs.browser as browser

requested = []
def fetch(url):
    requested.append(url)
    if url != "https://files.rcsb.org/ligands/view/GOL.cif":
        raise OSError("not found")
    with open("tests/files/GOL.cif", "rb") as f:
        return f.read()
browser.fetch = fetch

# part of a protein, with a ligand
def structure(path, ligand):
    lines = [line for line in open("tests/files/2epe.pdb") if line.startswith("ATOM")][:200]
    atoms = [("C1", 10.0, 10.0, "C"), ("O1", 11.2, 10.0, "O"), ("C2", 9.3, 11.3, "C"),
             ("O2", 8.0, 11.3, "O"), ("C3", 10.0, 12.5, "C"), ("O3", 9.3, 13.7, "O")]
    for i, (name, x, y, element) in enumerate(atoms):
        lines.append(f"HETATM{9001 + i:5d}  {name:<3s} {ligand} A 901    {x:8.3f}{y:8.3f}{10.0:8.3f}{1.0:6.2f}{20.0:6.2f}          {element:>2s}\n")
    with open(path, "w") as f:
        f.writelines(lines)

# downloaded through the handler
structure("ligand.pdb", "GOL")
mol = ausaxs.create_molecule("ligand.pdb")
assert requested == ["https://files.rcsb.org/ligands/view/GOL.cif"], requested
print(f"GOL: Rg {mol.Rg():.2f} Å")

# a failed download fails the residue, as before, instead of the backend
structure("unknown.pdb", "EDO")
try:
    ausaxs.create_molecule("unknown.pdb")
except RuntimeError as e:
    assert "unknown residues" in str(e), e
else:
    raise AssertionError("a residue that could not be downloaded was accepted")
assert requested[-1] == "https://files.rcsb.org/ligands/view/EDO.cif", requested
