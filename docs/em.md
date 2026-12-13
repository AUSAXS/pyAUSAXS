# EM maps

Validate an electron microscopy map against SAXS data. The voxels of the map above a cutoff form a dummy structure, whose scattering is fitted to the data, and the cutoff is scanned for the one that fits best. Cutoffs are given as levels: multiples of the root-mean-square of the map, as in PyMOL.

```python
emap = ausaxs.read_em_map("emd_24889.map")
fit = emap.fit("SASDJG5.dat", levels=(6, 15))
print(fit.level(), fit.mass(), fit.chi2r())
fit.plot_landscape()
```

## read_em_map
```python
ausaxs.read_em_map(filename: str) -> EMMap
```
Read a map in the MRC/CCP4 format (`.map`, `.mrc` or `.ccp4`).

## EMMap

| Method | Description |
|--------|-------------|
| `fit(data, levels=None)` | Fit the map to a dataset, given as a file name or a [`Datafile`](data.md#datasets), by scanning the levels from `levels[0]` to `levels[1]`. Without `levels`, the `"alpha_levels"` setting is scanned. Returns an `EMFitResult`. |
| `mass(level)` | The approximate mass in kDa of the dummy structure at a level. |
| `save_model(level, path)` | Save the dummy structure at a level as a PDB file, to view it next to the map. |

Lower levels give larger dummy structures, which take longer to fit. The [EM settings](settings.md#em-maps) choose how densely the map is sampled, and whether the dummy structures get a hydration shell.

## EMFitResult
An `EMFitResult` is a [`FitResult`](fitting.md#fitresult), whose fit parameters include the `cutoff` in the units of the map. In addition:

| Method | Returns |
|--------|---------|
| `level()` | The optimal level. |
| `mass()` | The approximate mass in kDa of the dummy structure at the optimal level. |
| `landscape(which="evaluated")` | `(level, chi2r, mass)` of the scan, sorted by level. `which` is `"evaluated"` for every level evaluated, `"smoothed"` for the moving average of the scan near its minimum, `"minima"` for the local minima of the smoothed scan, or `"near_minimum"` for the levels sampled around the minimum to average out the noise of the hydration shell. |
| `plot_landscape(mass_axis=False)` | A matplotlib figure of the scan, its smoothed version and minima, and the optimum, against the level or the mass. Needs `pyausaxs[plots]`. |

The hydration shell makes the $\chi^2$ noisy near the minimum. The spread of the $\chi^2_r$ of `landscape("near_minimum")` shows how much of a difference between two fits is noise, and its mean is a more honest figure than the minimum. Several minima of similar $\chi^2_r$ mean that the data cannot choose between their dummy structures.
