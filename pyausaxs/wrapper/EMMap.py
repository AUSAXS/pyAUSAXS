from .AUSAXS import AUSAXS, _check_error_code, _ptr_to_array
from .BackendObject import BackendObject
from .Datafile import Datafile
from .FitResult import FitResult
from .settings import settings
from pyausaxs.signatures import register
from typing import TYPE_CHECKING
import ctypes as ct
import numpy as np

register({
    "em_map_read": (
        [
            ct.c_char_p,         # filename
            ct.POINTER(ct.c_int) # status (0 = success)
        ],
        ct.c_int                 # return map id
    ),
    "em_map_mass": (
        [
            ct.c_int,                # map id
            ct.c_double,             # level
            ct.POINTER(ct.c_double), # mass (output)
            ct.POINTER(ct.c_int)     # status (0 = success)
        ],
        None
    ),
    "em_map_save_model": (
        [
            ct.c_int,            # map id
            ct.c_double,         # level
            ct.c_char_p,         # path
            ct.POINTER(ct.c_int) # status (0 = success)
        ],
        None
    ),
    "em_map_fit": (
        [
            ct.c_int,            # map id
            ct.c_int,            # data id
            ct.c_double,         # lowest level
            ct.c_double,         # highest level
            ct.POINTER(ct.c_int) # status (0 = success)
        ],
        ct.c_int                 # return fit id
    ),
    "em_fit_get_info": (
        [
            ct.c_int,                # fit id
            ct.POINTER(ct.c_double), # level (output)
            ct.POINTER(ct.c_double), # mass (output)
            ct.POINTER(ct.c_int)     # status (0 = success)
        ],
        None
    ),
    "em_fit_get_landscape": (
        [
            ct.c_int,                            # fit id
            ct.c_char_p,                         # name of the landscape
            ct.POINTER(ct.POINTER(ct.c_double)), # level (output)
            ct.POINTER(ct.POINTER(ct.c_double)), # reduced chi2 (output)
            ct.POINTER(ct.POINTER(ct.c_double)), # mass (output)
            ct.POINTER(ct.c_int),                # n_points (output)
            ct.POINTER(ct.c_int)                 # status (0 = success)
        ],
        ct.c_int                                 # return data id
    ),
})

if TYPE_CHECKING:
    from matplotlib.figure import Figure

_LANDSCAPES = ("evaluated", "smoothed", "minima", "near_minimum")

class EMFitResult(FitResult):
    """The result of fitting an EM map to a dataset: a `FitResult`, with the optimal level and the χ² landscape of the scan."""

    def __init__(self, id: int):
        super().__init__(id)
        self._em_info: dict[str, float] = {}
        self._landscapes: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    def _get_em_info(self) -> None:
        if self._em_info: return
        level, mass, status = ct.c_double(), ct.c_double(), ct.c_int()
        AUSAXS().lib().functions.em_fit_get_info(self._get_id(), ct.byref(level), ct.byref(mass), ct.byref(status))
        _check_error_code(status, "em_fit_get_info")
        self._em_info = {"level": level.value, "mass": mass.value}

    def level(self) -> float:
        """The optimal cutoff, as a level in units of the root-mean-square of the map; the level of PyMOL."""
        self._get_em_info()
        return self._em_info["level"]

    def mass(self) -> float:
        """The approximate mass in kDa of the dummy structure at the optimal level."""
        self._get_em_info()
        return self._em_info["mass"]

    def landscape(self, which: str = "evaluated") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        A χ² landscape of the scan over the levels, as (level, reduced χ², mass in kDa), sorted by level.
        param which: "evaluated" for every level evaluated during the scan, "smoothed" for its moving average near the minimum,
                     "minima" for the local minima of the smoothed scan, or "near_minimum" for the levels sampled around the
                     minimum to average out the noise of the hydration shell. The last is empty without hydration.
        """
        if which not in _LANDSCAPES:
            raise ValueError(f'Unknown landscape "{which}". Choose one of: {", ".join(_LANDSCAPES)}.')
        if which in self._landscapes: return self._landscapes[which]

        ausaxs = AUSAXS()
        level_ptr = ct.POINTER(ct.c_double)()
        chi2r_ptr = ct.POINTER(ct.c_double)()
        mass_ptr = ct.POINTER(ct.c_double)()
        n_points = ct.c_int()
        status = ct.c_int()
        data_id = ausaxs.lib().functions.em_fit_get_landscape(
            self._get_id(),
            which.encode('utf-8'),
            ct.byref(level_ptr),
            ct.byref(chi2r_ptr),
            ct.byref(mass_ptr),
            ct.byref(n_points),
            ct.byref(status)
        )
        _check_error_code(status, "em_fit_get_landscape")
        n = n_points.value
        self._landscapes[which] = (_ptr_to_array(level_ptr, n), _ptr_to_array(chi2r_ptr, n), _ptr_to_array(mass_ptr, n))
        ausaxs.deallocate(data_id)
        return self._landscapes[which]

    def __str__(self) -> str:
        return f"EMFitResult(level = {self.level():.3g}, mass = {self.mass():.3g} kDa, chi2r = {self.chi2r():.3g})"

    def plot_landscape(self, mass_axis: bool = False) -> "Figure":
        """
        Plot the χ² landscape using matplotlib: every evaluated level, the smoothed scan and its minima, and the optimum.
        param mass_axis: Plot against the approximate mass instead of the level.
        """
        import importlib.util
        if importlib.util.find_spec("matplotlib") is None:
            raise ImportError("matplotlib is required for plotting the landscape.")
        import matplotlib.pyplot as plt

        x = 2 if mass_axis else 0
        evaluated = self.landscape("evaluated")
        smoothed = self.landscape("smoothed")
        minima = self.landscape("minima")

        fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
        ax.plot(evaluated[x], evaluated[1], 'ko', markersize=3, label="evaluated")
        ax.plot(smoothed[x], smoothed[1], '-', color='red', lw=2, label="smoothed")
        ax.plot(minima[x], minima[1], 'o', color='tab:blue', markersize=7, label="minima")
        ax.axvline(self.mass() if mass_axis else self.level(), color='tab:blue', linestyle='--', label="optimum")
        ax.set_ylim(0.9*smoothed[1].min(), 5*smoothed[1].min())
        ax.set_xlabel("mass [kDa]" if mass_axis else "level [$\\sigma$]")
        ax.set_ylabel("$\\chi^2_r$")
        ax.legend()
        return fig

class EMMap(BackendObject):
    """An electron microscopy map, read from an MRC/CCP4 file."""

    def __init__(self, filename: str):
        super().__init__()
        status = ct.c_int()
        self._object_id = AUSAXS().lib().functions.em_map_read(filename.encode('utf-8'), ct.byref(status))
        _check_error_code(status, "em_map_read")

    def mass(self, level: float) -> float:
        """The approximate mass in kDa of the dummy structure of the voxels above the given level."""
        mass, status = ct.c_double(), ct.c_int()
        AUSAXS().lib().functions.em_map_mass(self._get_id(), ct.c_double(level), ct.byref(mass), ct.byref(status))
        _check_error_code(status, "em_map_mass")
        return mass.value

    def save_model(self, level: float, path: str) -> None:
        """
        Save the dummy structure of the voxels above the given level as a PDB file.
        It includes a hydration shell when `settings.em(hydrate=True)`, the default.
        """
        status = ct.c_int()
        AUSAXS().lib().functions.em_map_save_model(self._get_id(), ct.c_double(level), path.encode('utf-8'), ct.byref(status))
        _check_error_code(status, "em_map_save_model")

    def fit(self, data: str | Datafile, levels: tuple[float, float] | None = None) -> EMFitResult:
        """
        Fit the map to a dataset, by scanning the levels for the cutoff whose dummy structure fits the data best.
        param data: The dataset, as a file name or a `Datafile`.
        param levels: The lowest and highest level to scan. Defaults to `settings.get("alpha_levels")`.
        """
        if isinstance(data, str):
            data = Datafile(data)
        level_min, level_max = levels if levels is not None else settings.get("alpha_levels")
        status = ct.c_int()
        fit_id = AUSAXS().lib().functions.em_map_fit(
            self._get_id(),
            data._get_id(),
            ct.c_double(level_min),
            ct.c_double(level_max),
            ct.byref(status)
        )
        _check_error_code(status, "em_map_fit")
        return EMFitResult(fit_id)

def read_em_map(filename: str) -> EMMap:
    """Read an electron microscopy map from an MRC/CCP4 file (.map, .mrc or .ccp4)."""
    return EMMap(filename)
