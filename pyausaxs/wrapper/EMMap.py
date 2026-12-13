from .AUSAXS import AUSAXS, _check_error_code, _ptr_to_array
from .BackendObject import BackendObject
from .Datafile import Datafile
from .FitResult import FitResult
from .settings import settings, _b
from pyausaxs.signatures import register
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
            ct.POINTER(ct.POINTER(ct.c_double)), # level (output)
            ct.POINTER(ct.POINTER(ct.c_double)), # reduced chi2 (output)
            ct.POINTER(ct.POINTER(ct.c_double)), # mass (output)
            ct.POINTER(ct.c_int),                # n_points (output)
            ct.POINTER(ct.c_int)                 # status (0 = success)
        ],
        ct.c_int                                 # return data id
    ),
    "em_fit_get_smoothed_landscape": (
        [
            ct.c_int,                            # fit id
            ct.POINTER(ct.POINTER(ct.c_double)), # level (output)
            ct.POINTER(ct.POINTER(ct.c_double)), # reduced chi2 (output)
            ct.POINTER(ct.POINTER(ct.c_double)), # mass (output)
            ct.POINTER(ct.c_int),                # n_points (output)
            ct.POINTER(ct.c_int)                 # status (0 = success)
        ],
        ct.c_int                                 # return data id
    ),
    "em_fit_get_minima": (
        [
            ct.c_int,                            # fit id
            ct.POINTER(ct.POINTER(ct.c_double)), # level (output)
            ct.POINTER(ct.POINTER(ct.c_double)), # reduced chi2 (output)
            ct.POINTER(ct.POINTER(ct.c_double)), # mass (output)
            ct.POINTER(ct.c_int),                # n_points (output)
            ct.POINTER(ct.c_int)                 # status (0 = success)
        ],
        ct.c_int                                 # return data id
    ),
    "em_fit_get_near_minimum": (
        [
            ct.c_int,                            # fit id
            ct.POINTER(ct.POINTER(ct.c_double)), # level (output)
            ct.POINTER(ct.POINTER(ct.c_double)), # reduced chi2 (output)
            ct.POINTER(ct.POINTER(ct.c_double)), # mass (output)
            ct.POINTER(ct.c_int),                # n_points (output)
            ct.POINTER(ct.c_int)                 # status (0 = success)
        ],
        ct.c_int                                 # return data id
    ),
})

class EMFitResult(FitResult):
    """The result of fitting an EM map to a dataset: a `FitResult`, with the optimal level and the χ² landscapes of the scan."""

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

    def _get_landscape(self, function: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if function in self._landscapes: return self._landscapes[function]
        ausaxs = AUSAXS()
        level_ptr = ct.POINTER(ct.c_double)()
        chi2r_ptr = ct.POINTER(ct.c_double)()
        mass_ptr = ct.POINTER(ct.c_double)()
        n_points = ct.c_int()
        status = ct.c_int()
        data_id = getattr(ausaxs.lib().functions, function)(
            self._get_id(),
            ct.byref(level_ptr),
            ct.byref(chi2r_ptr),
            ct.byref(mass_ptr),
            ct.byref(n_points),
            ct.byref(status)
        )
        _check_error_code(status, function)
        n = n_points.value
        self._landscapes[function] = (_ptr_to_array(level_ptr, n), _ptr_to_array(chi2r_ptr, n), _ptr_to_array(mass_ptr, n))
        ausaxs.deallocate(data_id)
        return self._landscapes[function]

    def level(self) -> float:
        """The optimal cutoff, as a level in units of the root-mean-square of the map; the level of PyMOL."""
        self._get_em_info()
        return self._em_info["level"]

    def mass(self) -> float:
        """The approximate mass in kDa of the dummy structure at the optimal level."""
        self._get_em_info()
        return self._em_info["mass"]

    def landscape(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Every level evaluated during the scan, as (level, reduced χ², mass in kDa), sorted by level."""
        return self._get_landscape("em_fit_get_landscape")

    def smoothed_landscape(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The moving average of the scan near its minimum, as (level, reduced χ², mass in kDa), sorted by level."""
        return self._get_landscape("em_fit_get_smoothed_landscape")

    def minima(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The local minima of the smoothed scan, as (level, reduced χ², mass in kDa), sorted by level."""
        return self._get_landscape("em_fit_get_minima")

    def near_minimum(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        The levels sampled around the minimum to average out the noise of the hydration shell, as (level, reduced χ², mass in kDa),
        sorted by level. Empty without hydration.
        """
        return self._get_landscape("em_fit_get_near_minimum")

    def __str__(self) -> str:
        return f"EMFitResult(level = {self.level():.3g}, mass = {self.mass():.3g} kDa, chi2r = {self.chi2r():.3g})"

class EMMap(BackendObject):
    """An electron microscopy map, read from an MRC/CCP4 file."""

    def __init__(self, filename: str):
        super().__init__()
        status = ct.c_int()
        self._object_id = AUSAXS().lib().functions.em_map_read(filename.encode('utf-8'), ct.byref(status))
        _check_error_code(status, "em_map_read")
        self._hydrate = False

    def hydrate(self) -> None:
        """Give the dummy structures of the map a hydration shell."""
        self._hydrate = True

    def clear_hydration(self) -> None:
        """Remove the hydration shell from the dummy structures of the map."""
        self._hydrate = False

    def _apply_hydration(self) -> None:
        settings.set("hydrate", _b(self._hydrate))

    def mass(self, level: float) -> float:
        """The approximate mass in kDa of the dummy structure of the voxels above the given level."""
        mass, status = ct.c_double(), ct.c_int()
        AUSAXS().lib().functions.em_map_mass(self._get_id(), ct.c_double(level), ct.byref(mass), ct.byref(status))
        _check_error_code(status, "em_map_mass")
        return mass.value

    def save_model(self, level: float, path: str) -> None:
        """
        Save the dummy structure of the voxels above the given level as a PDB file, with a hydration shell if the map is hydrated.
        """
        self._apply_hydration()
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
        self._apply_hydration()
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
