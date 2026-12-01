from .AUSAXS import AUSAXS, _check_error_code, _ptr_to_array
from .Models import ExvModel, ExvTable, WaterModel, WeightedBins
from pyausaxs.signatures import register
import ctypes as ct
import numpy as np
import warnings
from typing import Any, Optional

register({
    "get_setting": (
        [
            ct.c_char_p,                       # setting name
            ct.POINTER(ct.POINTER(ct.c_char)), # value (output)
            ct.POINTER(ct.POINTER(ct.c_char)), # type (output)
            ct.POINTER(ct.c_int)               # status (0 = success)
        ],
        ct.c_int                               # return temp res id
    ),
    "set_setting": (
        [
            ct.c_char_p,         # setting name
            ct.c_char_p,         # new value
            ct.POINTER(ct.c_int) # status (0 = success)
        ],
        None
    ),
    "save_settings": (
        [
            ct.c_char_p,         # file path
            ct.POINTER(ct.c_int) # status (0 = success)
        ],
        None
    ),
    "load_settings": (
        [
            ct.c_char_p,         # file path
            ct.POINTER(ct.c_int) # status (0 = success)
        ],
        None
    ),
    "reset_settings": (
        [
            ct.POINTER(ct.c_int) # status (0 = success)
        ],
        None
    ),
    "get_q_axis": (
        [
            ct.POINTER(ct.POINTER(ct.c_double)), # q (output)
            ct.POINTER(ct.c_int),                # n_points (output)
            ct.POINTER(ct.c_int)                 # status (0 = success)
        ],
        ct.c_int                                 # return temp res id
    ),
})

def _type_cast(value: str, type: str):
    """Helper function to cast a string value to the specified type."""
    match type.lower():
        case "int" | "uint": return int(value)
        case "double": return float(value)
        case "bool": return value.lower() in ("true", "1", "yes")
        case "string": return value
        case "weighted-bins": return WeightedBins(value.lower())
        case "limit": return tuple(float(v) for v in value.split())
        case "vector-int": return [int(v) for v in value.split()]
        case "vector-double": return [float(v) for v in value.split()]
        case "vector-string": return value.split()
        case _: raise ValueError(f"Unknown setting type: {type}")

def _b(val: bool) -> str:
    return "1" if val else "0"

# settings removed from the backend; kept here for a deprecation period so old scripts keep running. name -> reason
_deprecated_settings = {
    "bin_count": "the number of distance-histogram bins is now deduced from the structure being calculated",
    "use_occupancy": "the atomic occupancy no longer enters the scattering weights",
}

def _warn_deprecated(name: str):
    """Warn that a removed setting was passed. The value is silently discarded; the backend no longer accepts the name at all."""
    warnings.warn(
        f'the "{name}" setting is deprecated and has no effect: {_deprecated_settings[name]}. It will be removed in a future release.',
        DeprecationWarning, stacklevel=3
    )

# lowercase 'settings' since it's meant to be used with dot-notation
class settings:
    @staticmethod
    def get(name: str) -> Any:
        """Get a setting by name."""
        ausaxs = AUSAXS()
        status = ct.c_int()
        name_ptr = ct.c_char_p(name.encode('utf-8'))
        value_ptr = ct.POINTER(ct.c_char)()
        type_ptr = ct.POINTER(ct.c_char)()
        tmp_id = ausaxs.lib().functions.get_setting(
            name_ptr,
            ct.byref(value_ptr),
            ct.byref(type_ptr),
            ct.byref(status)
        )
        _check_error_code(status, "settings_get_setting")

        type_str = ct.cast(type_ptr, ct.c_char_p).value.decode('utf-8')
        value_str = ct.cast(value_ptr, ct.c_char_p).value.decode('utf-8')
        ausaxs.deallocate(tmp_id)
        return _type_cast(value_str, type_str)

    @staticmethod
    def set(name: str, val: str):
        """Set a setting by name and string value."""
        if name in _deprecated_settings:
            _warn_deprecated(name)
            return
        ausaxs = AUSAXS()
        status = ct.c_int()
        name_ptr = ct.c_char_p(name.encode('utf-8'))
        value_ptr = ct.c_char_p(val.encode('utf-8'))
        ausaxs.lib().functions.set_setting(
            name_ptr,
            value_ptr,
            ct.byref(status)
        )
        _check_error_code(status, "settings_set_setting")

    @staticmethod
    def save(path: str):
        """Write every current setting to a file, to later be restored with `settings.load`."""
        ausaxs = AUSAXS()
        status = ct.c_int()
        path_ptr = ct.c_char_p(path.encode('utf-8'))
        ausaxs.lib().functions.save_settings(path_ptr, ct.byref(status))
        _check_error_code(status, "settings_save_settings")

    @staticmethod
    def load(path: str):
        """Read settings from a file previously written by `settings.save`, overwriting the backend's current values."""
        ausaxs = AUSAXS()
        status = ct.c_int()
        path_ptr = ct.c_char_p(path.encode('utf-8'))
        ausaxs.lib().functions.load_settings(path_ptr, ct.byref(status))
        _check_error_code(status, "settings_load_settings")

    @staticmethod
    def q_axis() -> np.ndarray:
        """The default q-axis of the Debye transforms, i.e. the one used when no q values are given."""
        ausaxs = AUSAXS()
        q_ptr = ct.POINTER(ct.c_double)()
        n_q = ct.c_int()
        status = ct.c_int()
        tmp_id = ausaxs.lib().functions.get_q_axis(ct.byref(q_ptr), ct.byref(n_q), ct.byref(status))
        _check_error_code(status, "get_q_axis")
        q = _ptr_to_array(q_ptr, n_q.value)
        ausaxs.deallocate(tmp_id)
        return q

    @staticmethod
    def reset():
        """Restore every setting to its default value."""
        ausaxs = AUSAXS()
        status = ct.c_int()
        ausaxs.lib().functions.reset_settings(ct.byref(status))
        _check_error_code(status, "settings_reset_settings")

    @staticmethod
    def refresh(new_settings: Optional[dict[str, Any]] = None):
        """Reset every setting to its default, then apply `new_settings` (name -> value) on top."""
        settings.reset()
        for name, value in (new_settings or {}).items():
            settings.set(name, value)

    @staticmethod
    def exv(exv_model: ExvModel = ExvModel.simple):
        """Set the excluded volume model to use in calculations."""
        settings.set("exv_model", ExvModel.validate(exv_model).value)

    @staticmethod
    def fit(
        fit_hydration: bool = None,
        fit_excluded_volume: bool = None,
        fit_solvent_density: bool = None,
    ):
        """
        Settings related to model fitting.
        param fit_hydration: Whether to fit the hydration shell parameters.
        param fit_excluded_volume: Whether to fit the excluded volume parameters.
        param fit_solvent_density: Whether to fit the solvent density contrast.
        """
        if fit_hydration is not None:
            settings.set("hydration", _b(fit_hydration))
        if fit_excluded_volume is not None:
            settings.set("excluded_volume", _b(fit_excluded_volume))
        if fit_solvent_density is not None:
            settings.set("solvent_density", _b(fit_solvent_density))

    @staticmethod
    def grid(
        cell_width: float = None,
        expansion_factor: float = None,
        min_exv_radius: float = None,
    ):
        """
        Grid settings mostly related to excluded volume calculations.
        param cell_width: The width of each grid cell in Angstroms.
        param expansion_factor: Additional expansion factor relative to the maximal molecular dimensions.
        param min_exv_radius: Minimum radius for expanding every atom in the grid. This directly affects the size of the excluded volume. 
        """
        if cell_width is not None:
            settings.set("width", str(cell_width))
        if expansion_factor is not None:
            settings.set("scaling", str(expansion_factor))
        if min_exv_radius is not None:
            settings.set("rvol", str(min_exv_radius))

    @staticmethod
    def histogram(
        qmin: float = None,
        qmax: float = None,
        unit: str = None,
        weighted_bins: bool = None,
        bin_width: float = None,
        bin_count: int = None,
    ):
        """
        Settings related to histogramming of Debye scattering calculations.
        param qmin: Minimum calculated intensity. 
        param qmax: Maximum calculated intensity. 
        param unit: Unit of q values, either inverse "A" or "nm".
        param weighted_bins: Whether to use weighted bins.
        param bin_width: Width of each histogram bin.
        param bin_count: Deprecated and ignored; the bin count is now deduced from the structure being calculated.
        """
        if qmin is not None:
            settings.set("qmin", str(qmin))
        if qmax is not None:
            settings.set("qmax", str(qmax))
        if unit is not None:
            settings.set("unit", unit.lower())
        if weighted_bins is not None:
            settings.set("weighted_bins", _b(weighted_bins))
        if bin_width is not None:
            settings.set("bin_width", str(bin_width))
        if bin_count is not None:
            _warn_deprecated("bin_count")

    @staticmethod
    def molecule(
        throw_on_unknown_atom: bool = None,
        implicit_hydrogens: bool = None,
        use_occupancy: bool = None,
        exv_table: ExvTable = None,
    ):
        """
        Settings related to molecule handling. 
        param throw_on_unknown_atom: Whether to throw an error when an unknown atom type is encountered.
        param implicit_hydrogens: Whether to add implicit hydrogens to the molecule. 
        param use_occupancy: Deprecated and ignored; the atomic occupancy no longer enters the scattering weights.
        param exv_table: The excluded volume table to use.
        """
        if throw_on_unknown_atom is not None:
            settings.set("allow_unknown_atoms", _b(not throw_on_unknown_atom))
        if implicit_hydrogens is not None:
            settings.set("implicit_hydrogens", _b(implicit_hydrogens))
        if use_occupancy is not None:
            _warn_deprecated("use_occupancy")
        if exv_table is not None:
            settings.set("exv_volume", ExvTable.validate(exv_table).value)

    @staticmethod
    def general(
        offline: bool = None,
        verbose: bool = None,
        warnings: bool = None,
        threads: int = None,
    ):
        """
        General settings.
        param offline: Whether to run in offline mode (no internet access). This will disable implicit hydrogen determination for exotic residues. 
        param verbose: Whether to enable verbose output.
        param warnings: Whether to show warnings.
        param threads: Number of threads to use for calculations.
        """
        if offline is not None:
            settings.set("offline", _b(offline))
        if verbose is not None:
            settings.set("verbose", _b(verbose))
        if warnings is not None:
            settings.set("warnings", _b(warnings))
        if threads is not None:
            settings.set("threads", str(threads))