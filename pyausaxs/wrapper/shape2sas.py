from .AUSAXS import AUSAXS, _check_error_code, _check_array_inputs, _as_numpy_f64_arrays, _check_similar_length, _ptr_to_array
from pyausaxs.signatures import register
import ctypes as ct
import numpy as np

_double_p = ct.POINTER(ct.c_double)

register({
    "shape2sas_distance_histogram": (
        [
            _double_p,                # x vector
            _double_p,                # y vector
            _double_p,                # z vector
            _double_p,                # weight vector
            ct.c_int,                 # number of points
            ct.POINTER(_double_p),    # counts (return value)
            ct.POINTER(_double_p),    # bins (return value)
            ct.POINTER(ct.c_int),     # number of bins (return value)
            ct.POINTER(ct.c_int)      # status (0 = success)
        ],
        ct.c_int                      # return data id
    ),
    "shape2sas_debye_transform": (
        [
            _double_p,                # bins vector
            _double_p,                # counts vector
            ct.c_int,                 # number of bins
            _double_p,                # q vector
            _double_p,                # Iq vector for return value
            ct.c_int,                 # number of q values
            ct.POINTER(ct.c_int)      # status (0 = success)
        ],
        None
    ),
})

class shape2sas:
    @staticmethod
    def distance_histogram(
        x: list[float] | np.ndarray, y: list[float] | np.ndarray, z: list[float] | np.ndarray, weights: list[float] | np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Compute the distance histogram of a set of weighted points, as (bins, counts).
        The counts sum the weight products of the unordered pairs i < j, so self-correlations are not included.
        The bins are equidistant, and end at the last nonzero count.
        No form factors or excluded volume effects are considered, whatever the current settings, and no settings are changed.
        """
        ausaxs = AUSAXS()
        _check_array_inputs(x, y, z, weights, names=["x", "y", "z", "weights"])
        _check_similar_length(x, y, z, weights, msg="Coordinates and weights must have the same length")
        x, y, z, weights = _as_numpy_f64_arrays(x, y, z, weights)

        counts, bins = _double_p(), _double_p()
        n_bins, status = ct.c_int(), ct.c_int()
        data_id = ausaxs.lib().functions.shape2sas_distance_histogram(
            *(a.ctypes.data_as(_double_p) for a in (x, y, z, weights)), len(x),
            ct.byref(counts), ct.byref(bins), ct.byref(n_bins), ct.byref(status)
        )
        _check_error_code(status, "shape2sas_distance_histogram")
        result = _ptr_to_array(bins, n_bins.value), _ptr_to_array(counts, n_bins.value)
        ausaxs.deallocate(data_id)
        return result

    @staticmethod
    def debye_transform(
        q_vector: list[float] | np.ndarray, bins: list[float] | np.ndarray, counts: list[float] | np.ndarray
    ) -> np.ndarray:
        """
        Compute the Debye transform I(q) = sum(counts*sin(q*bins)/(q*bins)) of any distance histogram at the given q values.
        """
        ausaxs = AUSAXS()
        _check_array_inputs(q_vector, bins, counts, names=["q_vector", "bins", "counts"])
        _check_similar_length(bins, counts, msg="Bins and counts must have the same length")
        q_vector, bins, counts = _as_numpy_f64_arrays(q_vector, bins, counts)

        Iq = np.empty(len(q_vector), dtype=np.float64)
        status = ct.c_int()
        ausaxs.lib().functions.shape2sas_debye_transform(
            bins.ctypes.data_as(_double_p), counts.ctypes.data_as(_double_p), len(bins),
            q_vector.ctypes.data_as(_double_p), Iq.ctypes.data_as(_double_p), len(q_vector), ct.byref(status)
        )
        _check_error_code(status, "shape2sas_debye_transform")
        return Iq
