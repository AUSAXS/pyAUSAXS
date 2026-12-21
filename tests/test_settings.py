from pathlib import Path
import pytest
import pyausaxs as ausaxs
from pyausaxs.wrapper.Models import ExvModel, ExvTable


def test_settings():
    # call every setting with a concrete value to verify each setting name is
    # recognised by the AUSAXS backend
    ausaxs.settings.general(
        offline=True,
        verbose=True,
        warnings=True,
        threads=1,
    )
    ausaxs.settings.fit(
        fit_hydration=True,
        fit_excluded_volume=True,
        fit_solvent_density=True,
    )
    ausaxs.settings.grid(
        cell_width=1.0,
        expansion_factor=0.0,
        min_exv_radius=1.0,
    )
    ausaxs.settings.histogram(
        qmin=0.01,
        qmax=0.5,
        weighted_bins=True,
        bin_width=0.01,
    )
    ausaxs.settings.molecule(
        throw_on_unknown_atom=False,
        hydrogens=ausaxs.Hydrogens.implicit,
        exv_table=ExvTable.traube,
    )
    ausaxs.settings.exv(exv_model=ExvModel.simple)


def test_settings_persistence():
    # Set two independent settings, then verify each holds its value.
    ausaxs.settings.general(verbose=True, threads=4)
    assert ausaxs.settings.get("verbose") == True
    assert ausaxs.settings.get("threads") == 4

    # Calling the setter with only one argument must not touch the other.
    ausaxs.settings.general(threads=8)
    assert ausaxs.settings.get("verbose") == True   # unchanged
    assert ausaxs.settings.get("threads") == 8      # updated

    # Explicitly updating a setting must overwrite the previous value.
    ausaxs.settings.general(verbose=False)
    assert ausaxs.settings.get("verbose") == False  # updated
    assert ausaxs.settings.get("threads") == 8      # unchanged

    # Cross-group: a setter from a different group must not affect these values.
    ausaxs.settings.histogram(qmin=0.05)
    assert ausaxs.settings.get("verbose") == False
    assert ausaxs.settings.get("threads") == 8


def test_set_takes_what_get_returns():
    import numpy as np
    for name, value in [("qmax", np.float64(0.4)), ("threads", 2), ("verbose", False), ("weighted_bins", ausaxs.settings.get("weighted_bins"))]:
        ausaxs.settings.set(name, value)
        assert ausaxs.settings.get(name) == value


def test_cache_dir_matches_backend():
    from pyausaxs.architecture import get_cache_dir
    backend = Path(ausaxs.settings.get("cache"))
    frontend = get_cache_dir()
    assert frontend == backend, (
        f"Cache dir mismatch — frontend: {frontend}, backend: {backend}\n"
        "Update get_cache_dir() in architecture.py to match the C++ backend."
    )


@pytest.fixture
def default_settings():
    ausaxs.settings.reset()
    yield
    ausaxs.settings.reset()


def test_radiation(default_settings):
    ausaxs.settings.scattering(radiation="neutron")
    assert ausaxs.settings.get("radiation") == "neutron"
    ausaxs.settings.scattering(radiation="X-ray")
    assert ausaxs.settings.get("radiation") == "xray"
    ausaxs.settings.scattering(radiation=ausaxs.Radiation.neutron)
    assert ausaxs.settings.get("radiation") == "neutron"
    with pytest.raises(ValueError):
        ausaxs.settings.scattering(radiation="electron")


def test_neutron_solvent(default_settings):
    ausaxs.settings.neutron(d2o_fraction=0)
    h2o = ausaxs.settings.get("neutron_solvent_density")
    ausaxs.settings.neutron(d2o_fraction=1)
    d2o = ausaxs.settings.get("neutron_solvent_density")
    assert h2o < 0 < d2o

    ausaxs.settings.neutron(d2o_fraction=0.42, exchange_efficiency=0.9)
    assert ausaxs.settings.get("neutron_solvent_density") == pytest.approx(0.58*h2o + 0.42*d2o)
    assert ausaxs.settings.get("neutron_exchange_efficiency") == pytest.approx(0.9)
    assert ausaxs.settings.get("neutron_d2o_fraction") == pytest.approx(0.42)

    ausaxs.settings.neutron(solvent_density=0.5*(h2o + d2o))
    assert ausaxs.settings.get("neutron_d2o_fraction") == pytest.approx(0.5)

    with pytest.raises(TypeError):
        ausaxs.settings.neutron(solvent_density=0.1, d2o_fraction=0.5)
    with pytest.raises(RuntimeError):
        ausaxs.settings.neutron(d2o_fraction=1.5)


def test_xray_solvent(default_settings):
    ausaxs.settings.xray(solvent_density=0.35)
    assert ausaxs.settings.get("xray_solvent_density") == pytest.approx(0.35)


@pytest.mark.parametrize("hydrogens, keep, implicit", [
    ("explicit", True, False),
    ("keep", True, False),
    ("Implicit", False, True),
    (ausaxs.Hydrogens.none, False, False),
])
def test_hydrogens(default_settings, hydrogens, keep, implicit):
    ausaxs.settings.molecule(hydrogens=hydrogens)
    assert ausaxs.settings.get("keep_hydrogens") == keep
    assert ausaxs.settings.get("implicit_hydrogens") == implicit


def test_enum_settings_accept_names(default_settings):
    ausaxs.settings.exv("Fraser")
    assert ausaxs.settings.get("exv_model") == "fraser"
    ausaxs.settings.molecule(exv_table="Traube")
    assert ausaxs.settings.get("exv_volume") == "traube"
    ausaxs.settings.molecule(exv_table="MF")
    assert ausaxs.settings.get("exv_volume") == "minimum_fluctuation_implicit_h"
