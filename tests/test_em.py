import numpy as np
import pyausaxs as ausaxs
import pytest


def write_map(path, density: np.ndarray, voxel: float) -> None:
    """Write a density on a cubic grid as an MRC map, indexed [z, y, x]."""
    nz, ny, nx = density.shape
    header = np.zeros(256, dtype=np.int32)
    floats = header.view(np.float32)
    header[0:4] = (nx, ny, nz, 2) # mode 2: 32-bit floats
    header[7:10] = (nx, ny, nz)
    floats[10:13] = (nx*voxel, ny*voxel, nz*voxel)
    floats[13:16] = 90
    header[16:19] = (1, 2, 3)
    floats[19:22] = (density.min(), density.max(), density.mean())
    header[52] = int.from_bytes(b"MAP ", "little")
    header[53] = 0x4444
    floats[54] = density.std()
    with open(path, "wb") as f:
        f.write(header.tobytes())
        f.write(density.astype(np.float32).tobytes())


@pytest.fixture
def two_domain_map(tmp_path):
    """A map of two overlapping Gaussian domains."""
    x = (np.arange(32) - 16)*2.0
    z, y, x = np.meshgrid(x, x, x, indexing="ij")
    density = np.exp(-((x - 8)**2 + y**2 + z**2)/(2*6**2)) + 0.7*np.exp(-((x + 10)**2 + (y - 4)**2 + z**2)/(2*5**2))
    path = tmp_path / "two_domains.map"
    write_map(path, density, 2.0)
    return str(path)


@pytest.fixture(autouse=True)
def em_settings():
    ausaxs.settings.em(sample_frequency=1)
    ausaxs.settings.histogram(weighted_bins=True)


def test_mass_decreases_with_level(two_domain_map):
    emap = ausaxs.read_em_map(two_domain_map)
    masses = [emap.mass(level) for level in (1, 2, 3, 4)]
    assert all(0 < m for m in masses)
    assert masses == sorted(masses, reverse=True)


def test_fit_finds_the_level_of_the_data(two_domain_map, tmp_path):
    emap = ausaxs.read_em_map(two_domain_map)
    model = str(tmp_path / "model.pdb")
    emap.save_model(3, model)
    q, I = ausaxs.create_molecule(model).debye_raw()
    data = ausaxs.create_datafile(q, I, 0.01*I)

    fit = emap.fit(data, levels=(1.5, 5))
    assert fit.level() == pytest.approx(3, abs=0.1)
    assert fit.mass() == pytest.approx(emap.mass(3), rel=0.05)
    assert fit.chi2r() < 1
    assert len(fit.fitted_curve()) == len(fit.data_curve()[0])

    for landscape in (fit.landscape, fit.smoothed_landscape, fit.minima):
        level, chi2r, mass = landscape()
        assert 0 < len(level), landscape.__name__
        assert np.all(np.diff(level) >= 0), landscape.__name__
        assert np.all((1.5 <= level) & (level <= 5)), landscape.__name__
        assert np.all(0 < mass), landscape.__name__
    assert len(fit.near_minimum()[0]) == 0
