import numpy as np
import pyausaxs as ausaxs


def random_points(n=200):
    rng = np.random.default_rng()
    return *rng.uniform(-20, 20, (3, n)), rng.uniform(-1, 2, n)


def pairs(x, y, z, w):
    """The distance and weight product of every unordered pair."""
    i, j = np.triu_indices(len(x), k=1)
    return np.sqrt((x[i]-x[j])**2 + (y[i]-y[j])**2 + (z[i]-z[j])**2), w[i]*w[j]


def test_distance_histogram():
    points = random_points()
    d, ww = pairs(*points)
    bins, counts = ausaxs.shape2sas.distance_histogram(*points)
    width = bins[1]
    assert np.allclose(bins, width*np.arange(len(bins)))
    assert abs(bins[-1] - d.max()) <= width
    assert np.isclose(counts.sum(), ww.sum(), atol=1e-3)


def test_debye_transform():
    points = random_points()
    d, ww = pairs(*points)
    q = np.linspace(0, 1, 50)
    I = ausaxs.shape2sas.debye_transform(q, *ausaxs.shape2sas.distance_histogram(*points))
    expected = np.sinc(np.outer(q, d)/np.pi) @ ww
    assert np.allclose(I, expected, atol=5e-3*np.abs(ww).sum())


def test_settings_are_neither_used_nor_changed():
    points = random_points()
    mol = ausaxs.create_molecule("tests/files/2epe.pdb")
    reference = ausaxs.shape2sas.distance_histogram(*points)
    for exv in (ausaxs.ExvModel.simple, ausaxs.ExvModel.fraser):
        ausaxs.settings.exv(exv)
        before = mol.debye()[1]
        bins, counts = ausaxs.shape2sas.distance_histogram(*points)
        assert np.array_equal(bins, reference[0]) and np.allclose(counts, reference[1], atol=1e-3)
        assert np.allclose(mol.debye()[1], before, rtol=1e-6)
