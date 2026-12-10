import numpy as np
import pyausaxs as ausaxs
import pytest

from scipy.optimize import least_squares
from scipy.optimize import curve_fit


@pytest.fixture(autouse=True)
def reset_settings():
    """Reset settings to defaults before and after each test to avoid state pollution."""
    # Reset before test
    ausaxs.settings.fit(fit_hydration=True, fit_excluded_volume=False)
    ausaxs.settings.exv(ausaxs.ExvModel.simple)
    yield
    # Reset after test  
    ausaxs.settings.fit(fit_hydration=True, fit_excluded_volume=False)
    ausaxs.settings.exv(ausaxs.ExvModel.simple)


def test_automatic_fit():
    data = ausaxs.read_data("tests/files/2epe.dat")
    mol = ausaxs.create_molecule("tests/files/2epe.pdb")
    fit_result = mol.fit(data)
    q_fit, I_data, I_err, I_model = fit_result.fit_curves()
    chi2 = fit_result.chi2()
    dof = fit_result.dof()
    params = fit_result.fit_parameters()
    assert len(q_fit) == len(I_data) == len(I_err) == len(I_model), "Fitted curves should have same length"
    assert chi2 > 0, "Chi2 should be positive"
    assert dof > 0, "Degrees of freedom should be positive"
    assert len(params) > 0, "Should have some fit parameters"


def test_manual_fit_trivial():
    # trivial fit with single scaling parameter
    data = ausaxs.read_data("tests/files/2epe.dat")
    mol = ausaxs.create_molecule("tests/files/2epe.pdb")
    fit = ausaxs.manual_fit(mol, data)
    pars = [1.0]
    I_fitted = fit.evaluate(pars)
    _, I_data, _ = data.data()
    assert len(I_fitted) == len(I_data), "Fitted I(q) should match data length"


def test_manual_fit_works_with_scipy():
    data = ausaxs.read_data("tests/files/2epe.dat")
    mol = ausaxs.create_molecule("tests/files/2epe.pdb")
    fit = ausaxs.manual_fit(mol, data)

    ausaxs.settings.fit(fit_hydration=True)
    _, I, Ierr = data.data()

    def linear_fit(I_model, I_data, I_err):
        weights = 1.0 / I_err
        return np.polyfit(I_model, I_data, 1, w=weights)

    def residuals(pars):
        I_model = fit.evaluate(pars)
        a, b = linear_fit(I_model, I, Ierr)
        residual = (a*I_model+b - I) / Ierr
        return residual

    initial_pars = [1.0]
    result = least_squares(residuals, initial_pars)
    fitted_pars = result.x
    I_fitted = fit.evaluate(fitted_pars)
    a, b = linear_fit(I_fitted, I, Ierr)
    I_fitted = a*I_fitted+b

    afit = mol.fit(data)
    assert result.success, "Optimization should succeed"
    assert len(I_fitted) == len(data.data()[0]), "Fitted I(q) should match data length"
    assert np.sum(np.square(residuals(fitted_pars))) - afit.chi2() < 1e-3, "Chi2 from manual fit should match automatic fit"


def test_manual_fit_userq():
    data = ausaxs.read_data("tests/files/2epe.dat")
    mol = ausaxs.create_molecule("tests/files/2epe.pdb")
    q_vals, I_data, _ = data.data()
    fit = ausaxs.manual_fit(mol)

    pars = [1.0]
    I_fitted = fit.evaluate(pars, q_vals)
    assert len(I_fitted) == len(I_data), "Fitted I(q) should match data length"


def test_manual_fit_default_q():
    data = ausaxs.read_data("tests/files/2epe.dat")
    mol = ausaxs.create_molecule("tests/files/2epe.pdb")
    _, I_data, _ = data.data()
    fit = ausaxs.manual_fit(mol)

    pars = [1.0]
    I_fitted = fit.evaluate(pars)
    assert len(I_fitted) == len(mol.debye()[0]), "Fitted I(q) should be evaluated on the default q axis"


def test_manual_fit_multiple_pars():
    data = ausaxs.read_data("tests/files/2epe.dat")
    mol = ausaxs.create_molecule("tests/files/2epe.pdb")

    ausaxs.settings.fit(fit_hydration=True, fit_excluded_volume=True)
    ausaxs.settings.exv(ausaxs.ExvModel.fraser)
    fit = ausaxs.manual_fit(mol, data)
    q, I, Ierr = data.data()

    def evaluate(q, *pars):
        assert(q.shape[0] == I.shape[0])
        I_model = fit.evaluate(pars)
        a, b = np.polyfit(I_model, I, 1, w=1.0/Ierr)
        return a*I_model + b
    _, _ = curve_fit(evaluate, xdata=q, ydata=I, sigma=Ierr, p0=[1, 1])

def test_fit_datafile_from_arrays():
    # create_datafile must give a dataset fit() can use, and the same fit as reading the file
    file_data = ausaxs.read_data("tests/files/2epe.dat")
    q, I, Ierr = file_data.data()
    array_data = ausaxs.create_datafile(q, I, Ierr)
    assert np.array_equal(array_data.q(), q)

    mol = ausaxs.create_molecule("tests/files/2epe.pdb")
    mol.hydrate()
    fit_file = mol.fit(file_data)
    fit_array = mol.fit(array_data)
    assert fit_array.chi2() == pytest.approx(fit_file.chi2(), rel=1e-6)
    assert fit_array.dof() == fit_file.dof()

    # a constant offset in I is absorbed by the fitted background, even where it drives I negative
    shifted = ausaxs.create_datafile(q, I - 2*I.min(), Ierr)
    assert mol.fit(shifted).chi2() == pytest.approx(fit_file.chi2(), rel=1e-6)


def test_fit_records_probe():
    ausaxs.settings.reset()
    ausaxs.settings.scattering(radiation="neutron")
    ausaxs.settings.neutron(d2o_fraction=0.42)
    data = ausaxs.read_data("tests/files/2epe.dat")
    mol = ausaxs.create_molecule("tests/files/2epe.pdb")
    fit_result = mol.fit(data)
    ausaxs.settings.reset() # the result keeps the probe it was fitted with

    probe = fit_result.probe()
    assert probe["radiation"] == ausaxs.Radiation.neutron
    assert probe["d2o_fraction"] == pytest.approx(0.42)
    assert str(fit_result).startswith("FitResult(SANS, 42% D2O")
    assert str(mol.fit(data)).startswith("FitResult(SAXS")
