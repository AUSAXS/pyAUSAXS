import pytest
import numpy as np

from pyausaxs import form_factor, reset_output_callback, set_output_callback, settings

def test_valid_types():
    types = form_factor.valid_types()
    assert isinstance(types, np.ndarray), "Form factor types should be returned as a list"
    assert len(types) > 0, "There should be at least one form factor type available"

def test_get_five_gaussian_coefficients():
    element = form_factor.valid_types()[0]
    a, b, c = form_factor.get_five_gaussian_coefficients(element)
    assert isinstance(a, np.ndarray) and a.shape == (5,), "Coefficients a should be a 5-element array"
    assert isinstance(b, np.ndarray) and b.shape == (5,), "Coefficients b should be a 5-element array"
    assert isinstance(c, float), "Coefficient c should be a float"

def test_get_current_exv_volume():
    # not every form factor type has a displaced volume (e.g. HOH), so use a fixed one that does
    volume = form_factor.get_current_exv_volume("C")
    assert isinstance(volume, float), "Excluded volume should be a float"
    assert volume > 0, "Excluded volume should be positive"

def test_get_current_exv_volumes():
    settings.molecule(exv_table="voronoi")
    voronoi = form_factor.get_current_exv_volumes()
    assert "OTH" in voronoi
    assert "HOH" not in voronoi
    assert all(volume == form_factor.get_current_exv_volume(type) for type, volume in voronoi.items())

    settings.molecule(exv_table="mf")
    assert form_factor.get_current_exv_volumes()["CH2"] != voronoi["CH2"]

def test_get_current_exv_volumes_is_silent(capfd):
    messages = []
    set_output_callback(messages.append)
    try:
        form_factor.get_current_exv_volumes()
        assert not messages
        assert capfd.readouterr() == ("", "")

        # both the callback and stderr work again afterwards
        with pytest.raises(RuntimeError):
            form_factor.get_current_exv_volume("HOH")
        assert len(messages) == 1
        assert "HOH" in capfd.readouterr().err
    finally:
        reset_output_callback()
