import pytest
import numpy as np

from pyausaxs import Rigidbody

def test_rigidbody_valid_elements():
    elements = Rigidbody.get_valid_elements()
    assert isinstance(elements, list), "Valid elements should be returned as a list"
    assert len(elements) > 0, "There should be at least one valid element for rigid-body refinement"

def test_rigidbody_valid_arguments():
    arguments = Rigidbody.get_valid_arguments("parameters")
    assert isinstance(arguments, list), "Valid arguments should be returned as a list"
    assert len(arguments) > 0, f"There should be at least one valid argument for element \"parameters\""
def test_rigidbody_stop_run_without_a_run():
    # the backend discards a stop request made while nothing is running, so this is a no-op rather than an error.
    # Mainly a guard on the binding itself: a missing/renamed backend symbol would raise here.
    Rigidbody.stop_run()

def test_rigidbody_live_structure_repeated_polls():
    # every poll reuses one backend poller; nothing need have been published, so only the shape of the answer is checked
    for _ in range(2):
        coords, version = Rigidbody.live_structure()
        assert isinstance(version, int)
        assert coords is None or (coords.ndim == 2 and coords.shape[1] == 3)

def test_rigidbody_preview_constraint_onto_replica():
    # a constraint naming a symmetry replica is measured on that replica, so its preview endpoint must sit in the replica's copy
    script = "load {\n pdb tests/files/2epe.pdb\n saxs tests/files/2epe.dat\n}\nsymmetry c3\nconstrain {\n body1 b1s1r2\n body2 b1\n type cm\n}\n"
    data = Rigidbody(script).preview_structure()
    assert len(data["constraints"]) == 1
    i1, i2, ctype = data["constraints"][0]
    assert ctype == 1
    assert data["copy"][i1] == 2 and data["copy"][i2] == 0, "Endpoints should be on replica 2 and on the original"
    assert i1 - i2 == 2*len(data["coords"])//3, "Both endpoints should be the same representative atom"
