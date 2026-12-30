"""Optional parfile parameters default to zero instead of failing the fit.

``PBDOT`` (and ``EPS1``/``EPS2``) left out of a parfile read as zero, and a
spin derivative requested with ``-P`` but absent from the parfile is created
with value zero.
"""

import os
import re
from types import SimpleNamespace

import numpy as np

from ..models import (
    _add_missing_spin_derivatives,
    _build_parameters_from_models,
    _load_and_validate_models,
    _value_or_zero,
)
from ..pipeline import _collect_parameter_names

curdir = os.path.abspath(os.path.dirname(__file__))
datadir = os.path.join(curdir, "data")


def _parfile(tmp_path, drop=(), name="model.par"):
    """Copy the shipped parfile without the lines for the parameters in ``drop``."""
    text = open(os.path.join(datadir, "events0.par")).read()
    for key in drop:
        text = re.sub(rf"^{key}\s.*\n", "", text, flags=re.M)
    path = tmp_path / name
    path.write_text(text)
    return str(path)


def _parameters(models, ref_model):
    observation_length = np.full(len(models), 1.0e5)
    _, parameters = _build_parameters_from_models(models, ref_model, observation_length)
    return parameters


def test_value_or_zero_reads_none_as_zero():
    model = SimpleNamespace(PBDOT=SimpleNamespace(value=None))
    value, uncertainty = _value_or_zero(model, "PBDOT", lambda p: 1.0)
    assert value == 0.0
    assert np.isnan(uncertainty)


def test_value_or_zero_reads_missing_attribute_as_zero():
    value, uncertainty = _value_or_zero(SimpleNamespace(), "PBDOT", lambda p: 1.0)
    assert value == 0.0
    assert np.isnan(uncertainty)


def test_parfile_without_pbdot_loads(tmp_path):
    models, _, ref_model = _load_and_validate_models([_parfile(tmp_path, drop=["PBDOT"])])
    parameters = _parameters(models, ref_model)
    assert parameters["PBDOT"] == 0.0


def test_missing_spin_derivatives_are_created_at_zero(tmp_path):
    models, _, ref_model = _load_and_validate_models([_parfile(tmp_path, drop=["F1"])])
    assert not hasattr(models[0], "F1")

    added = _add_missing_spin_derivatives(models + [ref_model], ["F0", "F2", "TASC"])

    assert added == ["F1", "F2", "F1", "F2"]
    for model in models + [ref_model]:
        assert float(model.F1.value) == 0.0
        assert float(model.F2.value) == 0.0
        assert not model.F2.frozen

    parameters = _parameters(models, ref_model)
    assert parameters["F1_0"] == 0.0
    assert parameters["F2_0"] == 0.0
    fit = _collect_parameter_names(parameters, ["F0", "F2"], likelihood_func=None)
    assert "F2_0" in fit
    assert "F1_0" not in fit


def test_present_spin_derivatives_are_untouched(tmp_path):
    models, _, ref_model = _load_and_validate_models([_parfile(tmp_path)])
    f1 = float(models[0].F1.value)
    assert _add_missing_spin_derivatives(models + [ref_model], ["F0", "F1", "A1"]) == []
    assert float(models[0].F1.value) == f1
    assert not hasattr(models[0], "F2")


def test_nothing_requested_adds_nothing(tmp_path):
    models, _, ref_model = _load_and_validate_models([_parfile(tmp_path)])
    assert _add_missing_spin_derivatives(models, ["A1", "TASC"]) == []
