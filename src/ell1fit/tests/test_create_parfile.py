"""Every fitted parameter reaches the output parfile, even if the input lacked it."""

import io
import logging
import os
import re

import numpy as np
import pytest
from astropy import units as u
from astropy.table import Table
from pint.models import get_model
from pint.toa import get_TOAs_array

from ..create_parfile import create_new_parfile, update_model
from ..models import _get_par_dict
from ..pipeline import UNFITTABLE_PARAMETERS

datadir = os.path.join(os.path.abspath(os.path.dirname(__file__)), "data")
PEPOCH = 56357.0

#: A plausible fitted value and error for each parameter, in the units of the results.
FITTED = {
    "Phase": (0.25, 0.01),
    "F0": (7.5001, 1e-8),
    "F1": (-2e-11, 1e-12),
    "F2": (-2e-18, 1e-19),
    "PB": (218850.0, 0.1),
    "A1": (22.2, 0.001),
    "TASC": (56357.5, 1e-5),
    "EPS1": (1e-3, 1e-4),
    "EPS2": (-2e-3, 1e-4),
    "A1DOT": (1e-12, 1e-13),
}


def _parfile_text(drop=(), extra=""):
    """The shipped parfile without the lines for ``drop``, plus the lines in ``extra``."""
    text = open(os.path.join(datadir, "events0.par")).read()
    for key in drop:
        text = re.sub(rf"^{key}\s.*\n", "", text, flags=re.M)
    return text + extra


def _row(*names):
    """A result row in which only ``names`` were fitted."""
    row = {"PEPOCH": PEPOCH}
    for name in names:
        value, error = FITTED[name]
        row.update(
            {
                f"d{name}_mean": 0.0,
                f"d{name}_16": -1.0,
                f"d{name}_84": 1.0,
                f"d{name}_initial": value,
                f"d{name}_factor": error,
            }
        )
    return row


def _write_and_read_back(text, row):
    model = update_model(get_model(io.StringIO(text)), row, include_info=False)
    return get_model(io.StringIO(model.as_parfile(include_info=False)))


def test_every_fittable_parameter_is_covered():
    """The list used by these tests contains everything ell1fit can fit, so that a new
    fittable parameter cannot be forgotten here."""
    known = set(_get_par_dict(get_model(io.StringIO(_parfile_text()))))
    fittable = known - set(UNFITTABLE_PARAMETERS) - {"PEPOCH"}
    assert fittable <= set(FITTED)


@pytest.mark.parametrize("name", [name for name in FITTED if name != "Phase"])
def test_fitted_parameter_is_written_even_if_missing_from_the_input(name):
    """A fitted parameter is in the output parfile with its value and error, whether or not
    the input parfile had it. (PINT cannot load a model without the four required ones.)"""
    drop = () if name in ("F0", "PB", "A1", "TASC") else (name,)
    model = _write_and_read_back(_parfile_text(drop=drop), _row(name))
    value, error = np.array(FITTED[name]) / (86400 if name == "PB" else 1)
    parameter = getattr(model, name)
    assert float(parameter.value) == pytest.approx(value, rel=1e-12)
    assert float(parameter.uncertainty_value) == pytest.approx(error, rel=1e-6)
    assert not parameter.frozen


@pytest.mark.parametrize(
    "reference",
    [
        "",
        "\nTZRMJD 56699.5\nTZRSITE ssb\nTZRFRQ inf\n",
        "\nTZRMJD 56699.5\nTZRSITE gbt\nTZRFRQ 1400\n",
    ],
    ids=["missing", "barycenter", "telescope"],
)
def test_tzrmjd_reproduces_the_fitted_phase(reference):
    """PINT must find the fitted phase at PEPOCH, whatever phase reference the input parfile
    had: none, one at the barycenter, or one at a telescope and a radio frequency."""
    text = _parfile_text(drop=("TZRMJD", "TZRSITE", "TZRFRQ"), extra=reference)
    model = _write_and_read_back(text, _row("Phase"))
    toas = get_TOAs_array(np.array([PEPOCH]), obs="@", freqs=np.inf * u.MHz, ephem="DE421")
    phase = float(model.phase(toas, abs_phase=True).frac[0])
    # TZRMJD ignores the orbital Doppler shift, which is 6e-4 at most here
    assert phase == pytest.approx(FITTED["Phase"][0], abs=1e-3)
    assert not model.TZRMJD.frozen


def test_ell1par_writes_parameters_missing_from_its_input(tmp_path):
    """ell1par starts from the original parfile, so it has to add what the fit added."""
    parfile = tmp_path / "in.par"
    parfile.write_text(_parfile_text(drop=("F1", "TZRMJD", "TZRSITE", "TZRFRQ")))
    results = str(tmp_path / "fit_results.ecsv")
    Table(rows=[_row("Phase", "F0", "F1", "F2")]).write(results)

    model = get_model(create_new_parfile(results, str(parfile), include_info=False))

    assert float(model.F1.value) == pytest.approx(FITTED["F1"][0])
    assert float(model.F2.value) == pytest.approx(FITTED["F2"][0])
    assert "TZRMJD" in model


def test_input_model_is_not_modified():
    """Adding parameters must happen on the copy, not on the caller's model."""
    model = get_model(io.StringIO(_parfile_text(drop=("F1", "TZRMJD", "TZRSITE", "TZRFRQ"))))
    update_model(model, _row("Phase", "F1"), include_info=False)
    assert not hasattr(model, "F1")
    assert "TZRMJD" not in model


def test_parameter_that_cannot_be_written_is_reported(caplog):
    """A fitted parameter PINT has no place for is named in a warning, never skipped in
    silence."""
    row = _row("F0")
    row.update({key.replace("F0", "WRONG"): row[key] for key in list(row) if "F0" in key})
    with caplog.at_level(logging.WARNING):
        update_model(get_model(io.StringIO(_parfile_text())), row, include_info=False)
    assert "WRONG" in caplog.text
