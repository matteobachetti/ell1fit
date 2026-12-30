"""Write fit results back out as a PINT parameter file.

The pipeline reports every fitted parameter as a posterior summary in local
coordinates -- ``d<par>_mean``, ``d<par>_initial``, ``d<par>_factor`` and
percentiles. This module converts those back into physical values with
uncertainties and folds them into a copy of the input timing model, which is
what makes a fit usable as the ephemeris for the next one.

Two conversions are easy to get wrong and are handled here:

``PB``
    Held in **seconds** throughout the fit, but written to parfiles in **days**.

``Phase``
    Not a PINT parameter at all. The per-file phase offset is expressed instead
    as ``TZRMJD``, the absolute-phase reference epoch, via
    ``TZRMJD = PEPOCH - Phase / F0``: a phase offset is a time offset of that
    many rotations. It is a barycentric time at infinite frequency, so it is
    written together with ``TZRSITE @`` and ``TZRFRQ inf``, replacing any
    reference the input model had (which could be at a radio telescope).

A fitted parameter that the input parfile lacks is added to the output. One that
has no place in a parfile is reported with a warning.

Exposed as the ``ell1par`` command.
"""

import copy
import os
import re
import numpy as np
from astropy.table import Table
from pint.models import get_model
from pint.models.absolute_phase import AbsPhase
from . import splitext_improved
from .logging import configure_logging
from .models import _add_missing_spin_derivatives
import logging


__all__ = [
    "create_new_parfile",
    "main",
    "pint_ell1_error",
    "update_model",
]

#: Warn when PINT's version of the orbit differs from the fitted one by more
#: than this, in cycles. It is below the phase precision of any X-ray fit.
PINT_ELL1_WARNING_CYCLES = 1e-3


def pint_ell1_error(EPS1, EPS2, A1):
    """Largest error, in seconds, that PINT makes on an orbit with BINARY ELL1.

    ell1fit fits an exact Keplerian orbit, but PINT computes ELL1 as a series up
    to third order in the eccentricity. What it leaves out is ``0.65 e**4 A1``,
    a number measured by comparing the two for ``e`` between 0.01 and 0.5; it
    changes by less than 10% with ``e`` and with the orientation of the orbit.

    Examples
    --------
    >>> round(float(pint_ell1_error(0.06, 0.08, 22.215)), 5)
    0.00144
    """
    return 0.65 * np.hypot(EPS1, EPS2) ** 4 * np.abs(A1)


def _warn_if_pint_computes_another_orbit(model):
    """Log a warning if the orbit in ``model`` is too eccentric for PINT's ELL1."""
    if "BinaryELL1" not in model.components:
        return
    eps1, eps2 = model.EPS1.value, model.EPS2.value
    error = pint_ell1_error(eps1, eps2, model.A1.value) * abs(model.F0.value)
    if error > PINT_ELL1_WARNING_CYCLES:
        logging.warning(
            f"Eccentricity {np.hypot(eps1, eps2):.3g}: the fitted orbit is exact, but PINT "
            f"calculates BINARY ELL1 only to third order in eccentricity. Pulse phases "
            f"calculated by PINT from this parfile will be off by up to {error:.2g} cycles."
        )


def _fitted_parameter_names(value_dict):
    """Names of the parameters fitted in a result row, from its ``d<par>_mean`` keys.

    Examples
    --------
    >>> _fitted_parameter_names({"dF0_mean": 0.1, "dPhase_mean": 0, "F0": 7.5, "PB": 3})
    ['F0', 'Phase']
    """
    matches = (re.match(r"^d(.+)_mean$", key) for key in value_dict)
    return [match.group(1) for match in matches if match]


def _set_phase_reference(model, tzrmjd, uncertainty):
    """Make ``tzrmjd``, a barycentric time, the zero of the pulse phase in ``model``.

    The whole ``AbsPhase`` component is replaced: keeping the ``TZRSITE`` or
    ``TZRFRQ`` of the input model would make PINT read the new time as an
    arrival time at that telescope and radio frequency.
    """
    if "AbsPhase" in model.components:
        model.remove_component("AbsPhase")
    reference = AbsPhase()
    reference.TZRSITE.value = "@"
    reference.TZRFRQ.value = np.inf
    reference.TZRMJD.value = tzrmjd
    reference.TZRMJD.uncertainty_value = uncertainty
    reference.TZRMJD.frozen = False
    model.add_component(reference)


def update_model(model, value_dict, include_info=True):
    """Fold fit results into a copy of a timing model.

    Parameters
    ----------
    model : pint.models.TimingModel
        The model to update. Not modified; a deep copy is returned.
    value_dict : dict or astropy.table.Row
        A result row from the pipeline, holding ``d<par>_mean``,
        ``d<par>_initial``, ``d<par>_factor`` and the 16th/84th percentiles for
        each fitted parameter. Parameters absent from it are left alone, so a
        fit of two parameters updates exactly those two.
    include_info : bool, optional
        Whether to let PINT write its provenance header. Forced off on Windows,
        where the call fails.

    Returns
    -------
    pint.models.TimingModel
        A new model carrying the fitted values, their uncertainties, and
        ``frozen = False`` on everything that was fitted.

    Notes
    -----
    Every fitted parameter is written, including those that ``model`` lacks:
    spin derivatives are added to it, and ``Phase`` becomes ``TZRMJD``. A fitted
    parameter that PINT does not know is named in a warning. The uncertainty
    written is the larger of the two one-sigma half-widths, since a parfile has
    room for only a symmetric error.
    """
    if hasattr(value_dict, "colnames"):
        value_dict = dict((key, value_dict[key]) for key in value_dict.colnames)
    new_model = copy.deepcopy(model)
    fitted = _fitted_parameter_names(value_dict)
    _add_missing_spin_derivatives([new_model], fitted)
    # Phase goes last, because TZRMJD is calculated with the fitted F0
    fitted.sort(key=lambda par: par == "Phase")

    PEPOCH = value_dict["PEPOCH"]
    if PEPOCH != new_model.PEPOCH.value:
        new_model.PEPOCH.value = PEPOCH

    # The fitted data span replaces any START/FINISH inherited from the input parfile.
    # FINISH is PINT's name for the stop time; a STOP line is ignored on reading.
    for par, key in (("START", "Start"), ("FINISH", "Stop")):
        if key in value_dict:
            getattr(new_model, par).value = value_dict[key]

    for par in fitted:
        if par != "Phase" and par not in new_model.params:
            logging.warning(
                f"{par} was fitted, but it is not a parameter of the timing model: "
                f"it is missing from the output parfile."
            )
            continue
        if par != "Phase":
            logging.info(f"Updating {par}")
        else:
            logging.info("Updating TZRMJD")

        mean = value_dict[f"d{par}_mean"]
        neg = mean - value_dict[f"d{par}_16"]
        pos = value_dict[f"d{par}_84"] - mean
        initial = value_dict[f"d{par}_initial"]
        factor = value_dict[f"d{par}_factor"]
        value = mean * factor + initial
        err = max(neg, pos) * factor
        if par == "Phase":
            tzrmjd = -value / new_model.F0.value / 86400 + PEPOCH
            tzrmjd_uncert = err / new_model.F0.value / 86400
            _set_phase_reference(new_model, tzrmjd, tzrmjd_uncert)
            continue
        if par == "PB":
            value /= 86400
            err /= 86400
        # elif par == "TASC":
        #     value = value / 86400 + PEPOCH
        #     err /= 86400

        parameter = getattr(new_model, par)
        if getattr(parameter, "unit_scale", False):
            # PINT reads "PBDOT 7.2" as 7.2e-12, and implements that convention
            # in the *assignment*: a bare float above ``scale_threshold`` (1e-7)
            # is multiplied by ``scale_factor`` (1e-12) on the way in. So
            # ``.value = x`` is not the identity for PBDOT or A1DOT, and a
            # parfile written from a fit that strayed that far -- the A1DOT
            # prior alone reaches 6e-4 -- would disagree with its own result
            # table by twelve orders of magnitude, silently. Assigning a
            # Quantity takes the units-carrying branch, which does not rescale.
            parameter.quantity = value * parameter.units
            parameter.uncertainty = err * parameter.units
            if abs(value) > abs(parameter.scale_threshold):
                # Above the threshold the format itself is ambiguous: the model
                # now holds the right number, but PINT will read the parfile
                # back rescaled, and nothing here can stop it.
                logging.warning(
                    f"{par} = {value:g} exceeds {parameter.scale_threshold:g}, which PINT "
                    f"reads back scaled by {parameter.scale_factor:g}: this parfile will not "
                    f"round-trip. No physical value reaches that magnitude -- check the fit."
                )
        else:
            parameter.value = value
            parameter.uncertainty_value = err
        parameter.frozen = False

    _warn_if_pint_computes_another_orbit(new_model)

    include_info = include_info and os.name != "nt"
    try:
        logging.info(new_model.as_parfile(include_info=include_info))
    except Exception as e:
        print(e)
        pass
    return new_model


def create_new_parfile(fname, parfile, newfile=None, include_info=True):
    """Write a new parfile from a result table and the model it started from.

    Parameters
    ----------
    fname : str
        Result table written by the pipeline. The **last** row is used, which is
        the most recent fit -- :func:`ell1fit.results_io.safe_save` appends
        rather than overwriting.
    parfile : str
        The timing model the fit started from.
    newfile : str or None, optional
        Output path. Defaults to the result table's name with a ``.par``
        extension.
    include_info : bool, optional
        Whether to let PINT write its provenance header.

    Returns
    -------
    str
        The path written.
    """
    model = get_model(parfile)
    row = Table.read(fname)[-1]
    new_model = update_model(model, row, include_info=include_info)
    include_info = include_info and os.name != "nt"
    if newfile is None:
        newfile = splitext_improved(fname)[0] + ".par"
    with open(newfile, "w") as fobj:
        print(new_model.as_parfile(include_info=include_info), file=fobj)
    return newfile


def main(args=None):
    """Main function called by the `ell1par` script"""
    import argparse

    configure_logging()

    description = "Fit an ELL1 model and frequency derivatives to an X-ray pulsar observation."
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("files", help="List of ecsv or hdf5 files produced by `ell1fit`", nargs="+")

    parser.add_argument(
        "-p",
        "--parfile",
        type=str,
        default=None,
        help=(
            "Input parameter file. Must contain a simple ELL1 binary model, "
            "with no orbital derivatives, and a number of spin derivatives (F0, F1, ...). "
            "All other models will be ignored."
        ),
        required=True,
    )
    parser.add_argument(
        "--no-include-info",
        action="store_true",
        help="Disable metadata header in output par files.",
    )

    args = parser.parse_args(args)

    for fname in args.files:
        # Read latest measurement
        create_new_parfile(fname, args.parfile, include_info=not args.no_include_info)
