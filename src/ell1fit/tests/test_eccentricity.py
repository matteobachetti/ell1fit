"""Recovery of the eccentricity parameters from events on a Keplerian orbit.

The events come from an orbit written in ``e`` and ``omega``
(:func:`ell1fit.tests.datagen.orbital_delay`), and the fit describes it with
``EPS1`` and ``EPS2``. So these tests check the whole chain: that the two come
back at :math:`e\\sin\\omega` and :math:`e\\cos\\omega` of a real orbit.

They run at two eccentricities. At ``2e-3`` this is the case of a nearly circular
orbit. At ``0.3`` an expansion to second order in ``e``, which ell1fit used in
the past, is wrong by several pulse cycles for this orbit, so the fit can only
succeed if the model is exact.
"""

import dataclasses

import numpy as np
import pytest

from ..fitting import point_estimate_fit
from ..posterior import _build_posterior_functions
from ..scaling import TARGET_LOCAL_SIGMA, precondition_factors
from .datagen import InjectedSolution, make_multi_epoch_dataset
from .helpers import build_pipeline_state

#: Injected orbits. A different ``omega`` from the default solution, so that more
#: than one orbital orientation is exercised. The smaller eccentricity matches
#: the default and is a ~22 sigma detection at the event count below.
ECCENTRICITIES = (2.0e-3, 0.3)
OMEGA_DEG = 71.0

#: Fixed, so the test is deterministic. Over 15 realizations the pull scatter
#: was 1.10 and 0.88 for EPS1/EPS2 with a maximum absolute pull of 2.68, so the
#: three-sigma bound asserted below is a real bound and not a fitted one.
SEED = 20260820


def _laplace_sigma(func, position, step=TARGET_LOCAL_SIGMA):
    """Marginal 1-sigma widths from the numerical Hessian of the log-posterior.

    Central differences at one preconditioned sigma, then invert. Cheaper than
    an MCMC by three orders of magnitude, and enough to ask whether a recovered
    value sits within its own uncertainty.
    """
    n = len(position)
    hessian = np.zeros((n, n))
    centre = func(position)

    for i in range(n):
        for j in range(i, n):
            step_i, step_j = np.zeros(n), np.zeros(n)
            step_i[i] = step_j[j] = step
            if i == j:
                hessian[i, i] = (
                    func(position + step_i) - 2 * centre + func(position - step_i)
                ) / step**2
            else:
                hessian[i, j] = hessian[j, i] = (
                    func(position + step_i + step_j)
                    - func(position + step_i - step_j)
                    - func(position - step_i + step_j)
                    + func(position - step_i - step_j)
                ) / (4 * step**2)

    return np.sqrt(np.diag(np.linalg.inv(-hessian)))


def _fit(outdir, eccentricity):
    """Generate one dataset and return the fitted values with their sigmas."""
    omega = np.radians(OMEGA_DEG)
    solution = InjectedSolution(
        EPS1=eccentricity * np.sin(omega),
        EPS2=eccentricity * np.cos(omega),
    )
    dataset = make_multi_epoch_dataset(
        str(outdir),
        solution=solution,
        epoch_offsets=(0.0, 37.0, 91.0),
        n_events=12000,
        seed=SEED,
    )

    observations, setup = build_pipeline_state(
        dataset, fit_parameters=("A1", "EPS1", "EPS2", "F0"), nharm=2
    )
    setup = dataclasses.replace(
        setup,
        factors=precondition_factors(
            _build_posterior_functions(observations, setup)[2],
            setup.factors,
            setup.n_parameters,
        ),
    )

    fit_position, fitted, posterior = point_estimate_fit(observations, setup)
    sigma_local = _laplace_sigma(posterior, fit_position)

    values, sigmas = {}, {}
    for name in ("EPS1", "EPS2", "A1"):
        index = setup.parameter_names.index(name)
        values[name] = fitted[name]
        sigmas[name] = sigma_local[index] * setup.factors[index]
    return solution, values, sigmas


@pytest.fixture(scope="module", params=ECCENTRICITIES)
def kepler_fit(request, tmp_path_factory):
    """Fit of events generated from a Keplerian orbit."""
    return _fit(tmp_path_factory.mktemp("kepler"), request.param)


@pytest.mark.slow
def test_eps_recovered_from_an_exact_keplerian_orbit(kepler_fit):
    """``EPS1``/``EPS2`` must come back at ``e sin(omega)``/``e cos(omega)``.

    The orbit the events came from was never expressed in ELL1 terms at all --
    it was computed from ``ECC`` and ``OM`` through Kepler's equation.
    """
    solution, values, sigmas = kepler_fit

    for name, truth in (("EPS1", solution.EPS1), ("EPS2", solution.EPS2)):
        pull = (values[name] - truth) / sigmas[name]
        assert abs(pull) < 3, (
            f"{name} = {values[name]:.6e} +- {sigmas[name]:.2e} against an "
            f"injected {truth:.6e}: {pull:+.2f} sigma"
        )


@pytest.mark.slow
def test_ecc_and_om_recovered_from_an_exact_keplerian_orbit(kepler_fit):
    """The same statement in the Blandford--Teukolsky variables.

    ``e`` and ``omega`` are what a reader of the fit actually wants, and they
    are the variables the orbit was injected in. Uncertainties are propagated
    from the two components, neglecting their covariance.
    """
    solution, values, sigmas = kepler_fit

    eps1, eps2 = values["EPS1"], values["EPS2"]
    sig1, sig2 = sigmas["EPS1"], sigmas["EPS2"]
    eccentricity = np.hypot(eps1, eps2)

    sigma_ecc = np.hypot(eps1 * sig1, eps2 * sig2) / eccentricity
    sigma_om = np.hypot(eps2 * sig1, eps1 * sig2) / eccentricity**2

    assert abs(eccentricity - solution.ECC) < 3 * sigma_ecc, (
        f"e = {eccentricity:.6e} +- {sigma_ecc:.2e} against {solution.ECC:.6e}"
    )

    omega = np.arctan2(eps1, eps2)
    assert abs(omega - solution.OM) < 3 * sigma_om, (
        f"omega = {np.degrees(omega):.2f} +- {np.degrees(sigma_om):.2f} deg "
        f"against {OMEGA_DEG:.2f} deg"
    )


def test_injected_eccentricity_is_measurable():
    """The default injected ``e`` must be large enough to be detected.

    Otherwise no test can distinguish a correct eccentricity model from a broken
    one -- the earlier default of ``e = 2.6e-4`` was a 1.8 sigma signal in this
    fixture. The measured detection significance at ``e = 2.0e-3`` is 12.5 sigma
    with the default event count and 22 sigma at 12000 per epoch.
    """
    solution = InjectedSolution()

    # Amplitude of the eccentric (2 Phi) terms, in cycles.
    signal = solution.A1 * solution.ECC / 2 * solution.F0
    assert signal > 0.05, (
        f"the eccentric terms contribute only {signal:.4f} cycles; too weak for "
        "the recovery tests to mean anything"
    )
