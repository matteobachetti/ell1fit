"""The orbital delay must be that of an exact Keplerian orbit, at any eccentricity.

The references here share nothing with the code under test: a textbook orbit
written in the eccentric anomaly and solved by bisection, tempo's second-order
ELL1 expression, and PINT's DD model.
"""

import numpy as np
import pytest

from ..phase_utils import NonInvertibleOrbitError, _calculate_phases
from ..phase_utils import add_circular_orbit_numba, add_ell1_orbit_numba
from ..phase_utils import orbit_is_invertible
from ..phase_utils import simple_circular_deorbit_numba, simple_ell1_deorbit_numba

#: The orbit of M82 X-2: period in seconds, projected semi-major axis in lt-s.
PB, A1 = 218848.69, 22.215


def textbook_delay(times, pb, a1, e, om):
    """Delay at the time of *emission* (from ``TASC``), as slow and simple as possible.

    Kepler's equation is solved by bisection. The last term is the constant that
    ELL1 leaves out of the physical delay.
    """
    mean_anomaly = 2 * np.pi * times / pb - om
    low, high = mean_anomaly - 1, mean_anomaly + 1
    for _ in range(60):
        middle = (low + high) / 2
        below = middle - e * np.sin(middle) < mean_anomaly
        low, high = np.where(below, middle, low), np.where(below, high, middle)
    x = np.cos(middle) - e
    y = np.sqrt(1 - e**2) * np.sin(middle)
    return a1 * (x * np.sin(om) + y * np.cos(om) + 1.5 * e * np.sin(om))


def second_order_delay(times, pb, a1, eps1, eps2):
    """The delay ell1fit used before: tempo's ``dre``, to second order in ``e``."""
    phi = 2 * np.pi * times / pb
    return a1 * (
        np.sin(phi)
        - 0.5 * (eps1 * np.cos(2 * phi) - eps2 * np.sin(2 * phi))
        + eps1 * eps2 / 4 * np.cos(phi)
        - 3 * eps1 * eps2 / 4 * np.cos(3 * phi)
        - (3 * eps1**2 + 5 * eps2**2) / 8 * np.sin(phi)
        - 3 * (eps1**2 - eps2**2) / 8 * np.sin(3 * phi)
    )


@pytest.mark.parametrize("om", [0.0, 0.7, 2.5, -1.3])
@pytest.mark.parametrize("e", [0.0, 1e-3, 0.1, 0.4, 0.7])
def test_delay_matches_a_textbook_keplerian_orbit(e, om):
    """Adding and removing the orbit must both agree with a textbook Kepler orbit.

    1e-9 s is far below anything measurable, and close to the rounding error of
    the bisection itself.
    """
    emitted = np.linspace(-PB, 2 * PB, 3001)
    arrived = emitted + textbook_delay(emitted, PB, A1, e, om)
    eps = e * np.sin(om), e * np.cos(om)

    assert np.max(np.abs(add_ell1_orbit_numba(emitted, PB, A1, 0.0, *eps) - arrived)) < 1e-9
    assert np.max(np.abs(simple_ell1_deorbit_numba(arrived, PB, A1, 0.0, *eps) - emitted)) < 1e-9


@pytest.mark.parametrize("om", [0.7, 2.5])
def test_small_eccentricities_agree_with_the_second_order_formula(om):
    """The difference from the old formula must be of third order, constant included.

    This is what guarantees that ``TASC`` and the phases keep the meaning they
    had: a missing constant, or a wrong sign of an EPS, would be of first order.
    """
    times = np.linspace(0, PB, 2001)
    worst = {}
    for e in (1e-3, 1e-2):
        eps = e * np.sin(om), e * np.cos(om)
        exact = add_ell1_orbit_numba(np.zeros_like(times), PB, 1.0, -times, *eps)
        worst[e] = np.max(np.abs(exact - second_order_delay(times, PB, 1.0, *eps)))
        assert worst[e] < e**3
    assert worst[1e-2] / worst[1e-3] == pytest.approx(1000, rel=0.1)


@pytest.mark.parametrize("e", [1e-3, 0.1, 0.5])
def test_agrees_with_the_dd_model_of_pint(e):
    """PINT's DD model, given the same orbit as T0, ECC and OM, must agree.

    Fixes the relation quoted in the documentation, T0 = TASC + OM PB / (2 pi) +
    3/2 EPS1 A1: the constant that ELL1 leaves out of the delay is the same as a
    shift of the orbit in time. PINT removes the orbit with an expansion in v/c,
    whose next term limits the comparison to some 1e-7 s at e = 0.5.
    """
    import astropy.units as u
    from astropy.constants import c
    from pint.models.stand_alone_psr_binaries.DD_model import DDmodel

    om, tasc = 0.7, 56682.0
    constant = 1.5 * e * np.sin(om) * A1
    arrived = np.linspace(0, 2 * PB, 501)
    dd = DDmodel()
    dd.update_input(
        barycentric_toa=(tasc + arrived / 86400) * u.day,
        PB=PB / 86400 * u.day,
        T0=(tasc + (om / (2 * np.pi) * PB + constant) / 86400) * u.day,
        ECC=e * u.dimensionless_unscaled,
        OM=om * u.rad,
        A1=A1 * u.s * c,
    )
    expected = dd.binary_delay().to_value(u.s) + constant

    emitted = simple_ell1_deorbit_numba(arrived, PB, A1, 0.0, e * np.sin(om), e * np.cos(om))
    assert np.max(np.abs(arrived - emitted - expected)) < 3e-7


@pytest.mark.parametrize("a1", [A1, -A1, 0.05 * PB])
@pytest.mark.parametrize("e", [0.0, 1e-3, 0.7, 0.95])
def test_removing_the_orbit_undoes_adding_it(e, a1):
    """Round trip, also for orbits so eccentric or fast that plain Newton could fail.

    A sampler does propose such positions, so the solver has to be right there
    too. ``0.05 * PB`` means a projected velocity of about a third of c.
    """
    emitted = np.linspace(-PB, 2 * PB, 2001)
    for om in (0.3, 1.6, 3.0, 4.7):
        eps = e * np.sin(om), e * np.cos(om)
        if not orbit_is_invertible(PB, a1, *eps):
            continue
        arrived = add_ell1_orbit_numba(emitted, PB, a1, 0.0, *eps)
        back = simple_ell1_deorbit_numba(arrived, PB, a1, 0.0, *eps)
        assert np.max(np.abs(back - emitted)) < 1e-8


def test_zero_eccentricity_is_exactly_a_circular_orbit():
    """At e = 0 nothing may blow up, and the circular kernels must be reproduced."""
    times = np.linspace(0, 3 * PB, 3000)
    arrived = add_circular_orbit_numba(times, PB, A1, 100.0)
    assert np.allclose(
        add_ell1_orbit_numba(times, PB, A1, 100.0, 0.0, 0.0), arrived, rtol=0, atol=2e-10
    )
    assert np.allclose(
        simple_ell1_deorbit_numba(arrived, PB, A1, 100.0, 0.0, 0.0),
        simple_circular_deorbit_numba(arrived, PB, A1, 100.0),
        rtol=0,
        atol=2e-10,
    )


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("e,om", [(0.0, 0.0), (0.3, 1.0), (0.8, 0.2), (0.8, 3.0), (0.95, 1.5)])
def test_invertibility_limit_is_where_arrival_times_stop_increasing(e, om, sign):
    """The limit must be the real one: later emission no longer means later arrival.

    Checked on the textbook orbit, just inside and just outside the largest A1
    allowed. With the old condition, 1 + |EPS1| + |EPS2|, this fails at large e.
    """
    eps1, eps2 = e * np.sin(om), e * np.cos(om)
    limit = PB / (2 * np.pi) * np.sqrt(1 - e**2) / (1 - sign * eps2)
    emitted = np.linspace(0, PB, 200001)
    for factor, invertible in ((0.99, True), (1.01, False)):
        a1 = sign * factor * limit
        arrived = emitted + textbook_delay(emitted, PB, a1, e, om)
        assert np.all(np.diff(arrived) > 0) == invertible
        assert orbit_is_invertible(PB, a1, eps1, eps2) == invertible


def test_unbound_orbits_are_rejected():
    """e >= 1 is no orbit: refused, also when only a derivative takes one file there."""
    assert not orbit_is_invertible(PB, A1, 0.8, 0.8)
    assert not orbit_is_invertible(PB, A1, 0.0, np.nan)

    parameters = {"PB": PB, "A1": A1, "TASC": 56682.0, "EPS1": 0.5, "EPS2": 0.0}
    parameters.update({"F0_0": 0.73, "PEPOCH_0": 56682.0, "Phase_0": 0.0})
    times = [np.linspace(0, 1000, 10)]
    _calculate_phases(times, parameters)
    with pytest.raises(NonInvertibleOrbitError):
        _calculate_phases(times, dict(parameters, EPS1_offset_0=0.6))


@pytest.mark.parametrize("eps", [(0.0, 0.0), (1e-3, -5e-4), (0.3, 0.4)])
def test_jax_copy_has_the_same_values_and_right_derivatives(eps):
    """The JAX copy must give the compiled result, and its derivatives.

    The derivatives are checked against finite differences of the *compiled*
    code, for every orbital parameter. e = 0 is where a formula written with
    the angle of periastron would give 0/0.
    """
    jax = pytest.importorskip("jax")
    from ..nuts_sampling import _deorbit, enable_x64

    enable_x64()
    times = np.linspace(0, 2 * PB, 50)
    values = np.array([PB, A1, 300.0, *eps])
    steps = np.array([1.0, 1e-3, 1e-1, 1e-5, 1e-5])

    def rebuilt(p):
        return _deorbit(jax.numpy, jax.lax, times, *p)

    def compiled(p):
        return simple_ell1_deorbit_numba(times, *p, tolerance=1e-12)

    assert np.max(np.abs(np.asarray(rebuilt(values)) - compiled(values))) < 1e-9
    gradient = np.asarray(jax.jacrev(rebuilt)(values))
    for k, step in enumerate(steps):
        shift = step * (np.arange(5) == k)
        differences = (compiled(values + shift) - compiled(values - shift)) / (2 * step)
        scale = np.max(np.abs(differences))
        assert np.max(np.abs(gradient[:, k] - differences)) < 1e-5 * scale


def test_jax_copy_refuses_the_same_orbits():
    """The JAX validity check must agree with the compiled one, also for the impossible
    orbits (e >= 1), which would otherwise give NaN instead of zero probability."""
    pytest.importorskip("jax")
    import jax.numpy as jnp
    from ..nuts_sampling import _orbit_is_invertible, enable_x64

    enable_x64()
    eps = np.array([-1.5, -1.01, -1.0, -0.7, -0.3, 0.0, 0.3, 0.7, 1.0, 1.01, 1.5])
    # The last two orbits are too fast for some of the allowed eccentricities
    a1 = np.array([A1, 0.3 * PB / (2 * np.pi), 0.9 * PB / (2 * np.pi)])
    a1, eps1, eps2 = (g.ravel() for g in np.meshgrid(np.r_[a1, -a1], eps, eps))

    compiled = np.array([orbit_is_invertible(PB, *orbit) for orbit in zip(a1, eps1, eps2)])
    assert np.any(compiled) and np.any(~compiled[np.hypot(eps1, eps2) < 1])
    np.testing.assert_array_equal(_orbit_is_invertible(jnp, PB, a1, eps1, eps2), compiled)
