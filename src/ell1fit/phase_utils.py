"""Phase and orbital timing utilities used by ell1fit."""

import logging
import re

import numpy as np
from ._numba_compat import float32, float64, int64, njit, prange, vectorize

#: Matches a frequency-derivative parameter name (``F0``, ``F1``, ...),
#: optionally prefixed with ``d`` for the local-coordinate fit variant
#: (``dF0``, ``dF1``, ...).
__all__ = [
    "NonInvertibleOrbitError",
    "_calculate_absolute_phases",
    "_calculate_phases",
    "_mjd_to_sec",
    "add_circular_orbit_numba",
    "add_ell1_orbit_numba",
    "fast_phase",
    "folded_profile",
    "interp_nb",
    "orbit_is_invertible",
    "phases_around_zero",
    "phases_from_zero_to_one",
    "simple_circular_deorbit_numba",
    "simple_ell1_deorbit_numba",
]


simple_freq_re = re.compile(r"^d?F([0-9]+)")

#: Safety cap on the deorbiting iteration. Legitimate parameters converge in a
#: handful of passes -- two for the orbit of M82 X-2, about ten close to e = 1 --
#: so this is never reached in normal use. It exists so that no input can make
#: the loop run forever; see :func:`orbit_is_invertible`.
MAX_DEORBIT_ITERATIONS = 1000


#: Event count above which the deorbiting loop is worth spreading over threads.
#: Launching a numba parallel region is not free: measured on 10 cores with the
#: ``workqueue`` threading layer it costs ~105 us before any work is done, and
#: that is paid per call, whatever the array size. For the deorbit the crossing
#: is here -- serial against parallel is 0.01x at one event, 0.12x at 100, 0.93x
#: at 1000, 2.0x at 3000 and 6.6x at 200000.
_DEORBIT_PARALLEL_MIN = 1000

#: The same crossing for the phase polynomials, three orders of magnitude
#: further out because they are memory-bound elementwise multiplies rather than
#: an iteration: serial is 80x faster at 5000 events and 4.3x at 200000, and
#: only starts to lose above roughly a million.
_PHASE_PARALLEL_MIN = 1_000_000


def _compile_variants(func, **flags):
    """Compile one kernel body twice: threaded, and serial for small inputs.

    numba turns ``prange`` into a plain ``range`` when ``parallel`` is off, so
    both variants come from the same source and cannot drift apart. Verified
    bitwise identical on the deorbit at every size from 1 to 200000 events --
    ``fastmath`` reorders arithmetic, but it reorders it the same way in both.

    Returns
    -------
    tuple of callable
        ``(parallel, serial)``. Without numba both are the undecorated
        function, and the size test below simply picks between two names for
        the same thing.
    """
    return njit(parallel=True, **flags)(func), njit(**flags)(func)


class NonInvertibleOrbitError(ValueError):
    """Raised when orbital parameters make arrival time non-invertible.

    Deorbiting solves ``t_emit + delay(t_emit) = t_obs``, which has a single
    solution only while photons arrive in the order they were emitted. See
    :func:`orbit_is_invertible` for what that means physically.
    """


def orbit_is_invertible(PB, A1, EPS1=0.0, EPS2=0.0):
    """Whether arrival time can be inverted for these orbital parameters.

    Photons arrive in the order they were emitted only while the pulsar moves
    towards us more slowly than light. For a Keplerian orbit the largest speed of
    approach, in units of c, is::

        2 pi |A1| / PB * (1 - EPS2) / sqrt(1 - e**2)

    (``1 + EPS2`` if ``A1`` is negative), and this has to be below 1. ``A1`` is
    in light-seconds, so ``2 pi A1 / PB`` is the projected orbital velocity of a
    circular orbit in units of c.

    Beyond it the arrival-time map is not monotonic in emission time, so no
    inverse exists and no iteration scheme can find one. Real pulsars sit around
    ``1e-3``, many orders of magnitude inside the limit; a fit only reaches this
    region when an optimizer or sampler probes a wild trial position.

    An eccentricity of 1 or more is not an orbit, and is refused as well.

    Returns
    -------
    bool
        True when deorbiting is well posed.
    """
    e_squared = EPS1 * EPS1 + EPS2 * EPS2
    # Written so that a NaN anywhere gives False.
    if PB == 0 or not np.isfinite(PB) or not np.isfinite(A1) or not e_squared < 1:
        return False
    velocity_over_c = np.abs(A1) * 2 * np.pi / np.abs(PB)
    # bool() rather than leaking a numpy scalar: this is a predicate, and its
    # callers and its docstring both promise a plain bool.
    return bool(velocity_over_c * (1 - np.sign(A1) * EPS2) < np.sqrt(1 - e_squared))


@njit
def interp_nb(x_vals, x, y):
    """Numba-friendly wrapper around numpy.interp.

    Parameters
    ----------
    x_vals : np.ndarray
        Coordinates where interpolation is evaluated.
    x : np.ndarray
        Monotonic sample coordinates.
    y : np.ndarray
        Sample values at x.

    Returns
    -------
    np.ndarray
        Interpolated values at x_vals.
    """
    return np.interp(x_vals, x, y)


@vectorize([(int64,), (float32,), (float64,)])
def phases_from_zero_to_one(phase):
    """Normalize pulse phases from 0 to 1.

    Examples
    --------
    >>> assert np.isclose(phases_from_zero_to_one(0.1), 0.1)
    >>> assert np.isclose(phases_from_zero_to_one(-0.9), 0.1)
    >>> assert np.isclose(phases_from_zero_to_one(0.9), 0.9)
    >>> assert np.isclose(phases_from_zero_to_one(3.1), 0.1)
    >>> assert np.allclose(phases_from_zero_to_one([0.1, 3.1, -0.9]), 0.1)
    """
    return phase - np.floor(phase)


@vectorize([(int64,), (float32,), (float64,)])
def phases_around_zero(phase):
    """Normalize pulse phases from -0.5 to 0.5.

    Examples
    --------
    >>> assert np.isclose(phases_around_zero(0.6), -0.4)
    >>> assert np.isclose(phases_around_zero(-0.9), 0.1)
    >>> assert np.isclose(phases_around_zero(3.9), -0.1)
    >>> assert np.allclose(phases_around_zero([0.6, -0.4]), -0.4)
    """
    ph = phase - np.floor(phase)
    while ph >= 0.5:
        ph -= 1.0
    while ph < -0.5:
        ph += 1.0
    return ph


def _circular_deorbit(times, PB, A1, TASC, tolerance=1e-8, max_iter=MAX_DEORBIT_ITERATIONS):
    """Body of :func:`simple_circular_deorbit_numba`; compiled both ways."""
    twopi = 2 * np.pi
    omega = twopi / PB
    out_times = np.empty_like(times)
    for i in prange(times.size):
        t = times[i] - TASC
        out_times[i] = t - A1 * np.sin(omega * t)
        # Seed the previous value so the first comparison can never be a
        # no-op. A plain sentinel of 0 collides with a legitimate solution of
        # exactly 0 -- reached whenever an event sits precisely at TASC -- and
        # silently skips the loop entirely.
        old_out = out_times[i] + 2 * tolerance + 1.0
        n_iter = 0
        while np.abs(out_times[i] - old_out) > tolerance and n_iter < max_iter:
            old_out = out_times[i]
            out_times[i] = t - A1 * np.sin(omega * out_times[i])
            n_iter += 1
        out_times[i] += TASC
    return out_times


_circular_deorbit_parallel, _circular_deorbit_serial = _compile_variants(
    _circular_deorbit, fastmath=True
)


def simple_circular_deorbit_numba(
    times, PB, A1, TASC, tolerance=1e-8, max_iter=MAX_DEORBIT_ITERATIONS
):
    """Iteratively remove circular-orbit delays from event times.

    The iteration count is capped so that no input can make this loop run
    forever; see :data:`MAX_DEORBIT_ITERATIONS` and :func:`orbit_is_invertible`.

    Threads only above :data:`_DEORBIT_PARALLEL_MIN` events, below which
    launching the parallel region costs more than the iteration it distributes.
    """
    kernel = (
        _circular_deorbit_parallel
        if times.size >= _DEORBIT_PARALLEL_MIN
        else _circular_deorbit_serial
    )
    return kernel(times, PB, A1, TASC, tolerance, max_iter)


def add_circular_orbit_numba(times, PB, A1, TASC):
    """Apply circular-orbit delays to times using a sinusoidal model."""
    twopi = 2 * np.pi
    omega = twopi / PB
    return times + A1 * np.sin(omega * (times - TASC))


@njit(fastmath=True)
def _keplerian_shape(target, velocity, EPS1, EPS2, tolerance, max_iter):
    """Exact Roemer delay of a Keplerian orbit, divided by ``A1``.

    With ``h = EPS1 = e sin(w)``, ``k = EPS2 = e cos(w)`` and ``F`` the eccentric
    anomaly plus ``w``, Kepler's equation and the delay are::

        2 pi (t_emit - TASC) / PB = F + h cos(F) - k sin(F)
        delay / A1 = (1 - b k**2) sin(F) + b h k cos(F) + h / 2
        b = 1 / (1 + sqrt(1 - e**2))

    There is no approximation in ``e``, and ``w`` never appears alone, so nothing
    special happens at ``e = 0``. It is eq. 17 of Pal (2009), projected on the
    line of sight. The physical constant is ``-h``: ``3 h / 2`` is added because
    ELL1 leaves it out, and with it ``TASC`` keeps the meaning it has in ELL1,
    in tempo and in PINT. See ``docs/ell1fit/design.rst``.

    Parameters
    ----------
    target : float
        Orbital phase in radians, ``2 pi (t - TASC) / PB``.
    velocity : float
        ``2 pi A1 / PB`` if ``t`` is an arrival time: the delay is then part of
        the equation for ``F``, and one iteration solves everything. 0 if ``t``
        is the time of emission.
    EPS1, EPS2 : float
        Laplace-Lagrange parameters.
    tolerance : float
        Largest error allowed on ``F``, in radians.
    max_iter : int
        Cap on the number of iterations.

    Notes
    -----
    The solver is Newton's, with one sine and one cosine per iteration. The
    function is increasing and its solution is known to lie within ``width`` of
    the starting point, so any step that leaves the interval still allowed is
    replaced by a bisection. That never happens for a normal orbit, and makes
    the solver safe for the wild ones that a sampler can propose.

    Each Newton step squares the error: after a step ``d``, what is left is
    below ``curvature * d**2``. Stopping on that, rather than on ``d``, saves the
    iteration that would only confirm the result.
    """
    h, k = EPS1, EPS2
    e_squared = h * h + k * k
    e = np.sqrt(e_squared)
    root = np.sqrt(1.0 - e_squared)
    b = 1.0 / (1.0 + root)
    coeff_sin = 1.0 - b * k * k
    coeff_cos = b * h * k

    speed = np.abs(velocity)
    # 10% wider than needed: the solution can sit exactly on the limit, and
    # rounding must not push a good Newton step out of the interval.
    width = 1.1 * (e + speed * (1.0 + 2.5 * e))
    # Lower limit on the derivative, from the largest speed of approach.
    slope = (1.0 - e) * (1.0 - speed * (1.0 + np.abs(k)) / root)
    curvature = 0.5 * (e + speed) / slope if slope > 0 else np.inf

    low, high = target - width, target + width
    F = target
    for _ in range(max_iter):
        s, c = np.sin(F), np.cos(F)
        excess = F + h * c - k * s + velocity * (coeff_sin * s + coeff_cos * c + 0.5 * h) - target
        if excess > 0:
            high = F
        else:
            low = F
        new = F - excess / (1.0 - h * s - k * c + velocity * (coeff_sin * c - coeff_cos * s))
        if new < low or new > high:
            F = 0.5 * (low + high)
            error = high - low
        else:
            step = np.abs(new - F)
            F = new
            error = min(step, curvature * step * step)
        if error <= tolerance:
            break
    return coeff_sin * np.sin(F) + coeff_cos * np.cos(F) + 0.5 * h


def _ell1_deorbit(times, PB, A1, TASC, EPS1, EPS2, tolerance=1e-8, max_iter=MAX_DEORBIT_ITERATIONS):
    """Remove the delays of a Keplerian orbit from event times.

    Solves ``t_emit + delay(t_emit) = t_obs`` with the exact delay of
    :func:`_keplerian_shape`, in a single iteration for the position along the
    orbit. ``tolerance`` is in seconds.

    The iteration count is capped so that no input can make this loop run
    forever. Outside the invertible region the returned times are meaningless --
    callers should screen with :func:`orbit_is_invertible` first, which
    :func:`_calculate_phases` does.
    """
    omega = 2 * np.pi / PB
    out_times = np.empty_like(times)
    for i in prange(times.size):
        # Subtracting the delay from the arrival time, rather than computing the
        # emission time from F, makes the rounding of F harmless: it enters
        # multiplied by A1 instead of by PB / (2 pi).
        out_times[i] = times[i] - A1 * _keplerian_shape(
            omega * (times[i] - TASC), omega * A1, EPS1, EPS2, np.abs(omega) * tolerance, max_iter
        )
    return out_times


_ell1_deorbit_parallel, _ell1_deorbit_serial = _compile_variants(_ell1_deorbit, fastmath=True)


def simple_ell1_deorbit_numba(
    times, PB, A1, TASC, EPS1, EPS2, tolerance=1e-8, max_iter=MAX_DEORBIT_ITERATIONS
):
    """Deorbit event times, threading only when there are enough of them.

    See :func:`_ell1_deorbit` for the model and the iteration, and
    :data:`_DEORBIT_PARALLEL_MIN` for where the two variants cross. The single
    reference time that :func:`_calculate_phases` deorbits alongside each file's
    events is the case this exists for: one element through the parallel kernel
    cost 111 us, a hundred times what the arithmetic needs.
    """
    kernel = _ell1_deorbit_parallel if times.size >= _DEORBIT_PARALLEL_MIN else _ell1_deorbit_serial
    return kernel(times, PB, A1, TASC, EPS1, EPS2, tolerance, max_iter)


@vectorize([(float64, float64, float64)])
def _keplerian_shape_at_emission(phase, EPS1, EPS2):
    """:func:`_keplerian_shape` for arrays of orbital phases at the time of emission."""
    return _keplerian_shape(phase, 0.0, EPS1, EPS2, 1e-14, MAX_DEORBIT_ITERATIONS)


def add_ell1_orbit_numba(times, PB, A1, TASC, EPS1, EPS2):
    """Apply the delays of a Keplerian orbit to times of emission (forward model).

    Exact in eccentricity; see :func:`_keplerian_shape`.
    """
    return times + A1 * _keplerian_shape_at_emission(2 * np.pi / PB * (times - TASC), EPS1, EPS2)


def _mjd_to_sec(mjd, mjdref):
    """Convert MJD timestamps to seconds from ``mjdref``.

    Accepts plain Python floats as well as numpy values. The previous
    implementation called ``.astype`` on the result, which works only for numpy
    types and raised ``AttributeError`` on a float -- something that never
    surfaced in normal use because PINT hands back ``np.float64``, but which bit
    immediately when driving the pipeline from a hand-built parameter dict.
    """
    return np.asarray((mjd - mjdref) * 86400, dtype=float)[()]


def _sec_to_mjd(met, mjdref):
    """Convert seconds from mjdref back to MJD."""
    return met / 86400 + mjdref


def _fast_phase_fdot(ts, mean_f, mean_fdot):
    """Spin phase from frequency and its first derivative.

    Specialised rather than deferring to :func:`_fast_phase_generic` because
    this is the common case and the general version costs an extra array
    multiply per term. See :func:`fast_phase` for the dispatch.
    """
    phases = ts * mean_f + 0.5 * ts * ts * mean_fdot
    return phases


ONE_SIXTH = 1 / 6


def _fast_phase_fddot(ts, mean_f, mean_fdot, mean_fddot):
    """Spin phase from frequency and its first two derivatives."""
    tssq = ts * ts
    phases = ts * mean_f + 0.5 * tssq * mean_fdot + ONE_SIXTH * tssq * ts * mean_fddot
    return phases


def _fast_phase(ts, mean_f):
    """Spin phase from frequency alone, for a model with no derivatives."""
    phases = ts * mean_f
    return phases


def _fast_phase_generic(times, frequency_derivatives):
    """Spin phase from an arbitrary number of frequency derivatives.

    Evaluates the Taylor series ``sum_k F_k t^(k+1) / (k+1)!`` by accumulating
    the running power of ``t`` and the running factorial, so each term costs one
    multiply rather than a fresh ``t**k``.

    The dominant term is ``F0 * t``, which for a long baseline can reach 1e8
    cycles or more; float64 carries about 16 significant digits, leaving roughly
    1e-8 cycles of resolution there. Measured against an 80-bit reference the
    error is 1.6e-10 cycles over a 100 ks observation and 4.3e-8 over a year --
    comfortably below the ~1e-3 cycle precision a fit achieves, but the reason
    times are kept relative to each file's own ``PEPOCH`` rather than a common
    epoch.
    """
    fact = 1.0
    n = 0.0
    ph = np.zeros_like(times)

    t_pow = np.ones_like(times)

    for f in frequency_derivatives:
        t_pow *= times
        n += 1
        fact *= n
        ph += (1 / fact * f) * t_pow

    return ph


_fast_phase_parallel, _fast_phase_serial = _compile_variants(_fast_phase)
_fast_phase_fdot_parallel, _fast_phase_fdot_serial = _compile_variants(_fast_phase_fdot)
_fast_phase_fddot_parallel, _fast_phase_fddot_serial = _compile_variants(_fast_phase_fddot)
_fast_phase_generic_parallel, _fast_phase_generic_serial = _compile_variants(_fast_phase_generic)


def fast_phase(times, frequency_derivatives):
    """Calculate pulse phase from the frequency and its derivatives.

    Dispatches on how many derivatives there are, and on how many times: these
    are elementwise polynomials, so threading them repays its launch cost only
    for very long files -- see :data:`_PHASE_PARALLEL_MIN`. The reference time
    each file is folded against is a single element, and used to cost 108 us of
    a 1.2 ms posterior evaluation.
    """
    threaded = times.size >= _PHASE_PARALLEL_MIN

    if len(frequency_derivatives) == 1:
        kernel = _fast_phase_parallel if threaded else _fast_phase_serial
        return kernel(times, frequency_derivatives[0])
    if len(frequency_derivatives) == 2:
        kernel = _fast_phase_fdot_parallel if threaded else _fast_phase_fdot_serial
        return kernel(times, frequency_derivatives[0], frequency_derivatives[1])
    if len(frequency_derivatives) == 3:
        kernel = _fast_phase_fddot_parallel if threaded else _fast_phase_fddot_serial
        return kernel(
            times,
            frequency_derivatives[0],
            frequency_derivatives[1],
            frequency_derivatives[2],
        )

    kernel = _fast_phase_generic_parallel if threaded else _fast_phase_generic_serial
    return kernel(times, np.array(frequency_derivatives))


def _calculate_phases(times_from_pepoch, parameters, tolerance=1e-8):
    """Compute pulse phases for each file given spin and ELL1 orbital parameters.

    Returns the fractional phase in [0, 1); see
    :func:`_calculate_absolute_phases` for the unwrapped phase and the orbital
    phase.
    """
    pulse_phases, _ = _calculate_absolute_phases(times_from_pepoch, parameters, tolerance)
    return [phases_from_zero_to_one(phases) for phases in pulse_phases]


def _calculate_absolute_phases(times_from_pepoch, parameters, tolerance=1e-8):
    """Compute unwrapped pulse phases and orbital phases for each file.

    Returns
    -------
    pulse_phases : list of arrays
        Pulse phase in cycles, counted from ``PEPOCH_i`` and offset by
        ``Phase_i``; not wrapped.
    orbital_phases : list of arrays
        ``(t - TASC_i) / PB_i`` wrapped to [0, 1), in the observed (not
        deorbited) time, with the per-file epoch offsets applied.
    """
    n_files = len(times_from_pepoch)
    pulse_phases = []
    orbital_phases = []
    pb = parameters["PB"]

    for i in range(n_files):
        # The binary is global -- one PB, TASC, A1, EPS1, EPS2 -- but those
        # values are referenced to one epoch, and orbital derivatives carry
        # them away from it. Each file adds a fixed offset that makes them
        # valid at its own PEPOCH. The offsets are exactly zero, so this loop
        # is unchanged, whenever the model sets no orbital derivative; direct
        # callers building a parameter dictionary by hand need not supply them.
        # See :func:`ell1fit.models._orbital_epoch_offsets`.
        pb_i = pb + parameters.get(f"PB_offset_{i}", 0.0)
        a1_i = (
            parameters["A1"]
            + parameters.get(f"A1_offset_{i}", 0.0)
            # The one derivative applied to the trial value rather than frozen
            # into an offset, which is what makes A1DOT fittable. Its lever arm
            # binary_dt_i is PINT's own dt_integer_orbits, in seconds. See
            # ell1fit.models._orbital_epoch_offsets.
            + parameters.get("A1DOT", 0.0) * parameters.get(f"binary_dt_{i}", 0.0)
        )
        eps1_i = parameters["EPS1"] + parameters.get(f"EPS1_offset_{i}", 0.0)
        eps2_i = parameters["EPS2"] + parameters.get(f"EPS2_offset_{i}", 0.0)

        if not orbit_is_invertible(pb_i, a1_i, eps1_i, eps2_i):
            raise NonInvertibleOrbitError(
                f"Orbital parameters imply a projected velocity of "
                f"{np.abs(a1_i) * 2 * np.pi / np.abs(pb_i):.4g} c and an eccentricity of "
                f"{np.hypot(eps1_i, eps2_i):.4g} (PB={pb_i!r} s, A1={a1_i!r} lt-s): arrival "
                "time is not invertible, so pulse phases are undefined here."
            )

        tasc_raw = _mjd_to_sec(
            parameters["TASC"] + parameters.get(f"TASC_offset_{i}", 0.0),
            parameters[f"PEPOCH_{i}"],
        )
        tasc = ((tasc_raw + 0.5 * pb_i) % pb_i) - 0.5 * pb_i
        if np.abs(tasc_raw - tasc) > 1e-9:
            # Normal operation, not an anomaly: TASC is only defined modulo PB,
            # and it lands more than half an orbit from PEPOCH whenever the two
            # epochs were not deliberately aligned. Logged rather than warned
            # because this fires on essentially every call.
            logging.debug("Wrapping TASC to the principal interval modulo PB")

        deorbit_times_from_pepoch = simple_ell1_deorbit_numba(
            times_from_pepoch[i],
            pb_i,
            a1_i,
            tasc,
            eps1_i,
            eps2_i,
            tolerance=tolerance,
        )

        deorbited_pepoch = simple_ell1_deorbit_numba(
            np.array([0.0]),
            pb_i,
            a1_i,
            tasc,
            eps1_i,
            eps2_i,
            tolerance=tolerance,
        )

        count = 0
        freq_ders = []
        while f"F{count}_{i}" in parameters:
            freq_ders.append(float(parameters[f"F{count}_{i}"]))
            count += 1

        phase_pepoch = fast_phase(deorbited_pepoch.astype(float), freq_ders)

        phases = (
            parameters[f"Phase_{i}"]
            - phase_pepoch
            + fast_phase(deorbit_times_from_pepoch.astype(float), freq_ders)
        )
        pulse_phases.append(phases.astype(float))
        orbital_phases.append(np.mod((np.asarray(times_from_pepoch[i]) - tasc) / pb_i, 1.0))
    return pulse_phases, orbital_phases


def folded_profile(times, parameters, weights=None, nbin=16, tolerance=1e-8):
    """Fold events into pulse profiles for one or multiple files."""
    n_files = len(times)
    phases = _calculate_phases(times, parameters, tolerance=tolerance)
    profile = []
    for i in range(n_files):
        if weights is None:
            profile.append(np.histogram(phases[i], bins=np.linspace(0, 1, nbin + 1))[0])
        else:
            profile.append(
                np.histogram(phases[i], bins=np.linspace(0, 1, nbin + 1), weights=weights[i])[0]
            )

    return profile
