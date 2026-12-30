"""The tau-parametrized delta_tasc(t) model, and its physical-unit conversions.

Physics
-------
If the true orbital period drifts as ``P(t) = PB0 + PBDOT*t + (1/2)*PBDDOT*t**2
+ ...`` (t measured from the reference epoch), the number of orbital cycles
elapsed by time t is ``N(t) = integral(dt'/P(t'))``. Inverting for the true
time of the Nth ascending node against the time a *fixed*-period (PBDOT=0)
ephemeris would predict for the same N gives, order by order,

    delta_tasc(t) = PBDOT*t**2/(2*PB0) + PBDDOT*t**3/(6*PB0) + ...

i.e. the coefficient of the t**n term (n >= 2) is
``D[n-1] / (n! * PB0)``, where ``D[n-1]`` is the (n-1)-th time derivative of
PB (``D[1] = PBDOT``, ``D[2] = PBDDOT``, ...). Verified against an exact
phase-integral simulation (numerically integrating 1/P(t) and inverting):
recovers injected PBDOT/PBDDOT to 1e-5/1e-4 relative precision, the residual
being exactly the expected truncation of this closed-form expansion at cubic
order, not a formula error.

n=0 and n=1 are not derivatives of PB at all: n=0 is a plain TASC offset
(the reference TASC was not exactly the data's own mean), and n=1 is a linear
drift that a plain PB *miscalibration* (not a PB derivative) would produce --
nuisance terms the fit absorbs but that :func:`physical_from_beta` reports
only as a sanity value, not a headline result.

The tau parametrization
------------------------
Fitting ``PBDOT``/``PBDDOT`` (or their t**n coefficients) directly is exactly
the ill-conditioned optimization problem the original script's ``1e-6`` scale
factor patched by hand, order by order. Substituting ``tau = t/T`` (T = the
data's own time baseline in days) turns the model into a plain polynomial in
tau,

    delta_tasc(t)[sec] = sum_n beta[n] * (t/T)**n

Every ``beta[n]`` is then naturally the same order of magnitude as the data's
own residual amplitude (tens to hundreds of seconds), at *every* polynomial
order, because tau ranges over roughly [-1, 1] across the dataset -- no
per-order scale to derive or hand-tune, and extending to a quartic term later
needs nothing beyond adding ``beta[4]``.

T must be the same for M0 and M1 (see orbital_decay.py): beta[0], beta[1],
beta[2] must mean the identical physical quantity in both models for the
M0-vs-M1 posterior overlay to compare like with like, not renormalize the
axes out from under itself between the two fits.
"""

import math

import numpy as np


__all__ = [
    "delta_tasc_model",
    "derivative_scale",
    "END_SLOPE_LIMITS",
    "EpochPosteriors",
    "POSTERIOR_PERCENTILES",
    "log_likelihood_epoch_posteriors",
    "physical_from_beta",
    "spurious_tasc_from_pbdot_mismatch",
]


def delta_tasc_model(beta, x, baseline_days):
    """``sum(beta[n] * (x/baseline_days)**n for n in range(len(beta)))``.

    Parameters
    ----------
    beta : array-like
        Polynomial coefficients in tau, seconds. ``len(beta) == 3`` is M0
        (order 2: TASC offset, linear drift, PBDOT); ``len(beta) == 4`` is M1
        (order 3: adds PBDDOT).
    x : array-like
        Days since the reference epoch.
    baseline_days : float
        Shared time baseline T (see module docstring) -- not recomputed from
        ``x`` here, so M0 and M1 are guaranteed to use the same one.
    """
    beta = np.asarray(beta)
    tau = np.asarray(x) / baseline_days
    return sum(beta[n] * tau**n for n in range(len(beta)))


#: Physical name of the PB derivative each tau-polynomial order carries.
DERIVATIVE_NAMES = {2: "PBDOT", 3: "PBDDOT"}


def derivative_scale(n, baseline_days, pb0_days):
    """Multiplicative factor from ``beta[n]`` to its physical PB derivative.

    The tau-polynomial coefficients enter the physical derivatives *linearly*
    (see the module docstring), so one scalar per order converts a whole
    posterior chain in a single multiplication -- which is what
    :mod:`ell1fit.orbital_decay` needs to summarize ``PBDOT``/``PBDDOT``
    posteriors, and is why this factor is extracted from
    :func:`physical_from_beta` rather than left inline there.

    Units follow ``physical_from_beta``: ``n = 2`` gives a dimensionless
    ``PBDOT``, ``n = 3`` a ``PBDDOT`` in ``yr**-1``, and so on.
    """
    return math.factorial(n) * pb0_days * 365.25 ** (n - 2) / (86400.0 * baseline_days**n)


def physical_from_beta(beta, baseline_days, pb0_days):
    """Convert fitted tau-polynomial coefficients to physical quantities.

    Returns
    -------
    dict
        ``tasc_offset_sec`` (beta[0], direct); ``pb_offset_sec`` (linear
        nuisance term, not a PB derivative -- see module docstring);
        ``PBDOT`` (dimensionless, from beta[2] if present); ``PBDDOT``
        (yr**-1, from beta[3] if present); further orders as
        ``D{n-1}_per_yr{n-2}`` if ``beta`` is ever extended past order 3.
        Keys for orders not present in ``beta`` are omitted, not zero-filled.
    """
    beta = np.asarray(beta, dtype=float)
    result = {}

    if len(beta) > 0:
        result["tasc_offset_sec"] = float(beta[0])
    if len(beta) > 1:
        result["pb_offset_sec"] = float(beta[1] * pb0_days / baseline_days)

    for n in range(2, len(beta)):
        name = DERIVATIVE_NAMES.get(n, f"D{n - 1}_per_yr{n - 2}")
        result[name] = float(beta[n] * derivative_scale(n, baseline_days, pb0_days))

    return result


def spurious_tasc_from_pbdot_mismatch(delta_pbdot, dt_days, pb0_days):
    """Seconds of spurious ``delta_tasc`` a PBDOT mismatch of ``delta_pbdot``
    would inject at an epoch ``dt_days`` from the reference epoch.

    Same physics as :func:`physical_from_beta`'s ``n=2`` conversion, used in
    reverse: if two input files were generated assuming ``PBDOT`` values
    differing by ``delta_pbdot`` (e.g. two processing batches using slightly
    different upstream ephemerides), treating them as one shared-PBDOT
    dataset -- as ell1decay's reference model does -- silently injects a
    spurious quadratic term of exactly this size into the epoch that
    disagrees. Used by
    :func:`ell1fit.orbital_decay_data.check_compatibility` to weigh a PBDOT
    disagreement against that epoch's own TASC uncertainty, rather than
    against an arbitrary numeric tolerance on PBDOT itself: a disagreement
    that would bias the fit by much less than its own statistical precision
    is not worth aborting over.
    """
    return abs(delta_pbdot) * dt_days**2 / (2.0 * pb0_days) * 86400.0


#: Percentiles every ell1fit sampler writes for a fitted parameter. ``ell1decay``
#: rebuilds each epoch's TASC posterior from those of them its input files carry.
POSTERIOR_PERCENTILES = (1, 10, 16, 50, 84, 90, 99)

#: Smallest and largest slope of the Gaussian score at the outermost percentiles,
#: relative to its mean slope in the interval next to them. The tail is therefore
#: between one and two times as wide as that interval alone suggests. Chosen on
#: simulated posteriors (Gaussian, skewed, and Student t with 3 and 10 degrees of
#: freedom): it predicts the density beyond the 99th percentile better than PCHIP's
#: own slope, while the mean slope alone makes heavy tails far too thin.
END_SLOPE_LIMITS = np.array([0.5, 1.0])


class EpochPosteriors:
    """Each epoch's TASC posterior, rebuilt from its stored percentiles.

    The per-epoch ``ell1fit`` runs return a posterior on TASC, summarised by
    percentiles, not a Gaussian measurement. With a TASC prior that is flat
    over the orbit (``--ignore-uncertainties``, or no TASC uncertainty in the
    starting ``.par``), that posterior is the epoch's likelihood as a function
    of TASC, so the decay model's likelihood for one epoch is the posterior's
    density at the TASC the model predicts.

    Each percentile ``p`` is mapped to its Gaussian score ``z = Phi^-1(p)``;
    ``z(offset)`` is interpolated with a monotone cubic (PCHIP) and continued
    linearly beyond the outermost percentiles, so the tails are Gaussian, with
    a width kept within :data:`END_SLOPE_LIMITS`. The
    density is ``phi(z) dz/d(offset)``. It is normalised by construction,
    smooth, reproduces every stored percentile exactly, and is exactly the
    Gaussian when the percentiles are. Two half-Gaussians of widths
    ``50-16`` and ``84-50`` would instead have a jump at the median and
    ignore the tails' shape.

    Parameters
    ----------
    offsets : array-like, shape (n_epochs, n_percentiles)
        Each epoch's stored percentiles minus its median, in seconds,
        strictly increasing along each row.
    percentiles : sequence of float
        The percentiles of the columns of ``offsets``.
    """

    def __init__(self, offsets, percentiles=POSTERIOR_PERCENTILES):
        from scipy.interpolate import CubicHermiteSpline, PchipInterpolator
        from scipy.stats import norm

        offsets = np.atleast_2d(np.asarray(offsets, dtype=float))
        if np.any(np.diff(offsets, axis=1) <= 0):
            raise ValueError("Each epoch's percentile offsets must increase strictly")
        z = norm.ppf(np.asarray(percentiles, dtype=float) / 100)
        splines = []
        for row in offsets:
            slopes = PchipInterpolator(row, z).derivative()(row)
            # The end slopes set the widths of the tails. PCHIP extrapolates them
            # from the last two intervals, so a small change of the outermost
            # percentile can bring them to zero (a flat tail) or make them too
            # steep. Limits relative to the end interval's mean slope avoid both.
            secants = np.diff(z) / np.diff(row)
            for end in (0, -1):
                slopes[end] = np.clip(slopes[end], *(END_SLOPE_LIMITS * secants[end]))
            splines.append(CubicHermiteSpline(row, z, slopes))
        self.knots = offsets
        self.z_ends = z[[0, -1]]
        #: Polynomial coefficients per interval, highest power first:
        #: shape (n_epochs, n_intervals, 4).
        self.coeffs = np.stack([spl.c.T for spl in splines])
        self.end_slopes = np.array(
            [spl.derivative()(row[[0, -1]]) for spl, row in zip(splines, offsets)]
        )

    def _score_and_slope(self, r):
        r = np.asarray(r, dtype=float)
        lo, hi = self.knots[:, 0], self.knots[:, -1]
        inside = np.clip(r, lo, hi)
        interval = np.sum(inside[..., None] > self.knots[:, 1:-1], axis=-1)
        epoch = np.arange(self.knots.shape[0])
        t = inside - self.knots[epoch, interval]
        c = self.coeffs[epoch, interval]
        z = ((c[..., 0] * t + c[..., 1]) * t + c[..., 2]) * t + c[..., 3]
        dz = (3 * c[..., 0] * t + 2 * c[..., 1]) * t + c[..., 2]
        below, above = r < lo, r > hi
        z = np.where(below, self.z_ends[0] + self.end_slopes[:, 0] * (r - lo), z)
        z = np.where(above, self.z_ends[1] + self.end_slopes[:, 1] * (r - hi), z)
        dz = np.where(below, self.end_slopes[:, 0], np.where(above, self.end_slopes[:, 1], dz))
        return z, dz

    def score(self, r):
        """Gaussian score ``Phi^-1(CDF)`` of ``r`` under each epoch's posterior.

        The generalisation of ``r / sigma`` to a non-Gaussian posterior: a
        pull, whose squares sum to a chi-squared. ``r`` has shape
        ``(..., n_epochs)``, in seconds from each epoch's median.
        """
        return self._score_and_slope(r)[0]

    def logpdf(self, r):
        """Log density of each epoch's posterior at ``r`` seconds from its median.

        ``r`` has shape ``(..., n_epochs)``; the result has the same shape.
        """
        from scipy.stats import norm

        z, dz = self._score_and_slope(r)
        return norm.logpdf(z) + np.log(dz)


def log_likelihood_epoch_posteriors(beta, x, y, posteriors, baseline_days):
    """Sum over epochs of each epoch's TASC posterior density at the model's TASC.

    ``y`` holds each epoch's median, so the offset at which its posterior is
    evaluated is ``model - y``. See :class:`EpochPosteriors`.
    """
    model = delta_tasc_model(beta, x, baseline_days)
    return float(np.sum(posteriors.logpdf(model - y)))
