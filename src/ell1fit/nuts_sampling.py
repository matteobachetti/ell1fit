"""A JAX reimplementation of the ell1fit log-posterior, for gradient samplers.

Why this exists
---------------
:mod:`ell1fit.posterior` builds a log-posterior out of numba kernels. That is
the right shape for a sampler that only ever asks for values -- emcee -- but
NUTS asks for *gradients*, and nothing in the numba path can supply them. This
module rebuilds the same posterior out of JAX primitives so that
``jax.grad`` works on it. :func:`run_nuts` is what ``--sampler nuts`` calls;
``tools/sampler_bench.py`` puts the same rebuild through its own adapter so a
gradient sampler can be measured on the same footing as the ensemble ones.

Nothing here is imported at package load time -- every function that needs
``jax`` or ``numpyro`` imports them lazily, so the base ``ell1fit`` install
does not require either. ``run_nuts`` raises a clear ``ImportError`` pointing
at ``pip install ell1fit[nuts]`` if they are missing.

It is a **reimplementation, not a wrapper**, and that is the risk it carries:
two expressions of one model can drift apart silently. Two things hold them
together. :func:`check_against_numba` compares the two log-posteriors at fixed
probe positions, and :func:`check_gradient` compares this module's analytic
gradient against finite differences of the *numba* posterior -- so the gradient
is checked against the original implementation rather than against itself.
:func:`run_nuts` runs both before sampling, and both are cheap.

What is deliberately different
------------------------------
**The deorbiting loop is not differentiated.** Reverse-mode autodiff cannot go
through a loop whose length depends on the data, and does not need to: at the
solution the derivative follows from the equation being solved (the implicit
function theorem), which is what ``jax.lax.custom_root`` applies. The loop is
therefore the same as in the numba kernel, and its cost is not paid again in the
backward pass.

**Hard prior bounds return ``-inf`` with a zero gradient.** A NUTS trajectory
that steps outside a flat prior's support gets infinite energy and the step is
rejected as divergent, which is what the bound means. It is not a smooth
barrier and does not pretend to be.
"""

import numpy as np


#: Density floor before the logarithm, matching ``UniformCubicTemplate.loglike``.
TEMPLATE_FLOOR = 1e-12


def enable_x64():
    """Put JAX in float64 before anything builds an array.

    Not optional. The dominant phase term is ``F0 * t``, which reaches ~1e6
    cycles here; float32 would leave ~0.1 cycles of resolution, which is a
    hundred times coarser than the whole posterior is wide.
    """
    import jax

    jax.config.update("jax_enable_x64", True)


def _orbit_is_invertible(jnp, pb, a1, eps1, eps2):
    """JAX twin of :func:`ell1fit.phase_utils.orbit_is_invertible`."""
    e_squared = eps1 * eps1 + eps2 * eps2
    velocity_over_c = jnp.abs(a1) * 2 * jnp.pi / jnp.abs(pb)
    limit = jnp.sqrt(jnp.where(e_squared < 1, 1 - e_squared, 0.0))
    # e < 1 needs its own check: with |eps2| > 1 the left side can be negative,
    # and so below a limit of 0.
    return (e_squared < 1) & (velocity_over_c * (1 - jnp.sign(a1) * eps2) < limit)


def _deorbit(jnp, lax, times, pb, a1, tasc, eps1, eps2):
    """Remove the delays of an exact Keplerian orbit from event times.

    JAX twin of :func:`ell1fit.phase_utils._ell1_deorbit`: the same equation for
    the position ``F`` along the orbit, and the same Newton iteration guarded by
    a bisection. See :func:`ell1fit.phase_utils._keplerian_shape` for the
    formulas. ``eps1`` and ``eps2`` must describe an ellipse, ``e < 1``.
    """
    from .phase_utils import MAX_DEORBIT_ITERATIONS

    omega = 2.0 * jnp.pi / pb
    velocity = omega * a1
    target = omega * (times - tasc)
    b = 1.0 / (1.0 + jnp.sqrt(1.0 - eps1 * eps1 - eps2 * eps2))
    coeff_sin, coeff_cos = 1.0 - b * eps2 * eps2, b * eps1 * eps2

    def shape(F):
        return coeff_sin * jnp.sin(F) + coeff_cos * jnp.cos(F) + 0.5 * eps1

    def excess(F):
        return F + eps1 * jnp.cos(F) - eps2 * jnp.sin(F) + velocity * shape(F) - target

    def slope(F):
        s, c = jnp.sin(F), jnp.cos(F)
        return 1.0 - eps1 * s - eps2 * c + velocity * (coeff_sin * c - coeff_cos * s)

    def solve(func, start):
        # sqrt has no derivative at 0, but nothing in here is differentiated.
        e = jnp.sqrt(eps1 * eps1 + eps2 * eps2)
        width = 1.1 * (e + jnp.abs(velocity) * (1.0 + 2.5 * e))

        def unfinished(state):
            _, _, _, step, n_iter = state
            return jnp.any(jnp.abs(step) > 1e-10) & (n_iter < MAX_DEORBIT_ITERATIONS)

        def body(state):
            F, low, high, _, n_iter = state
            value = func(F)
            low, high = jnp.where(value > 0, low, F), jnp.where(value > 0, F, high)
            new = F - value / slope(F)
            outside = ~((new >= low) & (new <= high))
            new = jnp.where(outside, 0.5 * (low + high), new)
            step = jnp.where(outside, high - low, new - F)
            return new, low, high, step, n_iter + 1

        state = (start, start - width, start + width, jnp.ones_like(start), 0)
        return lax.while_loop(unfinished, body, state)[0]

    F = lax.custom_root(
        excess,
        lax.stop_gradient(target),
        solve,
        # Every photon has its own equation, so the linear problem is a division.
        lambda linear, y: y / linear(jnp.ones_like(y)),
    )
    return times - a1 * shape(F)


def _fast_phase(jnp, times, frequency_derivatives):
    """JAX twin of :func:`ell1fit.phase_utils._fast_phase_generic`.

    The specialised one- and two-derivative kernels in ``phase_utils`` exist to
    save an array multiply per term under numba; XLA fuses the whole expression
    either way, so only the general form is carried here. It is the same Taylor
    series accumulated in the same order.
    """
    total = jnp.zeros_like(times)
    t_pow = jnp.ones_like(times)
    fact = 1.0
    n = 0.0
    for f in frequency_derivatives:
        t_pow = t_pow * times
        n += 1
        fact *= n
        total = total + (1.0 / fact * f) * t_pow
    return total


def _template_terms(jnp, phases, coefficients, x0, dx, n_intervals):
    """Evaluate the uniform-grid cubic template at each phase.

    JAX twin of :func:`ell1fit.templates._evaluate_uniform_cubic_floored`. The
    interval index is a piecewise constant of phase, so it contributes no
    gradient -- correct, because the spline is continuous across its knots and
    the derivative comes entirely from the polynomial piece.
    """
    ph = phases - jnp.floor(phases)
    # ``x0`` is -dx/2, so ``(ph - x0) / dx`` is never negative and the numba
    # kernel's truncating ``int()`` and this floor agree.
    j = jnp.clip(jnp.floor((ph - x0) / dx).astype(jnp.int32), 0, n_intervals - 1)
    u = ph - (x0 + j * dx)
    c = coefficients[j]
    return c[:, 0] + u * (c[:, 1] + u * (c[:, 2] + u * c[:, 3]))


def _template_loglike(jnp, phases, coefficients, x0, dx, n_intervals, weights):
    """Summed log-density of ``phases``, weighted or not.

    Follows :meth:`ell1fit.templates.UniformCubicTemplate.loglike`: the floor is
    applied to whatever goes inside the logarithm, which for a weighted fit is
    the mixture ``1 + w (T - 1)`` rather than the template itself.
    """
    values = _template_terms(jnp, phases, coefficients, x0, dx, n_intervals)
    if weights is not None:
        values = weights * values + (1.0 - weights)
    return jnp.sum(jnp.log(jnp.maximum(values, TEMPLATE_FLOOR)))


def _check_prior_translation(func, translated, probe_values):
    """Assert a translated prior reproduces the original at every probe value.

    Deliberately a separate function rather than a block at the end of
    :func:`_translate_prior`. The translated priors are closures over their
    constants, and a closure captures the *variable*, not its value -- so a
    check sharing their scope can rebind a name they close over and change the
    function it just finished approving. That is not hypothetical: this check
    once used a local called ``scale``, evaluated the rebuilt prior, passed,
    and then clobbered the Gaussian's width with an unrelated number. Every
    Gaussian prior went flat and the checker reported success, because it had
    already taken its samples. Keeping the scopes disjoint makes that
    unrepresentable.
    """
    reference = np.array([float(func(v)) for v in probe_values])
    rebuilt = np.array([float(translated(v)) for v in probe_values])
    if not np.array_equal(np.isfinite(reference), np.isfinite(rebuilt)):
        raise AssertionError(f"Translated prior {func!r} disagrees on where it is finite")
    finite = np.isfinite(reference) & np.isfinite(rebuilt)
    if finite.any():
        worst = np.max(np.abs(reference[finite] - rebuilt[finite]))
        magnitude = max(1.0, np.max(np.abs(reference[finite])))
        if worst > 1e-10 * magnitude:
            raise AssertionError(f"Translated prior {func!r} differs by {worst:.3e}")


def _translate_prior(jnp, func, probe_values):
    """Rebuild one log-prior as a JAX expression, and verify the rebuild.

    ``probe_values`` are physical values spanning the range the parameter can
    plausibly reach. The translated prior must reproduce the original at every
    one of them, including the infinities, or this raises: a prior that is
    quietly wrong changes the answer without changing the diagnostics.
    """
    from .priors import _FlatLogPrior, _PeriodicNormalLogPrior, _PeriodicUniformLogPrior

    if isinstance(func, _FlatLogPrior):
        low, high = func.bound0, func.bound1

        def translated(value):
            return jnp.where((value < low) | (value > high), -jnp.inf, 0.0)

    elif isinstance(func, _PeriodicUniformLogPrior):
        center = func.center
        period = func.period
        half_width = func.half_width

        def translated(value):
            dx = jnp.mod(value - center + 0.5 * period, period) - 0.5 * period
            return jnp.where(jnp.abs(dx) > half_width, -jnp.inf, 0.0)

    elif isinstance(func, _PeriodicNormalLogPrior):
        center = func.center
        period = func.period
        sigma = func.sigma
        norm_const = func.norm_const

        def translated(value):
            dx = jnp.mod(value - center + 0.5 * period, period) - 0.5 * period
            return norm_const - 0.5 * (dx / sigma) ** 2

    elif hasattr(func, "__self__") and hasattr(func.__self__, "kwds"):
        # A frozen ``scipy.stats.norm``; ``assign_logpriors`` builds these with
        # keyword arguments only.
        frozen = func.__self__
        loc = float(frozen.kwds.get("loc", 0.0))
        scale = float(frozen.kwds.get("scale", 1.0))
        norm_const = -0.5 * np.log(2 * np.pi) - np.log(scale)

        def translated(value):
            return norm_const - 0.5 * ((value - loc) / scale) ** 2

    else:
        raise NotImplementedError(
            f"No JAX translation for log-prior {func!r}. Add one in "
            "ell1fit/nuts_sampling.py rather than letting the sampler run "
            "against a prior it does not implement."
        )

    _check_prior_translation(func, translated, probe_values)
    return translated


def _frequency_derivative_names(parameters, file_index):
    """Names of the frequency derivatives present for one file, in order."""
    names = []
    count = 0
    while f"F{count}_{file_index}" in parameters:
        names.append(f"F{count}_{file_index}")
        count += 1
    return names


def build_jax_logpost(observations, setup, jit=True):
    """Build the log-posterior of ``setup`` as a differentiable JAX function.

    Takes the same position vector as
    :func:`ell1fit.posterior._build_posterior_functions`'s third return value --
    local coordinates, ``physical = local * factor + initial`` -- so a position
    is interchangeable between the two implementations and the harness can
    compare them directly.

    Returns
    -------
    callable
        ``position -> log posterior``, differentiable with ``jax.grad``.
    """
    import jax
    import jax.numpy as jnp
    from jax import lax

    from .templates import UniformCubicTemplate

    parameters = setup.parameters
    names = list(setup.parameter_names)
    factors = [float(f) for f in setup.factors]
    baseline = [float(v) for v in setup.baseline_values]
    index_of = {name: k for k, name in enumerate(names)}
    n_files = len(observations.times_from_pepoch)

    times = [jnp.asarray(t, dtype=jnp.float64) for t in observations.times_from_pepoch]
    zero = jnp.zeros(1, dtype=jnp.float64)

    templates = []
    for template in setup.template_funcs:
        if not isinstance(template, UniformCubicTemplate):
            raise NotImplementedError(
                f"Only UniformCubicTemplate is translated to JAX, got {type(template).__name__}"
            )
        templates.append(
            (
                jnp.asarray(template.coefficients, dtype=jnp.float64),
                float(template.x0),
                float(template.dx),
                int(template.n_intervals),
            )
        )

    weights = None
    if setup.weights is not None:
        weights = [jnp.asarray(w, dtype=jnp.float64) for w in setup.weights]

    # Priors are probed over the interval the local coordinate would have to
    # cross to leave a sane region: +-50 sigma in local units, which for a hard
    # bound straddles it and for a Gaussian spans its tails.
    priors = []
    for k, func in enumerate(setup.logprior_funcs):
        probe = baseline[k] + factors[k] * np.linspace(-50.0, 50.0, 201)
        priors.append(_translate_prior(jnp, func, probe))

    frequency_names = [_frequency_derivative_names(parameters, i) for i in range(n_files)]

    def physical(name, position):
        """Physical value of ``name``: from the position if free, else fixed."""
        k = index_of.get(name)
        if k is None:
            return float(parameters[name])
        return position[k] * factors[k] + baseline[k]

    def logpost(position):
        logprior = 0.0
        for k, prior in enumerate(priors):
            logprior = logprior + prior(position[k] * factors[k] + baseline[k])

        pb = physical("PB", position)
        a1 = physical("A1", position)
        eps1 = physical("EPS1", position)
        eps2 = physical("EPS2", position)
        tasc = physical("TASC", position)
        # Absent from parameter dictionaries built by hand rather than from a
        # timing model, where it means "no orbital-size drift".
        a1dot = physical("A1DOT", position) if "A1DOT" in parameters else 0.0

        loglike = 0.0
        invertible = True
        for i in range(n_files):
            pb_i = pb + parameters.get(f"PB_offset_{i}", 0.0)
            a1_i = (
                a1
                + parameters.get(f"A1_offset_{i}", 0.0)
                + a1dot * parameters.get(f"binary_dt_{i}", 0.0)
            )
            eps1_i = eps1 + parameters.get(f"EPS1_offset_{i}", 0.0)
            eps2_i = eps2 + parameters.get(f"EPS2_offset_{i}", 0.0)

            # The same screen ``_calculate_phases`` applies, which raises there
            # and is turned into -inf by ``func_to_maximize``. A refused orbit is
            # replaced by none at all, because a NaN computed here would survive
            # in the gradient even though its value is discarded below.
            valid = _orbit_is_invertible(jnp, pb_i, a1_i, eps1_i, eps2_i)
            invertible = invertible & valid
            a1_i, eps1_i, eps2_i = (jnp.where(valid, v, 0.0) for v in (a1_i, eps1_i, eps2_i))

            tasc_raw = (
                tasc + parameters.get(f"TASC_offset_{i}", 0.0) - parameters[f"PEPOCH_{i}"]
            ) * 86400.0
            tasc_i = jnp.mod(tasc_raw + 0.5 * pb_i, pb_i) - 0.5 * pb_i

            deorbited = _deorbit(jnp, lax, times[i], pb_i, a1_i, tasc_i, eps1_i, eps2_i)
            deorbited_pepoch = _deorbit(jnp, lax, zero, pb_i, a1_i, tasc_i, eps1_i, eps2_i)

            derivatives = [physical(name, position) for name in frequency_names[i]]
            phase_pepoch = _fast_phase(jnp, deorbited_pepoch, derivatives)[0]
            phases = (
                physical(f"Phase_{i}", position)
                - phase_pepoch
                + _fast_phase(jnp, deorbited, derivatives)
            )
            # Wrapped here and again inside the template, exactly as the numba
            # path does. Not redundant: a phase a hair below zero wraps to
            # exactly 1.0 on the first pass and to 0.0 on the second.
            phases = phases - jnp.floor(phases)

            coefficients, x0, dx, n_intervals = templates[i]
            loglike = loglike + _template_loglike(
                jnp,
                phases,
                coefficients,
                x0,
                dx,
                n_intervals,
                None if weights is None else weights[i],
            )

        return jnp.where(
            jnp.isinf(logprior), logprior, jnp.where(invertible, loglike + logprior, -jnp.inf)
        )

    return jax.jit(logpost) if jit else logpost


def check_against_numba(observations, setup, start, logpost, n_probes=24, jitter=None, seed=90210):
    """Check the JAX rebuild reproduces the numba posterior it stands in for.

    Probes at the starting point and at ``n_probes`` positions jittered around
    it, on the scale the posterior is actually sampled on rather than a scale of
    order one -- in local coordinates one unit is a million sigma, so a probe
    ball of radius one lands outside every prior and would compare two ways of
    saying ``-inf``.

    Parameters
    ----------
    logpost : callable
        The numba posterior being stood in for -- ``func_to_maximize`` from
        :func:`ell1fit.posterior._build_posterior_functions`.

    Returns
    -------
    dict
        ``worst_absolute_difference`` alongside the range the log-posterior
        covers over the same probes, which is what makes the first number
        readable: a discrepancy matters relative to how much the posterior
        varies across the region being sampled, not in absolute terms.

    Notes
    -----
    Exact agreement is not on offer and its absence is not a defect. The numba
    deorbiting kernels are compiled with ``fastmath``, so their arithmetic is
    reassociated; the two implementations differ in the last bit of the
    deorbited times, around 1.5e-11 s on a 1e5 s baseline, and a few times 1e4
    events accumulate that into ~1e-6 of log-posterior. Tightening the numba
    iteration's tolerance does not move it, which is what identifies it as
    rounding rather than an unconverged loop.
    """
    from .scaling import TARGET_LOCAL_SIGMA

    if jitter is None:
        jitter = TARGET_LOCAL_SIGMA
    ndim = len(start)
    rng = np.random.default_rng(seed)
    probes = np.vstack([start, start + jitter * rng.normal(size=(n_probes, ndim))])

    logpost_jax = build_jax_logpost(observations, setup)
    reference = np.array([float(logpost(p)) for p in probes])
    rebuilt = np.array([float(logpost_jax(p)) for p in probes])
    return {
        "n_probes": int(probes.shape[0]),
        "worst_absolute_difference": float(np.max(np.abs(reference - rebuilt))),
        "logpost_range_over_probes": float(reference.max() - reference.min()),
    }


def check_gradient(observations, setup, start, n_probes=4, jitter=None, seed=90211):
    """Check ``jax.grad`` of the rebuilt posterior against central differences.

    Differenced against **this module's own** log-posterior rather than the
    numba one, and deliberately so. Differencing the numba posterior sounds
    like the stronger test but is not available: its value carries ~1e-6 of
    rounding (see :func:`check_against_numba`), which a step of a hundredth of
    a sigma amplifies into a few times 1e-4 relative -- so such a check reports
    the differencing error and would pass whether or not the gradient were
    right. The two checks divide the work instead: this one says the derivative
    matches the function, :func:`check_against_numba` says the function matches
    the model.
    """
    import jax

    from .scaling import TARGET_LOCAL_SIGMA

    if jitter is None:
        jitter = TARGET_LOCAL_SIGMA
    ndim = len(start)
    rng = np.random.default_rng(seed)
    probes = np.vstack([start, start + jitter * rng.normal(size=(n_probes, ndim))])

    logpost_jax = build_jax_logpost(observations, setup)
    gradient = jax.jit(jax.grad(logpost_jax))
    step = 0.01 * jitter

    worst = 0.0
    for probe in probes:
        analytic = np.asarray(gradient(probe))
        differenced = np.empty_like(analytic)
        for k in range(ndim):
            ahead, behind = probe.copy(), probe.copy()
            ahead[k] += step
            behind[k] -= step
            differenced[k] = (float(logpost_jax(ahead)) - float(logpost_jax(behind))) / (2 * step)
        floor = 1e-6 * np.max(np.abs(analytic))
        worst = max(
            worst, np.max(np.abs(analytic - differenced) / np.maximum(np.abs(differenced), floor))
        )
    return {"n_probes": int(probes.shape[0]), "worst_relative_difference": float(worst)}


def _load_nuts_checkpoint(path):
    """Load a NUTS checkpoint if one exists, else ``None``."""
    import os
    import pickle

    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


def _save_nuts_checkpoint(path, checkpoint):
    """Write a NUTS checkpoint atomically.

    Written to a temporary file and renamed into place, so a process killed
    mid-write leaves either the old checkpoint or the new one, never a
    truncated pickle that the next resume attempt would fail to load.
    """
    import os
    import pickle

    tmp_path = path + ".tmp"
    with open(tmp_path, "wb") as f:
        pickle.dump(checkpoint, f)
    os.replace(tmp_path, path)


def run_nuts(
    observations,
    setup,
    func_to_maximize,
    starting_pars,
    outroot="chain_results",
    labels=None,
    corner_labels=None,
    draws=4000,
    chains=4,
    target_accept=0.8,
    max_tree_depth=10,
    rhat_gate=1.01,
    checkpoint_every=1000,
    seed=None,
):
    """Run NUTS (numpyro) against the JAX rebuild, and summarize like emcee.

    The production counterpart of :func:`ell1fit.mcmc_utils.safe_run_sampler`,
    called when ``optimize_solution(..., sampler="nuts")``.

    ``draws`` is total per chain, split evenly between warm-up and kept
    samples -- the same convention ``tools/sampler_bench.py`` uses, and not
    the same quantity as ``--nsteps`` (which sizes the emcee ensemble and is
    tuned for its much larger calls-per-effective-sample).

    **Checkpointing covers the kept-sample phase only, not warm-up.** Warm-up
    tunes the step size and mass matrix together as one run; a truncated
    adaptation is not a meaningful thing to resume from, so it always runs to
    completion uninterrupted. After that, kept samples are drawn in batches of
    ``checkpoint_every`` and the running state -- samples so far, divergences,
    and numpyro's own ``last_state`` (step size, mass matrix, RNG key) -- is
    pickled to ``outroot + '_nuts_checkpoint.pkl'`` after each batch. A run
    resumed from that file continues the chain exactly where it left off
    rather than re-adapting: ``post_warmup_state`` carries the tuned kernel
    state forward, so a batch after resume costs the same as one that never
    stopped. If the file already holds ``draws`` or more kept samples, nothing
    is resampled -- the stored summary is reused directly, mirroring
    ``safe_run_sampler``'s own "nothing to be done" branch.

    **No adaptive re-run.** ``safe_run_sampler`` keeps sampling until its
    autocorrelation-based convergence check passes. This runs exactly
    ``draws`` per chain and reports whatever R-hat that reached -- logged as a
    warning, not retried, if it is above ``rhat_gate``. Raising ``draws`` and
    letting the checkpoint carry the extra work is the way to push past a
    failed gate; nothing in this function tests it for you.

    Before sampling, :func:`check_against_numba` and :func:`check_gradient`
    verify this JAX rebuild against the numba posterior it stands in for;
    their results are logged and returned as ``jax_agreement`` /
    ``jax_gradient_check`` so a silent drift between the two implementations
    is visible in the output rather than only in a log file. Skipped on
    resume from a checkpoint that already has enough kept samples, since
    nothing new is being sampled to verify.

    Returns
    -------
    dict
        Same shape as :func:`ell1fit.mcmc_utils.calculate_result_array_from_samples`
        (``label_p`` percentiles, ``date``, ``nsamples``), plus ``rhat_max``,
        ``divergences``, and the two verification results above.
    """
    import logging

    try:
        import jax
        import jax.numpy as jnp
        from numpyro.diagnostics import summary
        from numpyro.infer import MCMC, NUTS
    except ImportError as exc:
        raise ImportError(
            "sampler='nuts' needs jax and numpyro: pip install ell1fit[nuts]"
        ) from exc

    from .mcmc_utils import plot_mcmc_results, save_flat_samples

    starting_pars = np.asarray(starting_pars)
    ndim = len(starting_pars)
    if labels is None:
        labels = list(map(r"$\theta_{{{0}}}$".format, range(1, ndim + 1)))

    enable_x64()

    warmup = draws // 2
    kept = draws - warmup
    checkpoint_path = outroot + "_nuts_checkpoint.pkl"
    checkpoint = _load_nuts_checkpoint(checkpoint_path)

    if checkpoint is not None and checkpoint["kept_done"] >= kept:
        logging.info(
            f"NUTS checkpoint {checkpoint_path} already has "
            f"{checkpoint['kept_done']} >= {kept} kept draws; reusing it."
        )
        chain_samples = checkpoint["chain_samples"]
        diverging = checkpoint["diverging"]
        agreement = checkpoint["jax_agreement"]
        derivative = checkpoint["jax_gradient_check"]
    else:
        agreement = check_against_numba(observations, setup, starting_pars, func_to_maximize)
        derivative = check_gradient(observations, setup, starting_pars)
        logging.info(f"JAX/numba agreement check: {agreement}")
        logging.info(f"JAX gradient check: {derivative}")

        logpost = build_jax_logpost(observations, setup)

        def potential(position):
            return -logpost(position)

        kernel = NUTS(
            potential_fn=potential,
            target_accept_prob=target_accept,
            max_tree_depth=max_tree_depth,
        )

        if checkpoint is None:
            seed = np.random.default_rng().integers(2**31) if seed is None else seed
            rng = np.random.default_rng(seed)
            start = starting_pars + rng.normal(0.0, 1e-6, size=(chains, ndim))

            first_batch = min(checkpoint_every, kept)
            mcmc = MCMC(
                kernel,
                num_warmup=warmup,
                num_samples=first_batch,
                num_chains=chains,
                chain_method="sequential",
                progress_bar=False,
            )
            key = jax.random.PRNGKey(seed)
            mcmc.run(key, init_params=jnp.asarray(start), extra_fields=("diverging",))
            chain_samples = np.asarray(mcmc.get_samples(group_by_chain=True))
            diverging = np.asarray(mcmc.get_extra_fields()["diverging"])
            kept_done = first_batch
            last_state = mcmc.last_state
        else:
            chain_samples = checkpoint["chain_samples"]
            diverging = checkpoint["diverging"]
            kept_done = checkpoint["kept_done"]
            last_state = checkpoint["last_state"]

        logging.info(f"NUTS kept samples so far: {kept_done}/{kept}")
        _save_nuts_checkpoint(
            checkpoint_path,
            {
                "kept_done": kept_done,
                "chain_samples": chain_samples,
                "diverging": diverging,
                "last_state": last_state,
                "jax_agreement": agreement,
                "jax_gradient_check": derivative,
            },
        )

        while kept_done < kept:
            batch = min(checkpoint_every, kept - kept_done)
            mcmc = MCMC(
                kernel,
                num_warmup=0,
                num_samples=batch,
                num_chains=chains,
                chain_method="sequential",
                progress_bar=False,
            )
            mcmc.post_warmup_state = last_state
            # A NUTS kernel built in this call has never sampled, so numpyro
            # requires *some* init_params to compile its sample function --
            # even on a resume, where post_warmup_state means the value here
            # is computed and then discarded in favour of the resumed state.
            # Verified: an init_params filled with 1000.0 still resumes from
            # last_state.z, not from 1000.0. The last kept position keeps the
            # placeholder harmless rather than proving the point adversarially.
            placeholder_init = jnp.asarray(chain_samples[:, -1, :])
            mcmc.run(
                mcmc.post_warmup_state.rng_key,
                init_params=placeholder_init,
                extra_fields=("diverging",),
            )
            new_samples = np.asarray(mcmc.get_samples(group_by_chain=True))
            new_diverging = np.asarray(mcmc.get_extra_fields()["diverging"])
            chain_samples = np.concatenate([chain_samples, new_samples], axis=1)
            diverging = np.concatenate([diverging, new_diverging])
            kept_done += batch
            last_state = mcmc.last_state

            logging.info(f"NUTS kept samples so far: {kept_done}/{kept}")
            _save_nuts_checkpoint(
                checkpoint_path,
                {
                    "kept_done": kept_done,
                    "chain_samples": chain_samples,
                    "diverging": diverging,
                    "last_state": last_state,
                    "jax_agreement": agreement,
                    "jax_gradient_check": derivative,
                },
            )

    rhat = summary(chain_samples)["Param:0"]["r_hat"]
    rhat_max = float(np.max(rhat))
    if rhat_max >= rhat_gate:
        logging.warning(
            f"NUTS R-hat {rhat_max:.4f} did not clear the gate ({rhat_gate}) after "
            f"{draws} draws on {chains} chains; the posterior below may be under-sampled."
        )

    flat_samples = chain_samples.reshape(-1, ndim)
    result_dict = {}
    percs = [1, 10, 16, 50, 84, 90, 99]
    for i in range(ndim):
        mcmc_percentiles = np.percentile(flat_samples[:, i], percs)
        for i_p, p in enumerate(percs):
            result_dict[labels[i] + f"_{p:g}"] = mcmc_percentiles[i_p]

    from astropy.time import Time

    result_dict["date"] = Time.now().mjd
    result_dict["nsamples"] = flat_samples.shape[0]
    result_dict["rhat_max"] = rhat_max
    result_dict["divergences"] = int(np.sum(diverging))
    result_dict["jax_agreement"] = agreement
    result_dict["jax_gradient_check"] = derivative

    save_flat_samples(outroot, flat_samples, labels)
    plot_mcmc_results(
        flat_samples=flat_samples,
        labels=corner_labels or labels,
        fname=outroot + "_corner",
    )

    return result_dict
