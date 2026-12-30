"""``ell1decay``: measure PBDOT (and test for PBDDOT) from a set of per-epoch
``ell1fit`` TASC results, replacing a standalone research script that did the
same thing with ``emcee`` and an externally-maintained reference ``.par``.

Three nested models are always fit and compared, never one in isolation:
MLIN is an offset plus a linear drift and no period derivative at all, M0
adds the quadratic term (PBDOT), M1 adds the cubic one (PBDDOT). Their
evidences (via nested sampling) give one Bayes factor per derivative --
MLIN-vs-M0 for PBDOT, M0-vs-M1 for PBDDOT -- and those comparisons, not just
the point estimates, are the reason this command exists. Each Bayes factor
also decides whether its derivative is reported as a measurement or as an
upper limit (see :mod:`ell1fit.limits`).
"""

import argparse
import copy
import json
import logging
import os

import astropy.units as u
import numpy as np

from .limits import DEFAULT_UPPER_LIMIT_LEVEL, signed_parameter_summary
from .logging import configure_logging
from .plotting import add_figure_format_argument, set_figure_format
from .mcmc_utils import plot_mcmc_comparison
from .orbital_decay_data import (
    EpochPruningError,
    OrbitalModelCompatibilityError,
    build_reference_model,
    check_compatibility,
    load_epochs,
    prune_large_errors,
)
from .orbital_decay_model import (
    EpochPosteriors,
    delta_tasc_model,
    derivative_scale,
    log_likelihood_epoch_posteriors,
    physical_from_beta,
)
from .orbital_decay_sampling import (
    DETECTION_LN_BF,
    bayes_factor,
    default_bounds,
    laplace_cross_check,
    run_seed_scatter,
)

__all__ = ["fit_orbital_decay", "main"]


def _assemble_data(epochs, ref_model):
    """Build ``(x, y, yerrn, yerrp, posteriors)`` from the epochs and a ``PBDOT = 0`` reference.

    ``y`` is each epoch's fitted TASC minus the *nearest* ascending-node time
    the reference model predicts (``ref_TASC + n*ref_PB`` for the integer
    ``n`` closest to that epoch's own TASC) -- TASC is only ever defined
    modulo PB, so without this wrap ``y`` would jump by whole multiples of PB
    between epochs instead of tracking the genuine deviation. ``x`` is time
    since the reference model's own ``TASC`` (the ascending node
    :func:`build_reference_model` picked closest to the requested reference
    epoch), measured at each epoch's own fitted TASC rather than its (looser,
    mid-observation) ``PEPOCH``. The origin must be that TASC and not the raw
    reference epoch: PINT's ELL1 model counts PB's evolution from TASC, so
    the fitted offset and slope at ``x = 0`` are only the ``.par`` file's
    TASC and PB if ``x = 0`` *is* TASC. Measuring from the raw epoch, up to
    PB/2 away, biases the written PB by ``PBDOT`` times that distance.

    ``posteriors`` is each epoch's TASC posterior (:class:`EpochPosteriors`),
    the likelihood the fit uses; ``yerrn``/``yerrp`` only draw error bars and
    drive the error-bar cuts. It is rebuilt from the percentiles every input
    file carries, so one file with fewer percentiles coarsens all of them.
    """
    ref_tasc = float(ref_model.TASC.value)
    ref_pb = float(ref_model.PB.value)

    x, y, yerrn, yerrp = [], [], [], []
    for epoch in epochs:
        n_orbits = round((epoch.tasc - ref_tasc) / ref_pb)
        predicted_tasc = ref_tasc + n_orbits * ref_pb
        x.append(epoch.tasc - ref_tasc)
        y.append((epoch.tasc - predicted_tasc) * 86400.0)
        yerrn.append(epoch.tasc_err[0] * 86400.0)
        yerrp.append(epoch.tasc_err[1] * 86400.0)

    common = sorted(set.intersection(*(set(e.tasc_percentiles) for e in epochs)))
    offsets = [[e.tasc_percentiles[p] * 86400.0 for p in common] for e in epochs]
    posteriors = EpochPosteriors(offsets, common)
    return np.array(x), np.array(y), np.array(yerrn), np.array(yerrp), posteriors


def _fit_model(order, x, y, posteriors, baseline_days, labels, nlive, dlogz, seeds, outroot):
    def loglikelihood(beta):
        return log_likelihood_epoch_posteriors(beta, x, y, posteriors, baseline_days)

    bounds = default_bounds(y, order)
    result = run_seed_scatter(
        loglikelihood, bounds, labels, n_seeds=seeds, nlive=nlive, dlogz=dlogz, outroot=outroot
    )
    result["laplace_log_evidence"] = laplace_cross_check(
        loglikelihood, bounds, result["map_position"]
    )
    result["loglikelihood"] = loglikelihood
    return result


def _derivative_summary(
    result,
    order,
    baseline_days,
    pb0_days,
    name,
    bf,
    threshold,
    upper_limit_level=DEFAULT_UPPER_LIMIT_LEVEL,
    unit=None,
):
    """Summarize one PB derivative's posterior as a measurement or a limit.

    The chain is converted to physical units by a single multiplication --
    ``beta[order]`` enters the derivative linearly (see
    :func:`ell1fit.orbital_decay_model.derivative_scale`) -- so the whole
    posterior is summarized, not just its percentiles.

    Whether to quote a value or a limit is decided by ``bf``, the
    nested-sampling Bayes factor against the model that omits this term
    entirely, rather than by any statistic of this one model's posterior: the
    question "does the data need this parameter?" is a model comparison, and
    this command already pays for the evidences that answer it.
    """
    samples = result["flat_samples"][:, order] * derivative_scale(order, baseline_days, pb0_days)
    detected = bool(bf["ln_bf"] >= threshold)
    summary = signed_parameter_summary(
        samples, name, detected=detected, upper_limit_level=upper_limit_level, unit=unit
    )
    summary[f"{name}_ln_bf"] = bf["ln_bf"]
    summary[f"{name}_ln_bf_err"] = bf["ln_bf_err"]
    summary[f"{name}_detection_ln_bf"] = float(threshold)
    return summary


def _write_diagnostic_plot(
    x, y, yerrn, yerrp, baseline_days, m0_result, m1_result, fname, units="hour"
):
    """delta_tasc(t) data with both models' median curves and posterior-draw
    fans overlaid, distinguishably colored, with a residual panel.

    Two panels stacked inside one journal column, so the figure needs the room
    that ``"column-tall"`` gives it; margins come from ``constrained_layout``,
    which leaves the width exactly a column (see :mod:`ell1fit.plotting`).

    The residual panel stays in seconds whatever ``units`` the data panel is
    drawn in: the residuals of a fit that worked are several orders of magnitude
    smaller than the signal, and rescaling both by the same factor would print
    the lower axis as a row of zeros.
    """
    import matplotlib.pyplot as plt
    from astropy import units as u

    from .plotting import DATA_COLOR, GUIDE_COLOR, figure_size, plot_style_context, save_figure

    factor = u.s.to(units)

    x_smooth = np.linspace(x.min(), x.max(), 400)

    with plot_style_context():
        fig, (ax_data, ax_resid) = plt.subplots(
            2,
            1,
            sharex=True,
            figsize=figure_size("column-tall"),
            height_ratios=[3, 1.5],
            layout="constrained",
        )

        data_handle = ax_data.errorbar(
            x,
            y * factor,
            yerr=[yerrn * factor, yerrp * factor],
            fmt="o",
            color=DATA_COLOR,
            ms=3.5,
            zorder=5,
        )
        handles, labels = [data_handle], ["data"]

        models = [
            ("M0 (PBDOT)", m0_result, "C0", "-"),
            ("M1 (PBDOT+PBDDOT)", m1_result, "C1", "--"),
        ]
        for name, result, color, linestyle in models:
            draws = result["flat_samples"]
            n_draws = min(200, draws.shape[0])
            draw_idx = np.random.default_rng(0).choice(draws.shape[0], n_draws, replace=False)
            for i in draw_idx:
                ax_data.plot(
                    x_smooth,
                    delta_tasc_model(draws[i], x_smooth, baseline_days) * factor,
                    color=color,
                    alpha=0.02,
                    zorder=1,
                )
            beta_median = np.median(draws, axis=0)
            (line,) = ax_data.plot(
                x_smooth,
                delta_tasc_model(beta_median, x_smooth, baseline_days) * factor,
                color=color,
                linestyle=linestyle,
                zorder=4,
            )
            handles.append(line)
            labels.append(name)
            residual = y - delta_tasc_model(beta_median, x, baseline_days)
            ax_resid.errorbar(
                x, residual, yerr=[yerrn, yerrp], fmt="o", color=color, ms=2.5, alpha=0.7
            )

        ax_resid.axhline(0, color=GUIDE_COLOR, linewidth=0.8, linestyle=":")
        ax_data.set_ylabel(rf"$\Delta$TASC ({units})")
        ax_resid.set_ylabel("residual (s)")
        ax_resid.set_xlabel("days since reference epoch")
        # Handles are ordered by hand: matplotlib collects plain lines before
        # errorbar containers, which would list the data last in a legend whose
        # first entry should be what was measured.
        ax_data.legend(handles, labels, loc="best")
        return save_figure(fig, fname)


def _write_parfile(ref_model, m0_result, baseline_days, pb0_days, outroot):
    """Write ``{outroot}.par`` with M0's median PBDOT/PB/TASC and an uncertainty
    equal to the larger of its two one-sigma half-widths, matching
    :func:`ell1fit.create_parfile.update_model`'s parfile convention (a
    ``.par`` file can only hold one symmetric uncertainty).

    M1 is never adopted here, regardless of the Bayes factor -- it is
    reported in the JSON output, not written into the ephemeris.
    """
    beta_16, beta_50, beta_84 = np.percentile(m0_result["flat_samples"], [16, 50, 84], axis=0)
    phys_16 = physical_from_beta(beta_16, baseline_days, pb0_days)
    phys_50 = physical_from_beta(beta_50, baseline_days, pb0_days)
    phys_84 = physical_from_beta(beta_84, baseline_days, pb0_days)

    def sym_err(key):
        return max(abs(phys_50[key] - phys_16[key]), abs(phys_84[key] - phys_50[key]))

    model = copy.deepcopy(ref_model)
    model.TASC.value = model.TASC.value + phys_50["tasc_offset_sec"] / 86400.0
    model.TASC.uncertainty_value = sym_err("tasc_offset_sec") / 86400.0
    model.PB.value = model.PB.value + phys_50["pb_offset_sec"] / 86400.0
    model.PB.uncertainty_value = sym_err("pb_offset_sec") / 86400.0
    # PBDOT.value silently multiplies by 1e-12 whenever the magnitude passed
    # exceeds 1e-7 (PINT's "PBDOT 7.2 means 7.2e-12" parfile convention,
    # pint.models.parameter.floatParameter._set_quantity) -- setting .quantity
    # with an explicit dimensionless unit bypasses that magnitude-guessing
    # heuristic instead of relying on our fitted value happening to stay
    # under the threshold.
    model.PBDOT.quantity = phys_50["PBDOT"] * u.dimensionless_unscaled
    model.PBDOT.uncertainty = sym_err("PBDOT") * u.dimensionless_unscaled

    fname = outroot + ".par"
    with open(fname, "w") as fobj:
        # The info header calls getpass.getuser(), which falls back to the
        # Unix-only ``pwd`` module when no user variable is set (e.g. under tox
        # on Windows); skip it there, as pipeline.py and create_parfile.py do.
        fobj.write(model.as_parfile(include_info=os.name != "nt"))
    return fname


def fit_orbital_decay(
    files,
    outroot="orbital_decay",
    nlive=500,
    dlogz=0.1,
    seeds=3,
    compat_tolerance=1e-9,
    pbdot_impact_fraction=1.0,
    max_tasc_error=None,
    max_tasc_error_ratio=None,
    reference_epoch=None,
    write_parfile=True,
    upper_limit_level=DEFAULT_UPPER_LIMIT_LEVEL,
    detection_ln_bf=DETECTION_LN_BF,
):
    """Load, validate, fit MLIN, M0 and M1, and write every output artifact.

    Parameters
    ----------
    max_tasc_error, max_tasc_error_ratio : float or None
        Error-bar cuts applied before anything else looks at the epochs, so a
        badly determined one cannot trip the compatibility checks or drag the
        reference epoch around either. Both off by default. See
        :func:`ell1fit.orbital_decay_data.prune_large_errors`.
    upper_limit_level : float
        Credible level of the magnitude upper limit quoted for a derivative
        that is not detected. See :mod:`ell1fit.limits`.
    detection_ln_bf : float
        ln Bayes factor, against the model that omits the term, that a
        derivative must reach before a measurement is quoted instead of a
        limit.

    Returns
    -------
    dict
        Also written to ``{outroot}_results.json``.
    """
    epochs = load_epochs(files)
    n_input_epochs = len(epochs)
    epochs, pruned_epochs = prune_large_errors(
        epochs, max_tasc_error=max_tasc_error, max_tasc_error_ratio=max_tasc_error_ratio
    )
    check_compatibility(
        epochs, tolerance=compat_tolerance, pbdot_impact_fraction=pbdot_impact_fraction
    )
    ref_model = build_reference_model(epochs, reference_epoch=reference_epoch)

    x, y, yerrn, yerrp, posteriors = _assemble_data(epochs, ref_model)
    baseline_days = float(x.max() - x.min())
    pb0_days = float(ref_model.PB.value)

    mlin_result = _fit_model(
        1,
        x,
        y,
        posteriors,
        baseline_days,
        ["b0", "b1"],
        nlive,
        dlogz,
        seeds,
        outroot + "_mlin",
    )
    m0_result = _fit_model(
        2,
        x,
        y,
        posteriors,
        baseline_days,
        ["b0", "b1", "b2"],
        nlive,
        dlogz,
        seeds,
        outroot + "_m0",
    )
    m1_result = _fit_model(
        3,
        x,
        y,
        posteriors,
        baseline_days,
        ["b0", "b1", "b2", "b3"],
        nlive,
        dlogz,
        seeds,
        outroot + "_m1",
    )

    bf_pbddot = bayes_factor(
        m0_result, m1_result, lower_label="M0 (PBDOT only)", higher_label="M1 (PBDOT+PBDDOT)"
    )
    bf_pbdot = bayes_factor(
        mlin_result, m0_result, lower_label="MLIN (no PBDOT)", higher_label="M0 (PBDOT)"
    )

    plot_mcmc_comparison(
        [m0_result["flat_samples"], m1_result["flat_samples"]],
        [["b0", "b1", "b2"], ["b0", "b1", "b2", "b3"]],
        ["M0", "M1"],
        outroot + "_comparison",
    )
    _write_diagnostic_plot(
        x, y, yerrn, yerrp, baseline_days, m0_result, m1_result, outroot + "_data"
    )

    beta_16_0, beta_50_0, beta_84_0 = np.percentile(m0_result["flat_samples"], [16, 50, 84], axis=0)
    beta_16_1, beta_50_1, beta_84_1 = np.percentile(m1_result["flat_samples"], [16, 50, 84], axis=0)
    phys_m0 = physical_from_beta(beta_50_0, baseline_days, pb0_days)
    phys_m1 = physical_from_beta(beta_50_1, baseline_days, pb0_days)

    def phys_err(order, beta_16, beta_50, beta_84, key):
        lo = physical_from_beta(beta_16, baseline_days, pb0_days)[key]
        mid = physical_from_beta(beta_50, baseline_days, pb0_days)[key]
        hi = physical_from_beta(beta_84, baseline_days, pb0_days)[key]
        return {"neg": mid - lo, "pos": hi - mid}

    pbdot_summary = _derivative_summary(
        m0_result,
        2,
        baseline_days,
        pb0_days,
        "PBDOT",
        bf_pbdot,
        detection_ln_bf,
        upper_limit_level=upper_limit_level,
    )
    pbddot_summary = _derivative_summary(
        m1_result,
        3,
        baseline_days,
        pb0_days,
        "PBDDOT",
        bf_pbddot,
        detection_ln_bf,
        upper_limit_level=upper_limit_level,
        unit="1/yr",
    )

    results = {
        "n_epochs": len(epochs),
        "n_input_epochs": n_input_epochs,
        "pruned_epochs": pruned_epochs,
        "baseline_days": baseline_days,
        "reference_epoch": float(ref_model.PEPOCH.value),
        "reference_tasc": float(ref_model.TASC.value),
        "PB0_days": pb0_days,
        "MLIN": {
            "log_evidence": mlin_result["log_evidence"],
            "log_evidence_err": mlin_result["log_evidence_err"],
            "laplace_log_evidence": mlin_result["laplace_log_evidence"],
            "peak_shortfall": mlin_result["peak_shortfall"],
            "converged": mlin_result["converged"],
        },
        "M0": {
            "PBDOT": phys_m0["PBDOT"],
            "PBDOT_err": phys_err(2, beta_16_0, beta_50_0, beta_84_0, "PBDOT"),
            "log_evidence": m0_result["log_evidence"],
            "log_evidence_err": m0_result["log_evidence_err"],
            "laplace_log_evidence": m0_result["laplace_log_evidence"],
            "peak_shortfall": m0_result["peak_shortfall"],
            "converged": m0_result["converged"],
            **pbdot_summary,
        },
        "M1": {
            "PBDOT": phys_m1["PBDOT"],
            "PBDOT_err": phys_err(3, beta_16_1, beta_50_1, beta_84_1, "PBDOT"),
            "PBDDOT_per_yr": phys_m1["PBDDOT"],
            "PBDDOT_per_yr_err": phys_err(3, beta_16_1, beta_50_1, beta_84_1, "PBDDOT"),
            "log_evidence": m1_result["log_evidence"],
            "log_evidence_err": m1_result["log_evidence_err"],
            "laplace_log_evidence": m1_result["laplace_log_evidence"],
            "peak_shortfall": m1_result["peak_shortfall"],
            "converged": m1_result["converged"],
            **pbddot_summary,
        },
        # "bayes_factor" is the M0-vs-M1 comparison this command has always
        # reported, kept under its original key so existing readers of the
        # JSON keep working; "bayes_factor_pbddot" is the same dict under the
        # name that says which derivative it is about.
        "bayes_factor": bf_pbddot,
        "bayes_factor_pbddot": bf_pbddot,
        "bayes_factor_pbdot": bf_pbdot,
    }

    with open(outroot + "_results.json", "w") as fobj:
        json.dump(results, fobj, indent=2)

    if write_parfile:
        results["parfile"] = _write_parfile(ref_model, m0_result, baseline_days, pb0_days, outroot)

    logging.info(
        f"ln BF (M0/MLIN) = {bf_pbdot['ln_bf']:.2f} +- {bf_pbdot['ln_bf_err']:.2f} "
        f"({bf_pbdot['interpretation']})"
    )
    logging.info(pbdot_summary["PBDOT_summary"])
    logging.info(
        f"ln BF (M1/M0) = {bf_pbddot['ln_bf']:.2f} +- {bf_pbddot['ln_bf_err']:.2f} "
        f"({bf_pbddot['interpretation']})"
    )
    logging.info(pbddot_summary["PBDDOT_summary"])

    return results


def main(args=None):
    parser = argparse.ArgumentParser(
        description="Fit PBDOT (and test for PBDDOT) from a set of ell1fit per-epoch TASC results."
    )
    parser.add_argument("files", nargs="+", help="ell1fit .ecsv result files, one per epoch")
    parser.add_argument("-o", "--outroot", default="orbital_decay", help="Output file root")
    parser.add_argument("--nlive", type=int, default=500, help="Nested sampling live points")
    parser.add_argument(
        "--dlogz", type=float, default=0.1, help="Nested sampling stopping criterion"
    )
    parser.add_argument("--seeds", type=int, default=3, help="Nested sampling repeats per model")
    parser.add_argument(
        "--compat-tolerance",
        type=float,
        default=1e-9,
        dest="compat_tolerance",
        help="Relative tolerance for the cross-file orbital-model compatibility check",
    )
    parser.add_argument(
        "--pbdot-impact-fraction",
        type=float,
        default=1.0,
        dest="pbdot_impact_fraction",
        help=(
            "Abort threshold for a file-to-file PBDOT disagreement, as a fraction of that "
            "epoch's own TASC uncertainty its spurious-delta_tasc impact would have to reach "
            "(see spurious_tasc_from_pbdot_mismatch). Below this fraction it is only a warning."
        ),
    )
    parser.add_argument(
        "--max-tasc-error",
        type=float,
        default=None,
        dest="max_tasc_error",
        help=(
            "Drop any epoch whose fitted TASC uncertainty exceeds this many seconds "
            "(default: no cut)"
        ),
    )
    parser.add_argument(
        "--max-tasc-error-ratio",
        type=float,
        default=None,
        dest="max_tasc_error_ratio",
        help=(
            "Drop any epoch whose fitted TASC uncertainty exceeds this multiple of the "
            "median across all input epochs -- a scale-free way to cut the few badly "
            "determined ones without looking up an absolute number (default: no cut)"
        ),
    )
    parser.add_argument(
        "--reference-epoch",
        type=float,
        default=None,
        dest="reference_epoch",
        help=(
            "Approximate MJD to reference the model at: the fit and the output .par "
            "are referenced to the ascending node (TASC) closest to it, where PINT "
            "counts PB from (default: mean PEPOCH across input files)"
        ),
    )
    parser.add_argument(
        "--upper-limit-level",
        type=float,
        default=DEFAULT_UPPER_LIMIT_LEVEL,
        dest="upper_limit_level",
        help=(
            "Credible level of the magnitude upper limit quoted for an undetected "
            "PBDOT or PBDDOT (default 0.95)"
        ),
    )
    parser.add_argument(
        "--detection-ln-bf",
        type=float,
        default=DETECTION_LN_BF,
        dest="detection_ln_bf",
        help=(
            "ln Bayes factor a derivative must reach against the model without it "
            "before a measurement is quoted instead of an upper limit (default 1, "
            "where the Kass & Raftery grading stops saying 'inconclusive')"
        ),
    )
    parser.add_argument(
        "--no-parfile",
        action="store_false",
        dest="write_parfile",
        help="Do not write {outroot}.par",
    )
    add_figure_format_argument(parser)
    parsed = parser.parse_args(args)

    configure_logging()
    set_figure_format(parsed.figure_format)

    try:
        fit_orbital_decay(
            parsed.files,
            outroot=parsed.outroot,
            nlive=parsed.nlive,
            dlogz=parsed.dlogz,
            seeds=parsed.seeds,
            compat_tolerance=parsed.compat_tolerance,
            pbdot_impact_fraction=parsed.pbdot_impact_fraction,
            max_tasc_error=parsed.max_tasc_error,
            max_tasc_error_ratio=parsed.max_tasc_error_ratio,
            reference_epoch=parsed.reference_epoch,
            write_parfile=parsed.write_parfile,
            upper_limit_level=parsed.upper_limit_level,
            detection_ln_bf=parsed.detection_ln_bf,
        )
    except (OrbitalModelCompatibilityError, EpochPruningError) as exc:
        logging.error(str(exc))
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
