Why the code looks like this
============================

Some decisions in ``ell1fit`` look arbitrary until you know what goes wrong
without them. This page records those, so the reasoning does not have to be
rediscovered — several of them were, expensively.

Parameters are handled in local coordinates
-------------------------------------------

Every fitted parameter is represented as

.. math::

   \mathrm{physical} = \mathrm{local} \times \mathrm{factor} + \mathrm{initial}

and the optimizer and sampler both work entirely in the local variable.

The reason is conditioning. A joint fit may vary ``F0`` — a frequency in Hz
known to fifteen significant digits — alongside ``A1`` in light-seconds and a
pulse phase of order unity. An optimizer that steps the same distance in every
direction, or an MCMC that spreads its walkers by a fixed amount, behaves
sensibly only if those directions are comparably scaled. In local coordinates
the starting point is the origin and the convention is that **one standard
deviation is one local unit** for every parameter
(:data:`ell1fit.scaling.TARGET_LOCAL_SIGMA`). Corner plots are drawn in these
coordinates, so the choice is also what makes their axis labels read directly
as sigmas rather than carrying a shared multiplier on every panel.

That convention is easy to state and easy to get wrong, and the number itself
used to be ``1e-6``. The refinement loop was written with a convergence
threshold of ``0.1``, on the belief that the factors normalised each parameter
to order unity; against ``1e-6`` that was :math:`10^5\sigma`, so convergence was
declared on essentially every first pass. The threshold is now expressed as a
multiple of :data:`ell1fit.scaling.TARGET_LOCAL_SIGMA` so the units are visible
at the point of definition -- which is why it survived the constant changing.

Two things downstream were written in absolute terms and so were quietly tied
to that number. ``scipy.optimize``'s finite-difference probe is one; it is now
set explicitly, as :data:`ell1fit.scaling.OPTIMIZER_EPS`, in units of sigma.
``emcee.moves.DESnookerMove`` is the other, and is discussed under
:doc:`performance`.

The factors are measured, not assumed
--------------------------------------

:func:`ell1fit.scaling.get_factors` derives each parameter's scale from whatever
uncertainty is available — but for some parameters there is none. ``Phase_i``
has its uncertainty recorded as zero, no model-based estimate covers it, and it
falls through to a default of 1 while every other parameter gets a data-derived
value. The result was directions differing in scale by a factor of a thousand.

Rather than invent a formula for each parameter type,
:func:`ell1fit.scaling.precondition_factors` measures the curvature of the
actual posterior and rescales. This needs no per-parameter knowledge and adapts
to the data.

Which uncertainty to believe
----------------------------

:func:`ell1fit.scaling.get_factors` takes the **smallest** of the candidate
scales — a ``--prior`` width, the uncertainty quoted in the parfile, and the
model heuristic — because the narrowest is the one that would otherwise start
walkers outside its own support. That also lets a single nonsense-small number
in a parfile drive the step size to zero, so a parfile's sigma is checked
against the model's own scale for the same parameter and dropped when it falls
below it by more than
:data:`ell1fit.scaling.MIN_CREDIBLE_UNCERTAINTY_RATIO`. A ``--prior`` width is
a deliberate statement by the user and is never filtered; neither is the
heuristic itself.

The cut is a **ratio**, not an absolute number, and that is the whole point. A
fixed floor carries hidden units. Its predecessor was written as
``max(zoom, 1e-12)`` while one local unit was ``1e-6``, so it meant "reject
below 1e-18" — reasonable for a quoted ``sigma(F0)``. When
:data:`ell1fit.scaling.TARGET_LOCAL_SIGMA` became 1, the threshold moved by
:math:`10^6` without the line changing, and began rejecting every scale below
``1e-12``: that is *every* spin derivative of order two and above, since
:math:`\sigma_{F_k}` goes as :math:`1/T^{k+1}`. Fitting ``F2`` or higher over a
long continuous block was impossible until it was replaced — the optimizer
returned its starting point unchanged and the sampler accepted 4% of proposals.
A ratio has no units to fall out of step with, and it tracks the spin order for
free.

The reference is a *resolution*, so the cut must be generous: a measurement
beats :math:`1/T^{k+1}` by roughly its significance, which is two decades for a
routine detection and more for a bright one.

A stored chain belongs to a coordinate frame
--------------------------------------------

:func:`ell1fit.mcmc_utils.safe_run_sampler` checkpoints into an HDF5 backend and
resumes from it on a rerun, which is what makes a long fit interruptible. The
samples in it are *local* coordinates, though: the physical value is
``sample * factor + initial``. Change the scaling — a different ``--prior``
width, a parfile quoting different uncertainties, or a change to
:func:`ell1fit.scaling.get_factors` itself — and the same stored number now
means a different frequency, epoch or axis.

Nothing in the file name records that. The name encodes the parameter *names*,
so a fit over a different parameter set already lands in a different file; a
rerun of the *same* parameters under a new scaling reuses the same one. The
chain then resumes into values it never visited, and the only outward sign is an
acceptance rate that collapses — which reads like a hard posterior rather than
like a bug.

Each run therefore stamps the backend with
:func:`ell1fit.mcmc_utils.local_frame_key`, a digest of the parameter names,
their factors and their initial values. A stored chain whose stamp differs is
discarded with a warning instead of continued, and so is one carrying no stamp
at all: those predate the check and cannot be vouched for. Redoing a chain is
far cheaper than trusting a wrong one.

Times are relative to each file's own PEPOCH
--------------------------------------------

Spin phase is :math:`F_0 t`, so the magnitude of :math:`t` directly determines
how much of the float64 significand survives. Referencing every file to a common
epoch would inflate :math:`t` by the campaign length and consume precision that
:doc:`performance` shows is only comfortable because :math:`t` stays small.

This is also why the parameter dictionaries carry ``F0_0``, ``F0_1``, … and
``PEPOCH_0``, ``PEPOCH_1``, … rather than a single spin solution.

TASC is only defined modulo PB
-------------------------------

The shared timing model is re-referenced to the mean ``PEPOCH``, so the ``TASC``
a fit reports may differ from the input parfile's by a whole number of orbits
while describing the identical orbit. In one test dataset the difference was 17
orbits — about 43 days.

Any comparison of two ``TASC`` values must therefore reduce the difference
modulo ``PB`` first. Comparing them directly produces a spectacular but
meaningless discrepancy.

Superluminal orbits are rejected, not attempted
------------------------------------------------

Deorbiting means finding the time of emission of each photon from its time of
arrival. This has a single answer only while photons arrive in the order they
were emitted, that is, while the pulsar moves towards us more slowly than light.
For an orbit with eccentricity :math:`e`, the largest speed of approach in units
of :math:`c` is

.. math::

   \frac{2\pi A_1}{P_B}\,\frac{1 - \epsilon_2}{\sqrt{1 - e^2}}

(for positive :math:`A_1`), and it has to stay below 1. A value of :math:`e` of 1
or more is not a closed orbit, and is refused as well.

An optimizer or sampler exploring freely *will* propose such positions, and a
Gaussian prior cannot stop it: its log-density there is enormously negative but
still finite, so a guard testing for :math:`-\infty` never fires. The posterior
therefore screens with :func:`ell1fit.phase_utils.orbit_is_invertible` and
returns :math:`-\infty` itself, and the iteration carries a hard cap so that no
input can make it run forever.

Templates are built before priors
----------------------------------

The template determines each file's phase-zero offset, and that offset is the
value the ``Phase_i`` prior is centred on. Assigning priors first leaves them
centred on a placeholder. This ordering is enforced by the structure of
:func:`ell1fit.pipeline.ell1fit` and noted at the call site.

The comparison phaseogram's reference is captured early
--------------------------------------------------------

The left-hand panel of the before/after phaseogram shows the solution the run
started from. It is captured *before* refinement, because refinement re-centres
the baseline: deriving the reference afterwards yields the refined solution, and
the comparison becomes that solution plotted against itself — a diagnostic that
looks perfect however badly the fit went.

EPS1 pairs with cos 2Phi, EPS2 with sin 2Phi
---------------------------------------------

ELL1 replaces the eccentricity and the longitude of periastron, which are
individually ill-defined for a nearly circular orbit, with the Laplace–Lagrange
pair

.. math::

   \epsilon_1 = e \sin\omega, \qquad \epsilon_2 = e \cos\omega,

and expands the Roemer delay. To first order in :math:`e`,

.. math::

   \Delta_R(t) = x \left[ \sin\Phi
                 + \frac{\epsilon_2}{2}\sin 2\Phi
                 - \frac{\epsilon_1}{2}\cos 2\Phi \right].

The parameterisation is due to Lange et al. (2001), *MNRAS* **326**, 274; the
implementation of record is tempo's `bnryell1.f
<https://github.com/nanograv/tempo/blob/master/src/bnryell1.f>`_, whose header
states the two definitions above and credits Wex (1998). PINT is a faithful
port of it. Both now add terms of higher order in :math:`e`. This package uses
no expansion at all: see `The orbital delay is exact`_. The formula above is
still what the exact delay becomes when :math:`e` is small.

Note that the pairing is *asymmetric*: :math:`\epsilon_2` goes with
:math:`\sin 2\Phi` and :math:`\epsilon_1` with :math:`-\cos 2\Phi`. Exchanging
them is a first-order error, not a subtlety.

This package got it wrong, and the way it got it wrong is worth recording. The
old expression was

.. math::

   \Delta_R(t) = x \left[ \sin\Phi
                 + \frac{\epsilon_1}{2}\sin 2\Phi
                 + \frac{\epsilon_2}{2}\cos 2\Phi \right],

which is not a random transposition of two labels. ``bnryell1.f`` computes both
``dre``, the delay, and ``drep``, its derivative with respect to orbital phase.
The old eccentric terms are **exactly half of** ``drep``\ 's — they agree to
1.1e-16 — grafted onto :math:`\sin\Phi`. The halving is what made the result
look plausible, since ``dre``\ 's eccentric terms carry a factor
:math:`\tfrac{1}{2}` and ``drep``\ 's carry 1. Somebody read one line too far
down the file.

Two things then conspired to hide it for a long time.

**Only** :math:`\omega` **moves.** Under the exchange,
:math:`e = \sqrt{\epsilon_1^2 + \epsilon_2^2}` is invariant, so the eccentricity
*magnitude* — the quantity anyone actually reports — comes out right. What
rotates is :math:`\omega`, by exactly 90 degrees. Nothing looks obviously
broken.

**The generator shared the mistake.** :mod:`ell1fit.tests.datagen` is
deliberately independent of ``phase_utils``, so that agreement between them is
evidence rather than tautology — but its orbital delay had been written to match
the package rather than the published model. Every recovery test therefore
injected the wrong orbit, fitted it with the same wrong orbit, and passed. This
is the general hazard, and it is worth stating in the abstract: **a generator
that shares the model under test can only ever demonstrate self-consistency.**
It catches implementation errors and is blind to convention errors.

So the guard is a comparison against something neither implementation can
influence: an exact Keplerian orbit from a textbook, with Kepler's equation
solved numerically. ``test_exact_orbit.py`` requires agreement to
:math:`10^{-9}` s for eccentricities up to 0.7 and several values of
:math:`\omega`; exchanging the two parameters, or changing the sign of one, would
fail it by many orders of magnitude.

The cost of the old convention, for scale: at :math:`e = 0.005` the delay was
wrong by 0.0035\ :math:`\,x`, which for ``A1`` = 22.2 lt-s and ``F0`` = 7.5 Hz
is 0.078 s, or 0.58 rotations.

.. warning::

   PINT's ``ELL1model.delayI`` docstring writes the delay as
   ``a1*(sin(Phi)+eps1/2*sin(2*Phi)+eps1/2*cos(2*Phi))``. It names ``eps1``
   twice, and it puts ``eps1`` on ``sin(2*Phi)`` where PINT's own computing path
   puts ``eps2``. It is a stale comment on the inverse-timing expansion and
   contradicts the code beneath it; do not read the model out of it.

The orbital delay is exact
--------------------------

ELL1 is an expansion for small eccentricities, but its *parameters* are not.
Any Keplerian orbit can be described with ``TASC``, ``EPS1`` and ``EPS2``, and the
delay can be calculated from them with no approximation. That is what ``ell1fit``
does. In the past it used the expansion to second order in :math:`e`, whose error
grows as :math:`e^3`.

**The formula.** Let :math:`F` be the *eccentric anomaly* — the angle that gives
the position of the pulsar on its ellipse — measured from the ascending node
instead of periastron. With
:math:`\Phi = 2\pi(t_{\rm emit} - T_{ASC})/P_B`, Kepler's equation and the delay
are

.. math::

   \Phi &= F + \epsilon_1 \cos F - \epsilon_2 \sin F, \\
   \frac{\Delta_R}{A_1} &= (1 - b\,\epsilon_2^2) \sin F
        + b\,\epsilon_1 \epsilon_2 \cos F + \frac{\epsilon_1}{2},
   \qquad b = \frac{1}{1 + \sqrt{1 - \epsilon_1^2 - \epsilon_2^2}}.

Neither :math:`\omega` nor the time of periastron appears, so nothing goes wrong
for a circular orbit, where they have no meaning: there :math:`F = \Phi` and the
delay is :math:`A_1\sin\Phi`.

This is not a new model. The position on the orbit is eq. 17 of Pál (2009), here
projected on the line of sight. Yang et al. (2026) fit the same parameters with
an exact delay, in a model they call ELL1R; they calculate it through
:math:`e`, :math:`\omega` and the time of periastron.

**The constant.** In the physical delay the last term is :math:`-\epsilon_1`, not
:math:`+\epsilon_1/2`: the centre of an ellipse is not at its focus. ELL1 leaves
out this constant, :math:`-\tfrac{3}{2}\epsilon_1`, because a constant delay
cannot be measured: it only changes the pulse phase and, very slightly, the
time from which the orbit is counted. We leave it out too, so ``TASC`` keeps the
meaning it has in ELL1 and in PINT, and solutions fitted in the past remain
comparable. It has to be remembered in only one case, the conversion to a model
that uses periastron, such as DD:

.. math::

   T_0 = T_{ASC} + \frac{\omega}{2\pi} P_B + \frac{3}{2}\,\epsilon_1 A_1 .

The last term is 5 ms for the orbit of M82 X-2 with :math:`\epsilon_1 = 1.5\times
10^{-4}`.

**The solution.** We know the time of arrival, not that of emission. Since
:math:`t_{\rm emit} = t_{\rm obs} - \Delta_R`, putting the delay into Kepler's
equation leaves one equation with one unknown, :math:`F`. It is solved with
Newton's method, which needs one sine and one cosine per step. The solution is
known to lie in a certain interval; if a step ever leaves it, the interval is
divided in two instead, so that the wild orbits a sampler can propose are also
solved correctly.

**Precision and speed.** For 200,000 photons on the orbit of M82 X-2
(:math:`A_1 = 22.2` light-seconds, :math:`F_0 = 0.73` Hz), on one core:

.. list-table::
   :header-rows: 1
   :widths: 16 21 21 21 21

   * - :math:`e`
     - second order: error (cycles)
     - exact: error (cycles)
     - second order: time (ms)
     - exact: time (ms)
   * - 0
     - 0
     - < 5e-11
     - 23.9
     - 20.5
   * - 0.0016
     - 4.5e-8
     - < 5e-11
     - 23.9
     - 21
   * - 0.01
     - 1.1e-5
     - < 5e-11
     - 27.6
     - 21.5
   * - 0.1
     - 0.011
     - < 5e-11
     - 29.6
     - 27.5
   * - 0.7
     - 3.9
     - < 5e-11
     - 30.7
     - 39.3

The exact formula is not slower at the eccentricities found in practice, so there
is no option to choose the old one.

**The parameter file is a different matter.** ``ell1fit`` writes its results as a
``BINARY ELL1`` model, and PINT calculates that model as a series up to third
order in :math:`e`. The difference from the orbit that was fitted is up to
:math:`0.65\,e^4 A_1` seconds. When it exceeds :math:`10^{-3}` cycles, the
program logs a warning: the numbers in the file are right, but PINT will not
calculate the same pulse phases from them.

Orbital derivatives are propagated per epoch, not fitted
--------------------------------------------------------

The fit uses one binary: a single ``PB``, ``TASC``, ``A1``, ``EPS1`` and
``EPS2``, shared by every file. But a solution is only valid at the epoch it is
referenced to, and an orbital derivative carries it away from that epoch. For a
long time the shared values were taken from one snapshot at the mean ``PEPOCH``
and applied to every file regardless of when it was observed.

The resulting phase error grows as :math:`\dot{P_b} \times \mathrm{baseline}^2`.
Measured against the exact orbit count
:math:`N(t) = x - \tfrac{1}{2}\dot{P_b}x^2`, with :math:`x = (t - T_{asc})/P_b`:

.. list-table::
   :header-rows: 1
   :widths: 20 20 30 30

   * - :math:`\dot{P_b}`
     - baseline
     - one mean-epoch snapshot
     - propagated per epoch
   * - 1e-11
     - 1 yr
     - 2.9e-05 cycles
     - 1.3e-09
   * - 1e-10
     - 10 yr
     - 3.0e-02 cycles
     - 7.5e-09
   * - 1e-09
     - 10 yr
     - 3.0e-01 cycles
     - 2.5e-07

A fit resolves about 1e-3 cycles, so the snapshot is wrong by more than the
measurement is worth over a multi-year baseline with a derivative in the range
redbacks and black widows actually show.

Each file therefore carries a **fixed** offset — ``PB_offset_i``,
``TASC_offset_i``, ``A1_offset_i``, ``EPS1_offset_i``, ``EPS2_offset_i`` — added
to the global value before phases are computed. Three things about them are
deliberate.

**They are constants, not parameters.** The offsets are second order
(:math:`\Delta P_b = \dot{P_b}\,\Delta t`), so moving ``PB`` by its own
uncertainty changes them negligibly. They can be computed once at load and never
revisited inside the likelihood.

**PINT computes them.** The propagation goes through the same
``change_binary_epoch`` that aligns the models in the first place. Deriving it
here would make agreement with PINT a tautology instead of a check, and would
silently drop the parameterizations (``FB0``/``FB1``) and the other derivatives
(``A1DOT``, ``EPS1DOT``, ``EPS2DOT``) that it already handles.

**The** ``TASC`` **offset is the one that matters, and it is not obvious.**
:func:`ell1fit.phase_utils._calculate_phases` brings ``TASC`` near each
``PEPOCH`` by wrapping it modulo ``PB``, which re-adds :math:`n P_b` computed
with the *trial* period — and that is right, because it is how a ``PB`` error
grows into a phase offset across epochs, which is what makes ``PB`` measurable
from multi-epoch data at all. What the wrap cannot express is the quadratic term
the exact model accumulates, :math:`n^2 P_b \dot{P_b}/2`. ``TASC_offset``
supplies exactly that residual.

Correcting the period *without* it is the tempting half of this fix, and it
accomplishes nothing: it flips the sign of the residual while leaving its
magnitude alone. Measured at :math:`\dot{P_b}` = 1e-10 over three years, the
period correction alone improves the error by **0.15%**, against a factor of
**300,000** when both are applied.

Parameter names share a namespace with result fields
-----------------------------------------------------

:func:`ell1fit.fitting.optimize_solution` merges the parameter dictionary into
the results dictionary before writing the output table. The two therefore share
one namespace, and a parameter whose name collides with a result field silently
overwrites it — no error, no warning, just a wrong number in a column.

This is not hypothetical. The epoch offsets above were first called ``dPB_i``,
``dA1_i``, and so on, which reads naturally. But posterior percentiles are
written as ``d<par>_<percentile>``, so ``dA1_1`` — intended as "the ``A1``
offset for file 1" — landed on top of **the first percentile of the fitted**
``A1``. ``tools/refactor_net.py`` caught it; nothing else would have.

Hence the ``<PAR>_offset_<i>`` spelling, which cannot collide, and a test that
asserts no parameter key ends in something a percentile field could produce. Any
new per-file quantity should be checked the same way.

Tests assert physics, not stored numbers
-----------------------------------------

The obvious way to protect a numerical pipeline is to pin its output and assert
equality forever after. This project deliberately does not, for two reasons.

Pinned numbers cannot distinguish *correct* from *consistently wrong*: a bias
that predates the reference file is locked in and reported as success. And the
MCMC path depends on the RNG stream, so pinned percentiles fire on every library
upgrade, training everyone to regenerate the reference without looking.

So the checked-in tests assert that the fit recovers a known injected solution
within its own quoted uncertainty. Bit-for-bit comparison is still the right
tool for verifying that a *refactor* changed nothing — but it belongs in
``tools/refactor_net.py``, run before and after on one machine, not in the test
suite.

One corollary is worth stating: **do not assert that one measurement beats
another unless the margin is real.** Two tests in this repository originally
demanded an improvement in a regime where both quantities were noise; both
passed locally and failed in CI. Either make the case hard enough that the
effect exists, or assert the absolute property that must hold.
