# Update: nine more models of dark energy

The main project, one folder up, recreates DESI's evidence for dark energy that changes with time. It describes the change with one formula, as DESI's main paper does: w(a) = w0 + wa (1 − a), where w is the equation of state of dark energy and a the scale factor of the universe. This folder asks how much of the answer comes from the data and how much from that formula.

We fitted nine more models of w(a) to the same data, the full CMB included, with one set of neural networks in place of CAMB for all of them. The results are compared with DESI's companion paper on such models ([arXiv 2503.14743](https://arxiv.org/abs/2503.14743)) and with an independent analysis ([arXiv 2609.10567](https://arxiv.org/abs/2609.10567)).

**The results are in [report/REPORT.md](report/REPORT.md).** In short: three other formulas with two parameters fit as well as w0 + wa (1 − a), so the evidence does not depend on that formula. In every model that fits well, w is above −1 today and was below −1 before a redshift of 0.4 to 0.5. The highest Bayes factors belong to mirage, a model with one parameter, with odds against ΛCDM of 950 to 1 with the DES-SN5YR supernovae and 30 to 1 with their recalibrated version. A field that never goes below −1 does about as well as w0 + wa (1 − a) by Bayes factors once supernovae are included, so whether w really crossed −1 stays open.

Everything in this folder is new. It uses the main project's code in [`../scripts`](../scripts) and does not repeat it.

## The models

Formulas, constants and priors are those of DESI's companion paper. ΛCDM is a special case of every model, so all of them are measured against the same reference.

| Name in the code | w(a) | Parameters with uniform priors | In words |
|---|---|---|---|
| `cpl` | w0 + wa (1 − a) | w0 from −3 to 1, wa from −3 to 2, w0 + wa < 0 | the model of the main project, repeated as a control |
| `ba` | w0 + wa (1 − a) / (a² + (1 − a)²) | the same | Barboza and Alcaniz; finite at all times, also in the future |
| `exp` | w0 + wa (exp(1 − a) − 1) | the same | changes faster in the past than `cpl` |
| `log` | w0 − wa ln a | the same | keeps changing, without a limit in the past |
| `jbp` | w0 + wa a (1 − a) | the same | Jassal, Bagla and Padmanabhan; furthest from w0 at redshift 1, back at w0 in the early universe |
| `mirage` | w0 + wa (1 − a) with wa = −3.66 (1 + w0) | w0 from −3 to 1, w0 + wa < 0 | the line in the plane of `cpl` on which the distance to the CMB stays close to that in ΛCDM |
| `thawalg` | −1 + (1 + w0) aᵖ ((1 + b) / (1 + b a⁻³))^(1 − p/3) with b = 0.5 | w0 from −1 to 1, p from 0 to 30 | algebraic thawing: a field that is frozen at w = −1 and starts to roll late, never below −1 |
| `thawcal` | w0 + wa (1 − a) with wa = −1.58 (1 + w0) | w0 from −3 to 1, w0 + wa < 0 | calibrated thawing: the line in the plane of `cpl` that many thawing fields follow |
| `wcdm` | w0 | w0 from −3 to 1, w0 < 0 | constant, but not necessarily −1 |
| `emergent` | −1 − Δ / (3 ln 10) · (1 + tanh(Δ log₁₀((1 + z) / (1 + z_t)))) | Δ from −3 to 10 | for Δ > 0, dark energy that was absent early and emerges late; z_t is the redshift at which it equals matter |

`jbpwide` is `jbp` with wa from −6 to 6, the prior of the independent analysis.

## What is new in the method

The networks of the main project take w0 and wa as inputs. In another model these two numbers mean something else, so each model would need networks of its own. The new networks take a description that every model has: how the ratio of dark energy to matter changed with time, and the same for Ω_DE (1 + w), both compressed to 14 numbers by principal components. One set of four networks, trained on 7253 CAMB spectra of all models together, then serves them all. To see how far this carries, six networks were trained with one model left out and tested on that model: four passed, and two failed badly (JBP and algebraic thawing), so a new kind of w(a) needs training spectra of its own.

CAMB itself gets w(a) as a table, with the PPF treatment of dark energy that allows w to cross −1. For w0 + wa (1 − a) the table gives the same spectra as CAMB's own formula.

Every model also gets a Bayes factor against ΛCDM with DESI's CMB data. Because the same range of wa means a different range of w in each model, a second set of Bayes factors uses priors that are matched between the models.

## Running it

The update needs the main project's environment, data and the results of its stage 3: the CAMB spectra and the sampling region, and the ΛCDM fits, best fits and checks against CAMB. Set them up as the [main README](../README.md) says. Then, from the repository root:

```bash
python -I "Github's updated/scripts/91_forms_checks.py" density    # the formulas: seconds
python -I "Github's updated/scripts/90_forms_region.py"            # where the posterior of each model lies: 8 min
python -I "Github's updated/scripts/91_forms_checks.py" geometry   # distances and H0 against CAMB: a minute
bash "Github's updated/scripts/run_forms_make.sh"                  # 5960 CAMB runs: 1 h 10 min
bash "Github's updated/scripts/run_forms.sh" all                   # networks, fits, checks, tables and figures: about 8 h
python -I "Github's updated/scripts/98_forms_report.py"            # the report
python -I "Github's updated/scripts/99_forms_extra.py" thawing     # follow-up check, 7 min; the two others, emergent and slope: a minute
```

Finished parts are skipped when a command is started again. The times are those of the original run on a laptop with 12 processor threads, 12 GB of memory for Linux and an NVIDIA RTX 3050 with 4 GB. All results go to `results/stage4/`, next to those of the main project.

## Guide through the scripts

| Script | What it does |
|---|---|
| `de_forms.py` | the library: w(a) and the density of every model, the priors, the geometry (H0 from θ_MC, BAO and supernova distances), CAMB with a table of w(a), the networks and their inputs, and the main project's likelihood with these networks |
| `90_forms_region.py` | fits every new model to BAO and DESI's compressed CMB prior, to find where the networks are needed |
| `91_forms_checks.py` | checks before any training: `density` (w(a) against the slope of the density), `geometry` (against CAMB), `speed` (CAMB runs per hour) |
| `92_forms_emulator.py` | the networks: `make` (CAMB spectra of one model), `train`, `test`; `train TAG without MODEL` leaves one model out |
| `93_forms_fit.py` | posterior and ln Z of one model and data set: `gpu` (walkers, then importance sampling), `nested` (nautilus), `many` (a list) |
| `94_forms_bestfit.py` | best fits: Newton's method with the networks, finished with CAMB, scored with the published likelihood code |
| `95_forms_camb_check.py` | 200 samples of every posterior scored again with CAMB and re-weighted |
| `96_forms_summary.py` | all results against the published numbers and the limits: `results/stage4/summary.md` and `.json` |
| `97_forms_figures.py` | the figures |
| `98_forms_report.py` | the report, from `report_template.md` and the result files |
| `99_forms_extra.py` | three follow-up checks the report quotes: `thawing` (is there a better fit of algebraic thawing at any w0 and p?), `emergent` (its formula computed again with scipy), `slope` (how Δχ² reacts when w changes a little with time) |
| `run_forms_make.sh`, `run_forms.sh` | the two queues |
| `paths.py` | finds the main project's code and folders |

The data sets are called `none` (DESI + CMB), `nolens` (without the CMB lensing data), `pantheonplus`, `union3`, `desy5` and `dovekie`. `log` is a model here, not a log file.

## Limits fixed before the fits

A result outside its limit is reported as a miss. The check of ln Z against the wider model was added while the fits were running, before any of its numbers had been computed.

| Comparison | Pass if |
|---|---|
| Networks on test spectra, for each model | error of every multipole within 0.1 of its experimental error at 99% of the spectra; χ² against CAMB's spectra below 0.1 at 99% of the spectra a posterior can reach |
| Networks against CAMB, from the re-weighted samples | every dark energy parameter within 0.1σ, ln B within 0.05 |
| Importance sampling against nested sampling | ln Z within 0.05 |
| ln Z of a model against the wider model that contains it | within 0.1 for ΛCDM in the models with one parameter and for the lines in the plane of `cpl`, within 0.05 for `jbp` in `jbpwide` |
| Sampling region | weight near its edges below 0.001 |
| `cpl` through the new networks against the main project | means within 0.02σ, ln B within 0.05 |
| Δχ² of the best fits against DESI's companion paper | within 0.3 |
| Means and standard deviations against arXiv 2609.10567 | means within 0.1 of its standard deviations, standard deviations within 10% |

The [main README](../README.md) has the license and the note on the use of AI, which hold for this folder too.
