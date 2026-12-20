# Does the answer depend on the formula? Ten models of dark energy against DESI DR2

Report of 20 December 2026, an update to the [main report](../../report/REPORT.md). A study project, not a paper and not peer reviewed. The [README](../README.md) has the formulas and priors of all models and a guide through the code.

## 1. The result

DESI's main paper describes dark energy that changes with time by one formula, w(a) = w0 + wa (1 − a), and so does our main report. The formula, called CPL, is a straight line in the scale factor a, chosen because it is simple. We fitted nine more models to the same data, the full CMB included, to see how much of the evidence belongs to the data and how much to the formula.

**The evidence does not depend on this formula.** Three other formulas with two parameters (BA, EXP and LOG in the tables) fit as well as CPL. In all six data combinations their Δχ² lie within 1.0 of each other, and their Bayes factors within 0.5 once the priors are matched. A fourth, JBP, is behind CPL by 3 to 5 in Δχ². DESI's companion paper (arXiv 2503.14743) had found the same for the best fits with Union3.

It does depend on the kind of change. In every model that fits well, w is above −1 today and was below −1 before a redshift of 0.4 to 0.5. A constant w is not preferred to ΛCDM in any combination, and neither is emergent dark energy.

Whether w really crossed −1 stays open. Algebraic thawing, a field whose w can never be below −1, improves Δχ² by 6.7 with Union3, where CPL improves it by 17.4, and hardly at all without supernovae (0.2 at most). But Bayes factors also charge a model for the histories its priors allow and the data exclude, and by that measure algebraic thawing keeps up with CPL once supernovae are included: ln B is −0.66 against −1.28 with Pantheon+, +1.91 against +2.64 with Union3, +4.35 against +3.94 with DES-SN5YR and +0.99 against +0.39 with the recalibrated DES-Dovekie. Without supernovae it is behind, −0.78 against +1.04.

The highest Bayes factors belong to mirage, a model with a single parameter: ln B is +1.78 for DESI + CMB, +1.74 with Pantheon+, +4.82 with Union3, +6.85 with DES-SN5YR and +3.46 with DES-Dovekie. DESI had put it on its list because earlier data pointed to it, so these numbers need some caution (section 4).

![Bayes factors](figures/fig_forms_lnb.png)

Figure: ln B of the ten models against ΛCDM for the six data combinations. Blue favours the model, orange favours ΛCDM. Models marked (1) have one extra parameter, the others two.

The supernova sample still matters more than the choice among the models that fit well. Replacing DES-SN5YR by its recalibrated version takes 3.4 to 3.6 off ln B in each of them.

One set of neural networks replaced CAMB, the code that computes the CMB, for all ten models. When 200 samples of every posterior were scored again with CAMB itself, no dark energy parameter moved by more than 0.002σ. DESI has published 21 values of Δχ² for these models and data; 20 of ours agree within the limit of 0.3 and one misses it (section 8).

## 2. What was done

The data, priors and settings are those of section 4 of the [main report](../../report/REPORT.md): DESI DR2 BAO, DESI's CMB data (Planck PR4 spectra, Planck 2018 at low multipoles, and the lensing data of Planck and ACT) and at most one supernova sample. That gives six data combinations: DESI + CMB, the same without the lensing data, and DESI + CMB with each of four supernova samples.

Ten models were fitted to each of them. Five have two parameters, w0 and wa, where w0 is the value of w today and wa sets how fast w moves away from it in the past. CPL, w0 + wa (1 − a), is named after its authors Chevallier, Polarski and Linder; BA, EXP, LOG and JBP bend the same curve in other ways. Four models have one parameter: a constant w, emergent dark energy, and two lines in the plane of w0 and wa, "mirage" and "calibrated thawing". The tenth, "algebraic thawing", describes a field that sits still at w = −1 for most of the history of the universe and then starts to roll. It has two parameters and can never go below w = −1.

ΛCDM, dark energy with w = −1 at all times, is a special case of all ten models, so all are measured against the same reference. Two numbers do that, as in the main report:

- Δχ² says how much better the best fit of a model describes the data than the best fit of ΛCDM. Wilks' rule turns it into σ, counting one or two extra parameters.
- ln B, the Bayes factor, compares how well two models predicted the data on average over everything their priors allow, so a model pays for extra parameters. ln B = 1 means odds of about 3 to 1 for the model, ln B = 3 about 20 to 1; negative values favour ΛCDM.

In every fit neural networks take the place of CAMB (section 6). Afterwards 200 samples of each posterior were scored again with CAMB itself and the published likelihood code, and the result was corrected for the difference. The numbers below include that correction. It never moved a dark energy parameter by more than 0.0015σ or ln B by more than 0.004. The best fits were finished with CAMB.

The limits for "agrees" were written down before the fits and are listed in the [README](../README.md).

## 3. How well the models fit

| Model | extra parameters | DESI + CMB | DESI + CMB, no lensing | + Pantheon+ | + Union3 | + DES-SN5YR | + DES-Dovekie |
|---|---|---|---|---|---|---|---|
| CPL | 2 | −12.2 (3.1σ) [−12.5] | −9.5 (2.6σ) [−9.7] | −10.7 (2.8σ) [−10.7] | −17.4 (3.8σ) [−17.4] | −21.1 (4.2σ) [−21.0] | −14.1 (3.3σ) |
| BA | 2 | −12.3 (3.1σ) | −9.7 (2.7σ) | −10.8 (2.8σ) | −17.3 (3.8σ) [−17.3] | −20.7 (4.2σ) | −13.8 (3.3σ) |
| EXP | 2 | −12.1 (3.0σ) | −9.4 (2.6σ) | −11.3 (2.9σ) | −17.6 (3.8σ) [−17.5] | −21.3 (4.2σ) | −14.4 (3.4σ) |
| LOG | 2 | −12.0 (3.0σ) | −9.3 (2.6σ) | −11.7 (3.0σ) | −17.7 (3.8σ) [−17.6] | −21.5 (4.2σ) | −14.5 (3.4σ) |
| JBP | 2 | −7.4 (2.2σ) | −5.9 (1.9σ) | −6.7 (2.1σ) | −13.6 (3.3σ) [−13.6] | −17.8 (3.8σ) | −11.1 (2.9σ) |
| mirage | 1 | −9.5 (3.1σ) | −6.9 (2.6σ) | −10.6 (3.3σ) [−10.5] | −16.1 (4.0σ) [−16.2] | −20.8 (4.6σ) [−20.7] | −14.0 (3.7σ) |
| thawing, algebraic | 2 | 0.0 (0.0σ) | −0.2 (0.1σ) | −2.9 (1.2σ) [−2.9] | −6.7 (2.1σ) [−6.9] | −13.2 (3.2σ) [−13.2] | −6.4 (2.0σ) |
| thawing, calibrated | 1 | −0.3 (0.5σ) | 0.0 (0.1σ) | −1.7 (1.3σ) [−1.6] | −2.5 (1.6σ) [−2.5] | −7.3 (2.7σ) [−7.1] | −2.8 (1.7σ) |
| constant w | 1 | −2.4 (1.6σ) | −1.2 (1.1σ) | 0.0 (0.2σ) | 0.0 (0.0σ) | −1.8 (1.3σ) | −0.3 (0.5σ) |
| emergent | 1 | −2.6 (1.6σ) | −1.3 (1.2σ) | 0.0 (0.1σ) [−0.05] | 0.0 (0.1σ) [−0.1] | −2.0 (1.4σ) [−1.5] | −0.3 (0.5σ) |

Table: Δχ² of the best fit against ΛCDM, with the significance by Wilks' rule. Square brackets: the value in DESI's papers, where they give one.

![Best fits](figures/fig_forms_dchi2.png)

Figure: the same values as −Δχ², so a longer line means a better fit.

The data cannot tell CPL, BA, EXP and LOG apart. Their Δχ² differ by at most 1.0 in any column, although the four formulas give w different shapes in the early universe. JBP is 3.0 to 4.8 behind CPL. Its w turns back at redshift 1 and returns to its value of today in the early universe.

Mirage has one parameter less than CPL and gives up little for it: at most 1.3 in Δχ² with supernovae and 2.7 without. Its significance is therefore the same as CPL's without supernovae and higher with them, up to 4.6σ with DES-SN5YR.

Models without a w below −1 in the past fit less well. The best of them, algebraic thawing, reaches −13.2 with DES-SN5YR, −6.7 with Union3, −6.4 with DES-Dovekie and −2.9 with Pantheon+. For DESI + CMB without supernovae its best fit is ΛCDM itself; a scan over 70 pairs of w0 and p (`99_forms_extra.py`) found nothing better. A constant w gains 2.4 at most and emergent dark energy 2.6, both for DESI + CMB and both with a w below −1 at all times.

## 4. Bayes factors

| Model | extra parameters | DESI + CMB | DESI + CMB, no lensing | + Pantheon+ | + Union3 | + DES-SN5YR | + DES-Dovekie |
|---|---|---|---|---|---|---|---|
| CPL | 2 | +1.04 | −0.10 | −1.28 | +2.64 | +3.94 | +0.39 |
| BA | 2 | +0.34 | −0.78 | −1.91 | +1.82 | +3.04 | −0.49 |
| EXP | 2 | +0.66 | −0.49 | −1.25 | +2.45 | +3.78 | +0.24 |
| LOG | 2 | +0.49 | −0.67 | −1.15 | +2.42 | +3.79 | +0.26 |
| JBP | 2 | −1.56 | −2.15 | −2.41 | +1.33 | +3.15 | −0.21 |
| mirage | 1 | +1.78 | +0.66 | +1.74 | +4.82 | +6.85 | +3.46 |
| thawing, algebraic | 2 | −0.78 | −0.59 | −0.66 | +1.91 | +4.35 | +0.99 |
| thawing, calibrated | 1 | −2.82 | −2.89 | −2.86 | −2.07 | −0.02 | −2.35 |
| constant w | 1 | −2.69 | −3.19 | −4.23 | −4.07 | −3.35 | −4.16 |
| emergent | 1 | −1.86 | −2.39 | −3.42 | −3.24 | −2.38 | −3.33 |

Table: ln B against ΛCDM. Positive values favour the model.

The order changes when parameters have to be paid for. Mirage leads in every column. With Pantheon+, and for DESI + CMB without the lensing data, it is the only model with a positive ln B. Its odds against ΛCDM are about 6 to 1 for DESI + CMB and with Pantheon+, 120 to 1 with Union3, 950 to 1 with DES-SN5YR and 30 to 1 with the recalibrated DES-Dovekie. The CMB fixes the distance to the place it comes from very precisely, and mirage is the line in the plane of w0 and wa on which that distance hardly changes (arXiv 2503.14743), so its one parameter moves in the direction the CMB leaves open.

These odds need caution. The idea of mirage is from 2007, before any of these data. But DESI took it up, together with thawing and emergent dark energy, because earlier data had pointed to models of this kind (arXiv 2405.13588, section 1). A model that is picked after a look at similar data starts with an advantage, and ln B does not count it.

The four models that fit equally well have similar Bayes factors, within 0.9 in every column. Much of the rest comes from the priors. The same range of wa allows a larger change of w in BA than in CPL: at redshift 1, w is w0 + wa in BA and w0 + wa/2 in CPL. If the priors are matched, so that w today and w at redshift 1 have the same uniform prior in all models, the four agree within 0.5, and JBP stays 1.3 to 2.0 behind CPL:

| Model | extra parameters | DESI + CMB | DESI + CMB, no lensing | + Pantheon+ | + Union3 | + DES-SN5YR | + DES-Dovekie |
|---|---|---|---|---|---|---|---|
| CPL | 2 | +1.04 | −0.10 | −1.28 | +2.64 | +3.94 | +0.39 |
| BA | 2 | +1.02 | −0.10 | −1.22 | +2.52 | +3.74 | +0.20 |
| EXP | 2 | +0.90 | −0.24 | −0.99 | +2.71 | +4.04 | +0.50 |
| LOG | 2 | +0.80 | −0.36 | −0.82 | +2.75 | +4.11 | +0.59 |
| JBP | 2 | −0.91 | −1.56 | −3.10 | +0.93 | +2.48 | −0.90 |

Table: ln B with matched priors. JBP is taken from the run with wa from −6 to 6.

Algebraic thawing fits clearly worse than CPL, yet with supernovae its ln B is between 0.7 below and 0.6 above CPL's. CPL's two parameters allow many histories that the data exclude, and it pays for all of them; algebraic thawing allows fewer. Without supernovae CPL is ahead, by 1.8 for DESI + CMB. Mirage is ahead of algebraic thawing everywhere, by 1.2 to 2.9. So ln B does not settle whether w was ever below −1: with supernovae algebraic thawing holds its own against CPL, but it loses against mirage.

The comparison also leans on the priors. DESI lets w0 run from −1 to 1 in algebraic thawing; spreading the same prior over CPL's range, −3 to 1, would lower its ln B by ln 2 = 0.7. DESI's companion paper compares the models with ΔDIC instead, which counts parameters but not the width of their priors. By that measure algebraic thawing is 6 to 9 behind CPL with the three supernova samples of that paper, in DESI's fits and in ours. That paper calls models without a crossing of −1 disfavoured, but not ruled out.

A constant w and emergent dark energy are disfavoured in every combination, with ln B between −4.2 and −1.9. Their one parameter improves Δχ² by 2.6 at most. Calibrated thawing lies between −2.9 and 0.0.

## 5. What the models say about w

![w of z](figures/fig_forms_w.png)

Figure: w(z) in the ten models for DESI + CMB with Union3 (blue) and with DES-Dovekie (orange), median and 68% band. The dashed line is ΛCDM.

Where the data are precise, CPL, BA, EXP and LOG draw the same curve. With Union3 their medians of w lie between −0.87 and −0.88 at redshift 0.25, between −1.01 and −1.03 at 0.5 and between −1.21 and −1.23 at 1. They part where the data say less: from −0.67 to −0.72 today and from −1.33 to −1.50 at redshift 2.

In these four and in JBP nearly the whole posterior crosses −1:

| Model | DESI + CMB | DESI + CMB, no lensing | + Pantheon+ | + Union3 | + DES-SN5YR | + DES-Dovekie |
|---|---|---|---|---|---|---|
| CPL | 99.8%, z = 0.50 (0.44 to 0.56) | 99.7%, z = 0.50 (0.44 to 0.57) | 99.9%, z = 0.36 (0.29 to 0.45) [0.36] | 100.0%, z = 0.44 (0.38 to 0.51) [0.44] | 100.0%, z = 0.41 (0.35 to 0.48) | 100.0%, z = 0.36 (0.31 to 0.44) [0.36] |
| BA | 99.8%, z = 0.50 (0.45 to 0.55) | 99.6%, z = 0.51 (0.46 to 0.56) | 99.8%, z = 0.38 (0.31 to 0.45) [0.38] | 100.0%, z = 0.45 (0.40 to 0.51) [0.46] | 100.0%, z = 0.42 (0.37 to 0.48) | 99.9%, z = 0.38 (0.33 to 0.45) [0.38] |
| EXP | 99.7%, z = 0.52 (0.45 to 0.58) | 99.5%, z = 0.52 (0.45 to 0.59) | 99.8%, z = 0.38 (0.31 to 0.47) [0.38] | 100.0%, z = 0.47 (0.41 to 0.54) [0.47] | 100.0%, z = 0.43 (0.37 to 0.51) | 100.0%, z = 0.39 (0.33 to 0.46) [0.39] |
| LOG | 99.7%, z = 0.53 (0.46 to 0.59) | 99.5%, z = 0.53 (0.46 to 0.60) | 99.9%, z = 0.40 (0.32 to 0.49) [0.39] | 100.0%, z = 0.48 (0.42 to 0.56) [0.48] | 100.0%, z = 0.45 (0.38 to 0.53) | 100.0%, z = 0.40 (0.33 to 0.48) [0.40] |
| JBP | 93.8%, z = 0.33 (0.25 to 0.40) | 93.6%, z = 0.35 (0.27 to 0.43) | 97.9%, z = 0.27 (0.21 to 0.33) | 99.8%, z = 0.33 (0.29 to 0.39) | 99.8%, z = 0.31 (0.27 to 0.36) | 99.6%, z = 0.28 (0.24 to 0.33) |
| JBP, wa from −6 to 6 | 98.6%, z = 0.36 (0.32 to 0.40) | 98.3%, z = 0.37 (0.33 to 0.42) | 97.8%, z = 0.27 (0.21 to 0.34) [0.27] | 99.9%, z = 0.33 (0.29 to 0.38) [0.33] | 99.7%, z = 0.31 (0.27 to 0.36) | 99.6%, z = 0.28 (0.24 to 0.33) [0.28] |

Table: share of the posterior in which w rises through −1 at a redshift below 3, and the median of that redshift with its 68% interval. Square brackets: the median of arXiv 2609.10567.

This is not a measurement of a crossing. Each of these models is a smooth curve with two parameters, and such a curve has to pass −1 if it lies above −1 today and below it earlier. DESI's companion paper also warns that the crossing may come from the formula (arXiv 2503.14743, section VI.E). Mirage has the crossing built in: its formula puts it at redshift 0.38, close to where the free models find theirs when supernovae are included.

Algebraic thawing cannot cross. Its median stays within 0.03 of −1 until redshift 0.25 and then rises steeply, to −0.28 today with Union3 (68%: −0.63 to +0.16) and −0.64 with DES-Dovekie (−0.82 to −0.43).

A constant w agrees with −1 within 1.5σ in every combination.

| Model | parameter | DESI + CMB | DESI + CMB, no lensing | + Pantheon+ | + Union3 | + DES-SN5YR | + DES-Dovekie |
|---|---|---|---|---|---|---|---|
| CPL | w0 | −0.42 (+0.22 −0.21) | −0.44 ± 0.22 | −0.838 (+0.054 −0.055) | −0.667 ± 0.088 | −0.752 ± 0.056 | −0.805 ± 0.056 |
| CPL | wa | −1.74 (+0.60 −0.62) | −1.69 (+0.62 −0.64) | −0.62 (+0.22 −0.19) | −1.09 (+0.31 −0.27) | −0.86 (+0.23 −0.21) | −0.73 (+0.23 −0.20) |
| BA | w0 | −0.49 (+0.18 −0.20) | −0.51 (+0.18 −0.20) | −0.861 ± 0.047 | −0.718 (+0.075 −0.074) | −0.790 ± 0.048 | −0.838 ± 0.047 |
| BA | wa | −0.84 (+0.32 −0.27) | −0.81 (+0.33 −0.27) | −0.306 (+0.105 −0.093) | −0.516 (+0.143 −0.128) | −0.414 (+0.111 −0.099) | −0.351 (+0.109 −0.098) |
| EXP | w0 | −0.50 (+0.18 −0.21) | −0.52 (+0.18 −0.22) | −0.851 ± 0.050 | −0.702 ± 0.079 | −0.775 ± 0.052 | −0.825 ± 0.050 |
| EXP | wa | −1.23 (+0.52 −0.39) | −1.18 (+0.53 −0.40) | −0.47 (+0.16 −0.14) | −0.80 (+0.23 −0.20) | −0.64 (+0.18 −0.15) | −0.54 (+0.17 −0.15) |
| LOG | w0 | −0.55 (+0.16 −0.20) | −0.56 (+0.17 −0.21) | −0.855 ± 0.048 | −0.715 ± 0.077 | −0.784 ± 0.050 | −0.832 (+0.049 −0.048) |
| LOG | wa | −1.07 (+0.47 −0.34) | −1.03 (+0.49 −0.35) | −0.436 (+0.153 −0.132) | −0.73 (+0.22 −0.18) | −0.59 (+0.17 −0.14) | −0.50 (+0.16 −0.14) |
| JBP | w0 | −0.65 (+0.23 −0.08) | −0.64 (+0.24 −0.08) | −0.805 ± 0.077 | −0.582 (+0.122 −0.068) | −0.660 (+0.081 −0.080) | −0.728 (+0.083 −0.082) |
| JBP | wa | −1.93 (+0.24 −1.07) | −1.89 (+0.25 −1.11) | −1.17 ± 0.46 | −2.23 (+0.20 −0.77) | −1.90 (+0.48 −0.49) | −1.60 (+0.49 −0.50) |
| mirage | w0 | −0.720 (+0.090 −0.125) | −0.739 (+0.094 −0.132) | −0.837 ± 0.053 | −0.709 (+0.078 −0.088) | −0.756 ± 0.057 | −0.807 ± 0.055 |
| thawing, algebraic | w0 | −0.24 (+0.25 −0.76) | −0.19 (+0.28 −0.81) | −0.764 (+0.085 −0.193) | −0.24 (+0.30 −0.47) | −0.44 (+0.20 −0.25) | −0.62 (+0.15 −0.24) |
| thawing, algebraic | p | not constrained | not constrained | not constrained | not constrained | not constrained | not constrained |
| thawing, calibrated | w0 | −1.040 ± 0.086 | −1.015 (+0.088 −0.087) | −0.950 ± 0.037 | −0.915 ± 0.052 | −0.902 ± 0.036 | −0.941 ± 0.034 |
| constant w | w0 | −1.055 ± 0.036 | −1.041 (+0.039 −0.035) | −0.995 ± 0.022 | −0.997 ± 0.027 | −0.971 ± 0.021 | −0.988 ± 0.021 |
| emergent | Δ | 0.38 ± 0.24 | 0.28 ± 0.26 | −0.04 ± 0.16 | −0.03 ± 0.20 | −0.24 ± 0.16 | −0.10 ± 0.15 |

Table: means and 68% intervals of the dark energy parameters.

JBP runs into the end of DESI's prior at wa = −3 with Union3 and in the two combinations without supernovae. With the prior opened to −6, wa is −2.54 ± 0.71 with Union3 and −3.7 (+0.7 −1.7) for DESI + CMB. In algebraic thawing the data do not limit p, which piles up toward the end of its prior at 30. DESI's companion paper found the same. With p that large, w leaves −1 so late that BAO and CMB hardly notice, and so the w0 of this model in the two combinations without supernovae (−0.24 and −0.19) is no sign of thawing: the best fit for DESI + CMB is ΛCDM.

## 6. One set of networks for ten models

In the main project the networks took w0 and wa as inputs. That ties them to one formula, because w0 = −0.7 and wa = −1 describe different universes in CPL and in JBP. The CMB does not see the formula. It sees how much dark energy there was at each time and how that changed. So the new networks take the six ordinary CMB parameters and a description of this history that every model has: the ratio of dark energy to matter and the quantity Ω_DE (1 + w), both as functions of time. Principal components compress the two curves to 14 numbers, and two more give the small shares of dark energy at redshifts 1096 and 89.

Four networks were trained on 7253 CAMB spectra of all models together: the 2000 of the main project, 500 new ones for the corner of the CPL plane where mirage goes, and about 800 for each of the other six kinds of w(a). Constant w, mirage and calibrated thawing lie inside CPL's plane and need no spectra of their own.

| Model | test spectra | largest error per multipole, 99% of the spectra | χ² error, 99% of the reachable spectra | the same, trained without this model |
|---|---|---|---|---|
| CPL, constant w, mirage, calibrated thawing | 360 | 0.0112 | 0.0002 | — |
| BA | 100 | 0.0042 | 0.0002 | 0.02 |
| EXP | 100 | 0.0520 | 0.0002 | 0.0002 |
| LOG | 100 | 0.0041 | 0.0002 | 0.001 |
| JBP | 95 | 0.0094 | 0.0005 | 15,000 |
| thawing, algebraic | 100 | 0.0039 | 0.0006 | 1,600 |
| emergent | 100 | 0.0015 | 0.0001 | 0.00009 |

Table: the networks on test spectra they had not seen. Third column: error in units of the experimental error at that multipole, limit 0.1. Fourth column: χ² between the networks' and CAMB's spectra, limit 0.1, for test points a posterior can reach (H0 between 57 and 73, and dark energy parameters within 3.5σ of a first fit to simpler data; for CPL the region of the main project and the mirage line). Last column: the same for a network that never saw the model.

![Networks](figures/fig_forms_networks.png)

Figure: left, the χ² of the table. Right, how far ln L from the networks scatters around ln L from CAMB over 200 samples of each posterior; one dot is one data combination.

How far does this description carry? We trained six more networks, each without one of the models, and tested each on the model it had not seen (last column). Emergent dark energy, EXP, LOG and BA came out within the limit, with errors of at most 0.02 in χ². The other two failed. For algebraic thawing the typical error is 16 and the largest more than 1000; for JBP half of the test points are still good to 0.005, but the worst are off by more than 10,000. Both do something that no other model does: w returns to its value of today in the early universe in JBP, and it stays at −1 until late in algebraic thawing. So one set of networks can learn all ten models at once, but it cannot be trusted with a kind of history it was never shown. A new model needs training spectra of its own.

## 7. Against published results

DESI's papers give 21 values of Δχ² for these models with DESI's CMB data. They stand in brackets in the table of section 3. Twenty of them agree with ours within the limit of 0.3. The largest difference among these, 0.29 for CPL with DESI + CMB, is explained in the [main report](../../report/REPORT.md). The exception is emergent dark energy with DES-SN5YR, −1.5 in DESI's paper and −2.0 here (section 8). ΔDIC, the second measure of DESI's companion paper, agrees within 0.5 for all 15 values it gives; we had set no limit for it.

Wang, Wang and Zhang (arXiv 2609.10567) fitted six of the models to the same data. Their means and standard deviations, with ours:

| Data | Model | w0, published | w0, ours | wa, published | wa, ours | Ωm, published | Ωm, ours |
|---|---|---|---|---|---|---|---|
| DESI + CMB + Pantheon+ | constant w | −0.994 ± 0.023 | −0.995 ± 0.022 | — | — | 0.3046 ± 0.0051 | 0.3047 ± 0.0051 |
| DESI + CMB + Pantheon+ | CPL | −0.838 ± 0.054 | −0.838 ± 0.055 | −0.619 ± 0.202 | −0.618 ± 0.206 | 0.3113 ± 0.0056 | 0.3113 ± 0.0057 |
| DESI + CMB + Pantheon+ | BA | −0.860 ± 0.047 | −0.861 ± 0.047 | −0.307 ± 0.099 | −0.306 ± 0.100 | 0.3111 ± 0.0056 | 0.3112 ± 0.0057 |
| DESI + CMB + Pantheon+ | EXP | −0.850 ± 0.050 | −0.851 ± 0.050 | −0.472 ± 0.156 | −0.471 ± 0.155 | 0.3115 ± 0.0057 | 0.3114 ± 0.0057 |
| DESI + CMB + Pantheon+ | LOG | −0.854 ± 0.050 | −0.855 ± 0.048 | −0.441 ± 0.149 | −0.436 ± 0.144 | 0.3115 ± 0.0058 | 0.3115 ± 0.0057 |
| DESI + CMB + Pantheon+ | JBP, wa from −6 to 6 | −0.807 ± 0.079 | −0.805 ± 0.078 | −1.164 ± 0.467 | −1.178 ± 0.465 | 0.3101 ± 0.0057 | 0.3101 ± 0.0057 |
| DESI + CMB + Union3 | constant w | −0.997 ± 0.027 | −0.997 ± 0.027 | — | — | 0.3043 ± 0.0060 | 0.3042 ± 0.0059 |
| DESI + CMB + Union3 | CPL | −0.666 ± 0.088 | −0.667 ± 0.088 | −1.088 ± 0.289 | −1.088 ± 0.293 | 0.3274 ± 0.0086 | 0.3274 ± 0.0087 |
| DESI + CMB + Union3 | BA | −0.720 ± 0.073 | −0.718 ± 0.075 | −0.512 ± 0.133 | −0.516 ± 0.136 | 0.3262 ± 0.0083 | 0.3263 ± 0.0085 |
| DESI + CMB + Union3 | EXP | −0.702 ± 0.080 | −0.702 ± 0.080 | −0.794 ± 0.216 | −0.796 ± 0.218 | 0.3266 ± 0.0085 | 0.3265 ± 0.0085 |
| DESI + CMB + Union3 | LOG | −0.716 ± 0.078 | −0.715 ± 0.077 | −0.725 ± 0.206 | −0.726 ± 0.203 | 0.3260 ± 0.0085 | 0.3261 ± 0.0084 |
| DESI + CMB + Union3 | JBP, wa from −6 to 6 | −0.528 ± 0.131 | −0.526 ± 0.133 | −2.525 ± 0.696 | −2.538 ± 0.707 | 0.3284 ± 0.0093 | 0.3285 ± 0.0094 |
| DESI + CMB + DES-Dovekie | constant w | −0.988 ± 0.021 | −0.988 ± 0.021 | — | — | 0.3061 ± 0.0048 | 0.3061 ± 0.0048 |
| DESI + CMB + DES-Dovekie | CPL | −0.804 ± 0.056 | −0.805 ± 0.056 | −0.735 ± 0.220 | −0.732 ± 0.219 | 0.3135 ± 0.0054 | 0.3134 ± 0.0054 |
| DESI + CMB + DES-Dovekie | BA | −0.838 ± 0.047 | −0.838 ± 0.047 | −0.351 ± 0.104 | −0.351 ± 0.105 | 0.3129 ± 0.0053 | 0.3129 ± 0.0053 |
| DESI + CMB + DES-Dovekie | EXP | −0.825 ± 0.051 | −0.825 ± 0.050 | −0.544 ± 0.168 | −0.545 ± 0.164 | 0.3132 ± 0.0054 | 0.3131 ± 0.0053 |
| DESI + CMB + DES-Dovekie | LOG | −0.832 ± 0.049 | −0.832 ± 0.049 | −0.502 ± 0.154 | −0.500 ± 0.153 | 0.3131 ± 0.0053 | 0.3131 ± 0.0053 |
| DESI + CMB + DES-Dovekie | JBP, wa from −6 to 6 | −0.725 ± 0.084 | −0.727 ± 0.083 | −1.621 ± 0.506 | −1.603 ± 0.500 | 0.3140 ± 0.0055 | 0.3138 ± 0.0055 |

Together with H0, which the table leaves out, these are 69 parameters. The largest difference between two means is 0.04 standard deviations (limit 0.1), and the standard deviations agree within 4% (limit 10%).

Their best fits are less deep than ours and DESI's:

| Model | + Pantheon+ | + Union3 | + DES-SN5YR | + DES-Dovekie |
|---|---|---|---|---|
| CPL | −10.7 [−10.5] | −17.4 [−16.1] | −21.1 [−20.7] | −14.1 [−13.0] |
| BA | −10.8 [−10.4] | −17.3 [−16.2] | −20.7 [−20.5] | −13.8 [−12.7] |
| EXP | −11.3 [−11.0] | −17.6 [−16.5] | −21.3 [−21.0] | −14.4 [−13.4] |
| LOG | −11.7 [−11.4] | −17.7 [−16.6] | −21.5 [−20.8] | −14.5 [−13.4] |
| JBP, wa from −6 to 6 | −6.7 [−6.7] | −13.6 [−12.8] | −17.8 [−17.7] | −11.1 [−9.8] |

Table: Δχ² of our best fits, in brackets those of arXiv 2609.10567. We set no limit here, because we found these values after the limits had been fixed.

Ours are lower in all 20 cases, by 0.04 to 1.4. The difference is probably in their search for the minimum: their best fits for a constant w with Pantheon+ and Union3 are 0.3 and 0.4 worse than those for ΛCDM, although ΛCDM is a special case of a constant w.

Published Bayes factors are rarer. DESI's companion paper has three for CPL, computed with nested sampling and with H0 as a free parameter:

| Data | DESI's ln B | ours | ours, uniform prior on H0 as DESI | difference | limit |
|---|---|---|---|---|---|
| DESI + CMB + Pantheon+ | −0.66 ± 0.44 | −1.28 | −1.26 | −0.60 | 0.74, within |
| DESI + CMB + Union3 | +3.03 ± 0.44 | +2.64 | +2.62 | −0.41 | 0.74, within |
| DESI + CMB + DES-SN5YR | +4.88 ± 0.44 | +3.94 | +3.95 | −0.93 | 0.74, missed |

DES-SN5YR misses the limit of 0.3 plus DESI's error. The [main report](../../report/REPORT.md) discusses it. It is not sampling noise on our side: our two samplers agree within 0.02 in ln Z for all ten models with Union3.

For mirage, DESI's companion paper on its first-year data (arXiv 2405.13588) has ln B = 2.8, 4.2 and 6.4 with Pantheon+, Union3 and DES-SN5YR. With the second release we find 1.7, 4.8 and 6.9. For thawing, an analysis with another formula and other CMB data (arXiv 2512.20832) has −0.7 for DESI + CMB and +0.5, +1.7, +5.0 and +1.5 with Pantheon+, Union3, DES-SN5YR and DES-Dovekie, each ± 0.4, where our algebraic thawing has −0.8, −0.7, +1.9, +4.3 and +1.0. In a short search we found no Bayes factors for the other models that use DESI's second release with DESI's CMB data and priors.

## 8. Misses, problems and repairs

Two of the comparisons with published numbers miss their limits.

Emergent dark energy with DES-SN5YR has Δχ² = −1.5 in DESI's paper and −2.0 here; the limit is 0.3. Ours is the better fit of the two. We computed w(z) and the density of this model again from DESI's formula with a separate short program (`99_forms_extra.py`), which agreed to five digits, and the point was scored with the published likelihood code. The cause is open. DESI's search may have stopped early, as it had in one case of the main project, 0.27 above the minimum. Or their code treats this model slightly differently: in this combination of data a change of w by 0.01 between the early universe and today already moves Δχ² by 0.5.

ln B of CPL with DES-SN5YR is 0.93 below DESI's 4.88, where the limit is 0.74. This is the miss of the main project, met again here (section 7).

The search for the best fit failed twice, both times for JBP without the lensing data. With DESI's prior the best fit lies on the edge, at wa = −3, and the search did not keep it there. With the wider prior it lies in a narrow curved valley in w0 and wa, and a step came out much too long. Both times CAMB stopped with an error, so no wrong number was written. The search now holds a parameter that ends on its limit and takes its step sizes from the posterior, and all 66 best fits were run again with the repaired code. None of the others moved by more than 0.04 in Δχ².

The first training was stopped by its own test. A few EXP and JBP spectra with up to a quarter as much dark energy as matter at redshift 1100 dominated the error, and the four networks disagreed wildly (validation χ² between 0.007 and 42). No posterior goes near such universes, so the networks' region now ends where dark energy reaches 3% of matter at that time. This was decided and written down before any of the new models was fitted to the full CMB.

In a small part of LOG's region no value of H0 gives the measured angle of the sound horizon. Our first version returned a wrong H0 there instead of none. A check against CAMB showed it, and such points are now excluded, as CAMB does.

## 9. Limits of this work

- Ten models are still a choice. All of them change smoothly with time; a sudden change or an oscillation is not covered.
- The best of ten models will look better by chance than one model picked in advance. The models resemble each other, which limits the effect, but we have not measured it. The highest significance in the table should not be quoted on its own.
- For algebraic thawing σ is only nominal: at w0 = −1 its second parameter has no effect, and then the conditions of Wilks' rule do not hold.
- ln B depends on the priors. We used DESI's, normalised over the whole range given in the README, with zero likelihood where a condition such as w0 + wa < 0 fails. Normalising over the allowed part instead would raise ln B by 0.52 for mirage, 0.29 for constant w, 0.25 for CPL, BA, EXP, LOG and JBP, and 0.07 for calibrated thawing.
- DESI's code stops the exponential in EXP at third order; ours is complete.
- The measurements are taken as given. An error in the supernova calibration, for example, would pass through every model alike.

## 10. All checks

547 of 548 pass. The comparison of ln B with DESI's three values is not in this table but in section 7.

| Check | number | worst value | limit | misses |
|---|---|---|---|---|
| networks, largest error per multipole at 99% of the test spectra (in experimental errors) | 7 | 0.052 (exp) | 0.1 | 0 |
| networks, chi2 against CAMB's spectra at 99% of the reachable test points | 7 | 0.0006 (thawalg) | 0.1 | 0 |
| networks against CAMB: shift of a dark energy parameter (sigma) | 108 | 0.0015 (thawalg, + DES-SN5YR: p) | 0.1 | 0 |
| networks against CAMB: ln B | 66 | 0.0031 (log, + DES-SN5YR) | 0.05 | 0 |
| weight at the edge of the CMB parameters' box | 66 | 0.00033 (thawcal, + Union3) | 0.001 | 0 |
| weight at the edge of the networks' region | 66 | 3e-05 (jbpwide, DESI + CMB) | 0.001 | 0 |
| delta chi2_MAP against DESI | 21 | 0.49 (emergent, + DES-SN5YR) | 0.3 | 1 |
| mean against arXiv 2609.10567 (its standard deviations) | 69 | 0.036 (wcdm, + Pantheon+: w0) | 0.1 | 0 |
| standard deviation against arXiv 2609.10567 (relative) | 69 | 0.035 (log, + Pantheon+: wa) | 0.1 | 0 |
| two samplers, ln Z | 10 | 0.017 (mirage, + Union3) | 0.05 | 0 |
| cpl through the new networks against stage 3: means (sigma) | 24 | 0.0058 (+ Union3: wa) | 0.02 | 0 |
| cpl through the new networks against stage 3: ln B | 6 | 0.0023 (no lensing) | 0.05 | 0 |
| ln Z against the wider form that contains this one | 29 | 0.03 (LCDM in wcdm, + DES-SN5YR) | 0.1 | 0 |

Table: the models have their names from the code here, which the [README](../README.md) explains. Stage 3 is the full-CMB part of the main project.

### Sources

- DESI's companion paper on other models of dark energy: [arXiv 2503.14743](https://arxiv.org/abs/2503.14743), and the one on the first-year data: [arXiv 2405.13588](https://arxiv.org/abs/2405.13588). DESI's main paper: [arXiv 2503.14738](https://arxiv.org/abs/2503.14738).
- Independent analysis of the same data with CPL, BA, EXP, LOG, JBP and constant w: Wang, Wang and Zhang, [arXiv 2609.10567](https://arxiv.org/abs/2609.10567).
- Origin of mirage: Linder 2007, [arXiv 0708.0024](https://arxiv.org/abs/0708.0024). Algebraic thawing: Linder 2008, [arXiv 0704.2064](https://arxiv.org/abs/0704.2064), and 2015, [arXiv 1501.01634](https://arxiv.org/abs/1501.01634). Emergent dark energy: Li and Shafieloo, [arXiv 1906.08275](https://arxiv.org/abs/1906.08275) and [arXiv 2001.05103](https://arxiv.org/abs/2001.05103).
- Bayes factors for some of these or similar models with other CMB data or other priors: [arXiv 2509.17124](https://arxiv.org/abs/2509.17124), [arXiv 2512.20832](https://arxiv.org/abs/2512.20832), [arXiv 2612.16569](https://arxiv.org/abs/2612.16569).
- The data and codes are those of the main report. Everything here ran on a laptop in one night.
