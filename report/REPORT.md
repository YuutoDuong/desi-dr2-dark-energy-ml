# Does dark energy change with time? DESI DR2 recreated and tested with neural networks

Report of 15 December 2026. A study project, not a paper and not peer reviewed. The code that produced every number is in this repository, and the [README](../README.md) is a guide through it.

## 1. The result

In 2025 the DESI collaboration reported (arXiv 2503.14738) that dark energy that changes with time, "evolving dark energy", fits its data better than the constant dark energy of the standard model, ΛCDM. The significance runs from 1.7σ to 4.2σ, depending on which other data are added. We recreated this analysis from the public data and then asked neural networks the same question. The networks were trained only on our own simulations.

**The networks give DESI's answer.** For the ten data combinations of the paper that we recreated, their means of w0 and wa lie within 0.04σ of DESI's, with 68% intervals equally wide within 6%; for Ωm it is 0.07σ and 9%. (For DESI alone the paper gives only an upper limit for wa, −1.34; the networks give −1.35.) Where networks replace the code that computes the CMB, no parameter moves by more than 0.004σ when that code is put back. Our exact recreation gives all ten significances, 1.7σ to 4.2σ, within 0.1σ, and for the five with the full CMB data the networks alone do so too.

**The answer is less clear than 4.2σ sounds.**

- The 4.2σ needs one supernova sample, DES-SN5YR. The DES team has since recalibrated it. With the new version we get 3.3σ, and the odds for evolving dark energy fall from about 50 to 1 to about 1.5 to 1.
- With DESI, the CMB and one of the other two supernova samples, the odds are about 4 to 1 for ΛCDM (Pantheon+) or 14 to 1 for evolving dark energy (Union3).
- Without any supernovae, DESI + CMB gives 3.1σ and odds of only 3 to 1. Without the CMB lensing data, even those odds are gone.

**Two results go beyond the DESI paper.** The recalibrated DES supernovae came out after it. Combining them with DESI and DESI's CMB data we find w0 = −0.805 ± 0.056, wa = −0.73 (+0.23 −0.20) and 3.3σ. The DES team, with a different set of CMB data, finds −0.803 ± 0.054, −0.72 ± 0.21 and 3.2σ (arXiv 2511.07517), and an independent analysis of the same data as ours finds −0.804 ± 0.056 and −0.735 ± 0.220 (arXiv 2609.10567), so all three agree. The published Bayes factors (Ong, Yallup and Handley) use older CMB data than DESI. With their data we recover their values; with DESI's data the result for DESI + CMB changes sign, from ln B = −0.6 to +1.0. A short search turned up no published value for that case.

| Data | w0, DESI | w0, networks | wa, DESI | wa, networks | significance, DESI | significance, ours | ln B, networks |
|---|---|---|---|---|---|---|---|
| DESI | −0.48 (+0.35 −0.17) | −0.47 (+0.35 −0.17) | below −1.34 | below −1.35 | 1.7σ | 1.7σ | −1.63 |
| DESI + CMB prior | −0.43 ± 0.22 | −0.43 ± 0.22 | −1.72 ± 0.64 | −1.71 (+0.65 −0.66) | 2.4σ | 2.4σ | −0.63 |
| DESI + Pantheon+ | −0.888 (+0.055 −0.064) | −0.887 (+0.054 −0.065) | −0.17 ± 0.46 | −0.17 (+0.49 −0.48) | 1.7σ | 1.7σ | −2.78 |
| DESI + Union3 | −0.70 ± 0.11 | −0.70 (+0.10 −0.12) | −0.99 ± 0.57 | −0.97 (+0.58 −0.59) | 2.7σ | 2.7σ | +0.23 |
| DESI + DES-SN5YR | −0.781 (+0.067 −0.076) | −0.779 (+0.066 −0.075) | −0.72 ± 0.47 | −0.71 ± 0.48 | 3.3σ | 3.3σ | +1.52 |
| DESI + DES-Dovekie | — | −0.846 (+0.063 −0.076) | — | −0.48 (+0.48 −0.53) | — | 2.2σ | −1.66 |
| DESI + CMB | −0.42 ± 0.21 | −0.42 (+0.22 −0.21) | −1.75 ± 0.58 | −1.74 (+0.60 −0.63) | 3.1σ | 3.1σ | +1.04 |
| DESI + CMB, no lensing | −0.43 ± 0.21 | −0.44 ± 0.22 | −1.70 ± 0.60 | −1.68 (+0.62 −0.64) | 2.7σ | 2.6σ | −0.10 |
| DESI + CMB + Pantheon+ | −0.838 ± 0.055 | −0.838 ± 0.054 | −0.62 (+0.22 −0.19) | −0.62 (+0.22 −0.19) | 2.8σ | 2.8σ | −1.28 |
| DESI + CMB + Union3 | −0.667 ± 0.088 | −0.667 ± 0.088 | −1.09 (+0.31 −0.27) | −1.09 (+0.31 −0.27) | 3.8σ | 3.8σ | +2.64 |
| DESI + CMB + DES-SN5YR | −0.752 ± 0.057 | −0.752 ± 0.057 | −0.86 (+0.23 −0.20) | −0.86 (+0.23 −0.21) | 4.2σ | 4.2σ | +3.94 |
| DESI + CMB + DES-Dovekie | — | −0.805 (+0.056 −0.055) | — | −0.73 (+0.23 −0.20) | — | 3.3σ | +0.39 |

Table: w0 and wa are means with 68% intervals; for DESI alone wa has only an upper limit (68%), as in the paper. "Networks" are the posterior and evidence networks in the first six rows and the spectrum networks in the others. Significances are from Δχ² of the exact calculation. Positive ln B favours evolving dark energy.

![Contours](figures/fig_contours.png)

Figure: what the networks find with the full CMB data (blue) and the published values (orange and black). The cross marks ΛCDM.

## 2. What was done

We followed one question through three kinds of calculation and compared them at every step:

- **Published**: the number in the paper.
- **Exact**: our own recreation from the public data, with the same likelihood code and the same theory code (CAMB).
- **Networks**: the same quantity from neural networks trained only on simulations we made ourselves.

Exact against published tests whether we use the data correctly. Networks against exact tests the machine learning. The networks never saw DESI's chains, DESI's published numbers or anyone else's.

The limits for "agrees" were written down before the runs and were not moved afterwards: means within 0.1σ, 68% intervals equally wide within 10%, Δχ² within 0.3, ln B within 0.3 plus the published error, and others listed in the [README](../README.md#agreement-limits). A result outside its limit is reported as a miss (section 6).

### The two models

In ΛCDM dark energy is constant, w = −1. In the alternative, w0waCDM, it changes with the scale factor a as w(a) = w0 + wa (1 − a). ΛCDM is the point w0 = −1, wa = 0 of that model. DESI allows w0 from −3 to 1 and wa from −3 to 2, with w0 + wa < 0.

Two numbers compare the models:

- **Δχ²** is how much better the best-fitting evolving model describes the data. Wilks' rule turns it into a significance in σ.
- **ln B**, the Bayes factor, compares how well the two models predicted the data on average over everything their priors allow, so the evolving model pays for its two extra parameters. If both models are considered equally likely beforehand, e to the power ln B gives the odds: ln B = 1 means about 3 to 1, ln B = 3 about 20 to 1. Positive values favour evolving dark energy.

### The three kinds of networks

| Networks | Input | Output | Trained on |
|---|---|---|---|
| Posterior networks (normalizing flows) | a data set: BAO, supernovae, CMB prior | the posterior of w0, wa, Ωm and the distance scale | 1 million simulated data sets per network |
| Evidence networks (classifiers) | a data set | ln B | 2.5 million simulated data sets (the CMB-prior row: new ones at every step) |
| Spectrum networks | 8 cosmological parameters | the CMB and lensing spectra CAMB would compute, as about 100 numbers | 2000 CAMB runs of our own |

The first two replace the statistical analysis itself and are used where the data are only distances. The third kind replaces CAMB inside a normal analysis with the full CMB data, where each CAMB run takes more than half a second and the fits need millions of calls.

## 3. Distances only: BAO, supernovae and a CMB prior

**The recreation.** For the five combinations DESI published, every mean agrees within 0.07σ, every interval within 3.4% in width and every Δχ² within 0.04. For the sixth, with the recalibrated DES supernovae, we find Δχ² = −7.2 where DES reports −7.3. ln B agrees with Ong, Yallup and Handley (arXiv 2511.10631) within 0.06 for the four supernova combinations and within 0.22 for DESI alone.

**Posterior networks.** Given the real data, the networks return DESI's posteriors: in the final networks all means lie within 0.07σ of the exact chains. The first version missed for DESI alone, with means up to 0.30σ off; five times more simulations and a wider network repaired it, and both attempts are on record. On 1000 simulated data sets with known truth, the intervals contain the truth as often as they claim, within 0.041.

**Evidence networks.** On 89 to 126 simulated test sets per combination, the networks' ln B differs from nested sampling by 0.03 to 0.05 (RMS; the limit was 0.3). On the real data they are within 0.05 of the exact value for all six combinations.

![Evidence networks](figures/evidence_overview.png)

Figure: ln B from the evidence networks on the real data (left) and their error on simulated data sets (right).

**Simulated universes.** DESI's σ values assume Wilks' rule. We tested it by simulating 100 000 universes without evolving dark energy for each combination and fitting both models to every one of them. Five of the six significances hold within 0.1σ. DESI alone moves from 1.66σ to 1.79σ, because the model is strongly curved there; where the rule is off, it is on the cautious side.

The same universes show why Δχ² and ln B can disagree. With DESI's priors, ln B turns positive only once Δχ² reaches 7 to 10, which is 2.2σ to 2.7σ. A preference of 2σ is therefore still weak evidence for ΛCDM in the Bayesian count.

![Simulated universes](figures/wilks_overview.png)

Figure: left, the significance by Wilks' rule and from simulated universes. Right, ln B against Δχ² in the simulated universes; the real data follow the same lines.

## 4. The full CMB

DESI's strongest claims, 2.7σ to 4.2σ, use the full CMB data: the Planck temperature and polarisation spectra and the lensing map of Planck and ACT. Here each step of an analysis needs the CMB spectra for one set of parameters, and CAMB takes 0.65 seconds for them. The five DESI runs whose length is public needed 1.17 million such steps, nine and a half days on the laptop used here. Our networks learn the spectra from 2000 CAMB runs (25 minutes) and then answer 4000 parameter sets in 0.05 seconds.

**How good the networks are.** On 300 test spectra they had not seen, the largest error at any multipole is below 0.7% of the experimental error at that multipole for 99% of the spectra (limit: 10%). Added up over all 6400 multipoles, the χ² between the networks' and CAMB's spectra is 0.00004 for a typical point and 0.0002 at the 99% level, among the points a posterior can reach (limit: 0.1).

**How much they move the answer.** We took 15 600 samples from our 24 posteriors (1000 each with DESI's CMB data, 300 each with Ong et al.'s) and scored them again with CAMB itself and the published likelihood code. ln L differs by 0.01 or less (standard deviation), and by 0.05 for the worst single sample. Weighting the samples accordingly moves w0 and wa by at most 0.0012σ (limit 0.1σ), any other parameter by at most 0.004σ and ln B by at most 0.005. In the tables below the exact values therefore equal those of the networks at almost every digit shown.

![Networks](figures/fig_networks.png)

Figure: left, the error of the spectrum networks on test spectra against the limit. Right, ln L from CAMB minus ln L from the networks for samples of each posterior.

### The posteriors

| Data | | w0 | wa | Ωm | H0 |
|---|---|---|---|---|---|
| DESI + CMB | DESI | −0.42 ± 0.21 | −1.75 ± 0.58 | 0.353 ± 0.021 | 63.6 (+1.6 −2.1) |
| DESI + CMB | exact | −0.420 (+0.217 −0.212) | −1.74 (+0.60 −0.63) | 0.3526 (+0.0218 −0.0215) | 63.64 (+1.68 −2.08) |
| DESI + CMB | networks | −0.420 (+0.217 −0.212) | −1.74 (+0.60 −0.63) | 0.3526 (+0.0218 −0.0215) | 63.64 (+1.68 −2.08) |
| DESI + CMB, no lensing | DESI | −0.43 ± 0.21 | −1.70 ± 0.60 | 0.352 ± 0.021 | 63.7 (+1.7 −2.1) |
| DESI + CMB, no lensing | exact | −0.437 (+0.222 −0.215) | −1.68 (+0.62 −0.64) | 0.3512 (+0.0222 −0.0218) | 63.74 (+1.72 −2.10) |
| DESI + CMB, no lensing | networks | −0.437 (+0.222 −0.215) | −1.68 (+0.62 −0.64) | 0.3512 (+0.0222 −0.0218) | 63.74 (+1.72 −2.10) |
| DESI + CMB + Pantheon+ | DESI | −0.838 ± 0.055 | −0.62 (+0.22 −0.19) | 0.3114 ± 0.0057 | 67.51 ± 0.59 |
| DESI + CMB + Pantheon+ | exact | −0.838 ± 0.054 | −0.62 (+0.22 −0.19) | 0.3113 ± 0.0056 | 67.52 ± 0.59 |
| DESI + CMB + Pantheon+ | networks | −0.838 ± 0.054 | −0.62 (+0.22 −0.19) | 0.3113 ± 0.0056 | 67.52 ± 0.59 |
| DESI + CMB + Union3 | DESI | −0.667 ± 0.088 | −1.09 (+0.31 −0.27) | 0.3275 ± 0.0086 | 65.91 ± 0.84 |
| DESI + CMB + Union3 | exact | −0.667 ± 0.088 | −1.09 (+0.31 −0.27) | 0.3274 ± 0.0086 | 65.91 (+0.83 −0.84) |
| DESI + CMB + Union3 | networks | −0.667 ± 0.088 | −1.09 (+0.31 −0.27) | 0.3274 ± 0.0086 | 65.91 (+0.83 −0.84) |
| DESI + CMB + DES-SN5YR | DESI | −0.752 ± 0.057 | −0.86 (+0.23 −0.20) | 0.3191 ± 0.0056 | 66.74 ± 0.56 |
| DESI + CMB + DES-SN5YR | exact | −0.752 ± 0.057 | −0.86 (+0.23 −0.21) | 0.3190 ± 0.0056 | 66.74 ± 0.56 |
| DESI + CMB + DES-SN5YR | networks | −0.752 ± 0.057 | −0.86 (+0.23 −0.21) | 0.3190 ± 0.0056 | 66.74 ± 0.56 |
| DESI + CMB + DES-Dovekie | exact | −0.805 (+0.056 −0.055) | −0.73 (+0.23 −0.20) | 0.3134 (+0.0053 −0.0054) | 67.33 ± 0.54 |
| DESI + CMB + DES-Dovekie | networks | −0.805 (+0.056 −0.055) | −0.73 (+0.23 −0.20) | 0.3134 (+0.0053 −0.0054) | 67.33 ± 0.54 |

In all five combinations DESI published, the means agree within 0.04σ and the widths within 6%. "Exact" means that samples of the networks' posterior were weighted again with CAMB and the published likelihood code. The last row uses the recalibrated DES supernovae (DES-Dovekie), which the DESI paper does not have. The DES team's own result with other CMB data (Planck, ACT and SPT) is w0 = −0.803 ± 0.054 and wa = −0.72 ± 0.21, the same within about 0.05σ. An independent analysis of the same data (arXiv 2609.10567) finds w0 = −0.804 ± 0.056, wa = −0.735 ± 0.220, Ωm = 0.3135 ± 0.0054 and H0 = 67.32 ± 0.55. In ΛCDM, DESI + CMB gives Ωm = 0.3026 ± 0.0036 and H0 = 68.18 ± 0.28; DESI has 0.3027 ± 0.0036 and 68.17 ± 0.28.

![Parameters](figures/fig_parameters.png)

Figure: DESI's published values, our exact values and the networks' values, each with its 68% interval.

### The best fits

| Data | Δχ², DESI | Δχ², ours | significance, ours | Δχ², networks alone | ΔDIC, DESI | ΔDIC, ours |
|---|---|---|---|---|---|---|
| DESI + CMB | −12.5 (3.1σ) | −12.22 | 3.06σ | −12.17 | −8.7 | −8.5 |
| DESI + CMB, no lensing | −9.7 (2.7σ) | −9.55 | 2.63σ | −9.49 | −5.9 | −5.9 |
| DESI + CMB + Pantheon+ | −10.7 (2.8σ) | −10.67 | 2.82σ | −10.68 | −6.8 | −6.5 |
| DESI + CMB + Union3 | −17.4 (3.8σ) | −17.43 | 3.77σ | −17.41 | −13.5 | −13.4 |
| DESI + CMB + DES-SN5YR | −21.0 (4.2σ) | −21.07 | 4.20σ | −21.03 | −17.2 | −17.0 |
| DESI + CMB + DES-Dovekie | — | −14.09 | 3.33σ | −14.06 | — | −9.9 |

Δχ² follows DESI's definition, twice the difference of the log posterior at the two best fits. All five published values are met within the limit of 0.3. The largest gap, 0.28 for DESI + CMB, has a simple cause: scored with the same code, DESI's published ΛCDM point lies 0.27 above the minimum we find, so their minimiser stopped slightly short there. The converged value is −12.2, and the significance stays at 3.1σ. At all ten of DESI's best-fit points our χ² agrees with theirs within 0.2 for every likelihood.

ΔDIC is a second measure DESI quotes; ours agrees within 0.3.

![Significance](figures/fig_significance.png)

Figure: published and recreated significances for all combinations.

### ln B

| Data | DESI's CMB data: networks | exact | Ong et al.'s CMB data: networks | exact | exact, uniform prior on H0 | Ong et al., published |
|---|---|---|---|---|---|---|
| DESI + CMB | +1.04 | +1.04 | −0.24 | −0.24 | −0.33 | −0.57 ± 0.26 |
| DESI + CMB, no lensing | −0.10 | −0.10 | −0.59 | −0.59 | −0.68 | −0.38 ± 0.25 |
| DESI + CMB + Pantheon+ | −1.28 | −1.28 | −2.08 | −2.08 | −2.07 | −1.70 ± 0.26 |
| DESI + CMB + Union3 | +2.64 | +2.64 | +1.63 | +1.63 | +1.60 | +1.37 ± 0.27 |
| DESI + CMB + DES-SN5YR | +3.94 | +3.94 | +3.14 | +3.14 | +3.14 | +3.32 ± 0.27 |
| DESI + CMB + DES-Dovekie | +0.39 | +0.39 | −0.47 | −0.47 | −0.46 | −0.30 ± 0.19 |

With Ong et al.'s own CMB data we recover their published values in all six rows, the largest difference being 0.37 (limit 0.56). With DESI's CMB data every value is higher, by 0.5 to 1.3. For DESI + CMB this changes the sign: ln B = +1.0, odds of about 3 to 1 for evolving dark energy, where Ong et al. report −0.57 and conclude that the data favour ΛCDM. So part of the published disagreement between the two papers comes from the CMB data, not from the statistical method.

Two independent samplers agree on every ln Z within 0.035 (limit 0.05). Swapping the two ingredients of the CMB data one at a time shows where the difference comes from:

| ln B, DESI + CMB | no lensing | Planck 2018 lensing | Planck + ACT lensing |
|---|---|---|---|
| CamSpec 2021 (PR3 maps) | −0.59 | −0.24 | +0.15 |
| CamSpec PR4 (NPIPE maps) | −0.10 | +0.53 | +1.04 |

PR3 are the maps of Planck's 2018 release, PR4 the final ones. With lensing data in the fit, the newer maps add 0.8 to 0.9 (0.5 without), and the step from Planck's lensing to Planck + ACT lensing adds 0.4 to 0.5. Before the run we had written down a rough estimate of ln B for DESI's CMB data (+1.4, +0.1, −1.1, +2.9 and +4.1 for the first five rows) and the guess that the lensing data would matter most. The estimates came out within 0.4, all slightly too high. The guess was wrong: the newer Planck maps matter more.

![ln B](figures/fig_lnb.png)

Figure: ln B with DESI's CMB data (blue), with Ong et al.'s CMB data (orange), and Ong et al.'s published values (black).

## 5. What this says about dark energy

The networks, the exact calculation and DESI's paper agree on the numbers. What they mean depends on three choices that the data do not settle.

**1. Which supernovae.** With the full CMB data, the preference for evolving dark energy runs from 2.8σ (Pantheon+) to 4.2σ (DES-SN5YR). The DES team has since recalibrated its supernovae, and with the new version the 4.2σ becomes 3.3σ and the odds fall from about 50 to 1 to about 1.5 to 1. The strongest single claim of the paper rested on a calibration that has been revised.

**2. Which CMB data.** Without the lensing data, DESI + CMB drops from 3.1σ to 2.6σ, and ln B from +1.0 to −0.1. With the older Planck maps it drops further.

**3. Which question.** "How unlikely is this in a universe without evolving dark energy?" gives 3.1σ for DESI + CMB. "Which model predicted the data better?" gives odds of 3 to 1. Both are correct answers to different questions, and the second depends on how wide the priors on w0 and wa are: half the allowed area would add 0.7 to every ln B.

Taken together, four of the six combinations with the full CMB data lean towards evolving dark energy in both measures (DESI + CMB, + Union3, + DES-SN5YR, + DES-Dovekie), one is undecided (no lensing) and one favours ΛCDM in ln B (+ Pantheon+, odds of about 4 to 1) although Δχ² gives it 2.8σ. That is a hint worth following, not a discovery. The fits agree on the form of the change: w was below −1 in the past and is above −1 today, crossing at a redshift between 0.35 and 0.5.

## 6. Misses, failures and repairs

- **Posterior networks, first attempt** (DESI alone): 6 of 24 checks missed. Repaired with more simulations and a wider network; all 12 checks of the second attempt pass.
- **Posterior networks, Ωm in two supernova rows**: the 95% interval is too wide, by 16.5% for Union3 and 10.9% for DES-SN5YR (limit 10%). These two misses stand. They come from a long tail towards low Ωm, far from the point where the input summaries are tuned.
- **Evidence networks, calibration for Pantheon+**: 0.054 against a limit of 0.05. It stands as a miss, but the exact ln B shows the same gap on the same simulations, so it is counting noise.
- **Spectrum networks, two repairs.** The trial networks had been trained on CAMB runs that lacked one of DESI's settings, which put an error of 0.15 on ln L. The comparison with the complete official code showed it, and all spectra were computed again. Then one of the four final networks did not train at all (it predicted zero corrections). The average of the four still passed the limits, but the run was stopped, the start of the training changed and all four trained again, which made the error several hundred times smaller.
- **Sampling box**: in the row without lensing 0.15% of the weight lay at the edge of the first box (limit 0.1%). Repeated in a wider box; the result did not change.
- **Two wrong guesses**, written down before the runs: that the limits of DESI's prior cause the deviation from Wilks' rule (it is the curvature of the model), and that the lensing data explain most of the ln B difference (it is the Planck maps).
- **χ² at DESI's best fits, without lensing**: of 27 comparisons between the two models' χ², one misses, the high-ℓ spectra in the row without lensing (0.18, limit 0.1). DESI ran this row with lower CAMB accuracy than the others. Using the same low accuracy did not remove the difference (0.25), so the cause is probably the CAMB version. It was not tracked further, because Δχ² for that row agrees (−9.55 against −9.7).

## 7. Limits of this work

- We take the published measurements and their error models as given. An error in the data themselves, such as a supernova calibration, would pass through all our methods unseen. The change from DES-SN5YR to DES-Dovekie shows that such errors can be as large as the signal.
- Only one form of evolution was tested, w0 + wa (1 − a), in a flat universe with neutrino masses adding up to 0.06 eV.
- ln B depends on the priors of w0 and wa. We used DESI's.
- The posterior and evidence networks are trained for one set of covariances; new data need new training (one to two hours per combination). The spectrum networks are valid only inside the region they were trained on; at least 99.7% of every posterior here lies inside it.
- For DES-Dovekie with DESI's CMB data a short search found no published Bayes factor. The DES team's own estimate, with other CMB data, is 3.2σ and odds of about 5 to 1; ours is 3.3σ and 1.5 to 1 with DESI's priors.
- The simulated test of Wilks' rule was done for the distance-only combinations, not for the full CMB.

## 8. Code and how to run it again

The code is in `scripts/`, numbered in the order of use, and the [README](../README.md) guides through it stage by stage. The data are public and the scripts download them. The simulations, chains and trained networks, about 6 GB, are not in this repository, because the scripts make them again. Everything ran under Ubuntu in WSL2 with Python 3.14 (package versions in `requirements.lock.txt`) on a laptop with 12 processor threads and an NVIDIA RTX 3050 with 4 GB. The full-CMB stage took seven and a half hours, including the download and the repairs.

### All checks of the full-CMB stage

"(desi)" marks rows with DESI's CMB data, "(ong)" rows with those of Ong et al.

| Check | number | worst value | limit | misses |
|---|---|---|---|---|
| two samplers, ln Z | 24 | 0.0353 (+ DES-SN5YR (ong) w0wa) | 0.05 | 0 |
| weight at the edge of the box | 24 | 0.0008 (+ DES-SN5YR (ong) w0wa) | 0.001 | 0 |
| mean of every parameter vs DESI | 22 | 0.0362 (DESI + CMB (no lensing) (desi) w0wa) | 0.1 | 0 |
| 68% width of every parameter vs DESI | 22 | 0.0579 (DESI + CMB (desi) w0wa) | 0.1 | 0 |
| networks vs CAMB, w0 and wa | 24 | 0.00117 (DESI + CMB (desi)) | 0.1 | 0 |
| delta chi2_MAP vs DESI | 5 | 0.283 (DESI + CMB (desi)) | 0.3 | 0 |
| ln B vs Ong et al. | 6 | 0.37 (+ Pantheon+ (ong)) | 0.56 | 0 |
| largest error per multipole at 99% of the test spectra, in units of its experimental error | 1 | 0.00668 (Spectrum networks) | 0.1 | 0 |
| chi2 between the networks' and CAMB's spectra at 99% of the reachable test points | 2 | 0.000248 (Spectrum networks (desi)) | 0.1 | 0 |
| chi2 at DESI's best fits, difference between the models | 27 | 0.184 (DESI + CMB (no lensing) (desi), highl) | 0.1 | 1 |
| chi2 at DESI's best fits, the values | 27 | 0.198 (DESI + CMB (desi), highl) | 1 | 0 |

### Sources

- DESI DR2: [arXiv 2503.14738](https://arxiv.org/abs/2503.14738), and the public run files at [data.desi.lbl.gov](https://data.desi.lbl.gov/public/papers/y3/bao-cosmo-params/).
- Bayes factors: Ong, Yallup and Handley, [arXiv 2511.10631](https://arxiv.org/abs/2511.10631) and [arXiv 2603.05472](https://arxiv.org/abs/2603.05472).
- Recalibrated DES supernovae: [arXiv 2511.07517](https://arxiv.org/abs/2511.07517).
- Independent analysis with the recalibrated DES supernovae: [arXiv 2609.10567](https://arxiv.org/abs/2609.10567).
- Planck PR4 spectra (CamSpec): [arXiv 2205.10869](https://arxiv.org/abs/2205.10869). Planck + ACT lensing: ACT DR6, [NASA LAMBDA](https://lambda.gsfc.nasa.gov/data/suborbital/ACT/ACT_dr6/likelihood/data/).
- Codes: Cobaya 3.6.2, CAMB 2.0.5, nautilus, dynesty, GetDist, PyTorch, zuko.
