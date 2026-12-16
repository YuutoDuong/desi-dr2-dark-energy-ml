# DESI DR2's evolving dark energy, recreated and tested with neural networks

In 2025 the DESI collaboration reported that dark energy which changes with time fits its second data release (DR2) better than a cosmological constant, at 1.7σ to 4.2σ depending on the other data combined ([arXiv 2503.14738](https://arxiv.org/abs/2503.14738)). This repository recreates that analysis from the public data, then asks neural networks trained only on simulations made here the same question, and compares the answers with each other and with the paper.

**The results are in [report/REPORT.md](report/REPORT.md).** In short: in all ten data combinations recreated, the networks' means of w0 and wa lie within 0.04σ of DESI's, with 68% intervals equally wide within 6%. DESI's strongest case, 4.2σ, rests on the DES-SN5YR supernovae; with their recalibrated version (DES-Dovekie) it becomes 3.3σ, and the odds for evolving dark energy fall from about 50 to 1 to about 1.5 to 1.

This page is a guide through the code: what each script does, in which order the scripts run, and what they need.

## How the work is organised

Every number is computed in up to three ways and compared:

- **Published**: the value in DESI's paper, or for Bayes factors in Ong, Yallup and Handley's ([arXiv 2511.10631](https://arxiv.org/abs/2511.10631), [arXiv 2603.05472](https://arxiv.org/abs/2603.05472)).
- **Exact**: our recreation from the public data, with the published likelihood code and CAMB, run through Cobaya with DESI's own settings.
- **Networks**: the same quantity from neural networks trained only on simulations made by this code. They never see DESI's chains or anyone's published numbers; those are read only to compare.

Exact against published checks the use of the data; networks against exact checks the machine learning. The limits for "agrees" were fixed before the runs and are listed under [Agreement limits](#agreement-limits).

Three kinds of networks are trained:

| Networks | Stage | Input | Output |
|---|---|---|---|
| Posterior networks (normalizing flows) | 2b | a data set of distances | the posterior of w0, wa, Ωm and the distance scale |
| Evidence networks (classifiers) | 2c | a data set of distances | ln B, the log Bayes factor of w0waCDM against ΛCDM |
| Spectrum networks | 3 | 8 cosmological parameters | the CMB and lensing spectra CAMB would compute |

The scripts are numbered in the order of use:

| Stage | Scripts | What it does |
|---|---|---|
| 0 | `00` to `01b` | environment, downloads, a first check at DESI's published best fits |
| 1 | `10` to `21` | the exact recreation of the six combinations without the full CMB: BAO, supernovae and a compressed CMB prior |
| 2 | `30` to `63` | a simulator of those data, posterior networks, evidence networks, and simulated universes that test Wilks' rule |
| 3 | `70` to `81` | the full CMB, with spectrum networks in place of CAMB, checked against CAMB itself |
| report | `82`, `83` | the tables and figures of the report |

**Names used in the code.** A data combination ("row") is written as its parts joined by commas: `bao` (DESI DR2 BAO), `cmbprior` (DESI's compressed CMB prior), `pantheonplus` (Pantheon+), `union3` (Union3), `desy5` (DES-SN5YR) and `dovekie` (DES-Dovekie). The six rows of stages 1 and 2 are `bao`, `bao,cmbprior`, `bao,pantheonplus`, `bao,union3`, `bao,desy5` and `bao,dovekie`. The models are `lcdm` (ΛCDM) and `w0wa` (w0waCDM, with w(a) = w0 + wa (1 − a)). In stage 3 the CMB data are `desi` (Planck PR4 CamSpec, Planck 2018 low-ℓ TT and EE, Planck + ACT DR6 lensing, as DESI used them) or `ong` (CamSpec 2021 and Planck 2018 lensing, as Ong et al. used them); `desi.none` leaves out the lensing data, and `desi.ong` combines DESI's CamSpec with Ong et al.'s lensing data.

## Requirements

- Linux, or WSL2 on Windows. The runs here used Ubuntu under WSL2 with Python 3.14.4 and 12 processor threads.
- An NVIDIA GPU for stages 2 and 3. A laptop RTX 3050 with 4 GB was enough.
- About 11 GB of memory. One check, `75_stage3_checks.py cobaya` with both CMB data sets in one process, needs more than 7 GB.
- `git` and `curl` for the downloads, and about 10 GB of disk: 4.3 GB of data once unpacked, 4 GB of simulations and 1.6 GB of results.

Install the packages into a new virtual environment:

```bash
bash scripts/00_setup_env.sh          # creates ~/desienv (or the folder in $VENV) from requirements.txt
source ~/desienv/bin/activate
```

`requirements.txt` pins the packages the results come from, and `requirements.lock.txt` lists every package of that environment, CUDA libraries included. `act_dr6_lenslike` was installed there with `pip install --no-deps act_dr6_lenslike==1.2.1`, because it also requires pytest, which only its own tests need.

All commands below are run from the repository root. The Python scripts take every path from `scripts/paths.py`; the shell drivers (`run_*.sh`) call `$PYTHON` if it is set and `python` otherwise. Scripts write to `data/sims/`, `results/` and `logs/`, and the docstring at the top of each file says what it reads and writes. Each stage also writes a summary in Markdown (`results/stage1/summary.md`, `results/stage2/npe_overview.md`, `results/stage2/evidence_overview.md`, `results/stage2/wilks_overview.md`, `results/stage3/summary.md`); the report's tables come from the same result files. Times quoted below are those of the original runs.

Neither the data nor the simulations, chains or trained networks are stored in this repository: the scripts download the data and make the rest again.

## Data

All data are public. The scripts download them, pinned to tags and commits, and record every file's size, SHA-256 and source in `data/raw/MANIFEST.tsv`.

```bash
bash scripts/00_download_data.sh      # stages 0 to 2: 36 files, 105 MB
printf 'v2.6\n' > data/raw/cobaya_packages/data/bao_data/version.dat
printf 'v1.8\n' > data/raw/cobaya_packages/data/sn_data/version.dat
python -I scripts/00_download_cmb.py  # stage 3: 172 files, 544 MB, about 4 GB once unpacked
```

The two `version.dat` files are the markers Cobaya's own installer leaves after installing those tags, and Cobaya refuses data folders without them. `00_download_cmb.py` writes its own.

| Data | Source | Used in |
|---|---|---|
| DESI DR2 BAO: 13 measurements and their covariance | [CobayaSampler/bao_data](https://github.com/CobayaSampler/bao_data), tag v2.6 | all stages |
| Pantheon+, Union3, DES-SN5YR, DES-Dovekie | [CobayaSampler/sn_data](https://github.com/CobayaSampler/sn_data), tag v1.8 | stages 0 to 3 |
| Planck PR4 CamSpec, Planck 2018 low-ℓ TT and EE, CamSpec 2021 | [CobayaSampler/planck_native_data](https://github.com/CobayaSampler/planck_native_data), release v1 | stage 3 |
| Planck + ACT DR6 lensing, v1.2 | [NASA LAMBDA](https://lambda.gsfc.nasa.gov/data/suborbital/ACT/ACT_dr6/likelihood/data/) | stage 3 |
| Planck 2018 lensing | [CobayaSampler/planck_supp_data_and_covmats](https://github.com/CobayaSampler/planck_supp_data_and_covmats), tag v2.1 | stage 3 |
| DES's own chains and DES-Dovekie files | [des-science/DES-SN5YR](https://github.com/des-science/DES-SN5YR), commit c9a4fca | downloaded for reference; no script reads them |

DESI's own choices and numbers enter only as settings and as comparison targets, never as training data: the Cobaya settings copied from DESI's public run files ([data.desi.lbl.gov](https://data.desi.lbl.gov/public/papers/y3/bao-cosmo-params/)) in `scripts/desi_setup.py` and `scripts/stage3_setup.py`; the compressed CMB prior in `scripts/desi_lik/cmb_compressed.py`; DESI's published best-fit points in `inputs/desi_published_bestfits.json` and in scripts `01`, `01b` and `71`; and the published means, errors and Bayes factors in `13_compare_row.py`, `80_stage3_summary.py` and `82_report.py`.

## Guide through the scripts

### Shared code

| File | What it holds |
|---|---|
| `paths.py` | the folders every script reads from and writes to |
| `desi_setup.py` | Cobaya settings copied from DESI's run files: CAMB settings, priors and likelihoods for every row of stages 0 and 1 |
| `desi_lik/cmb_compressed.py` | DESI's compressed CMB prior on (θ*, ωb, ωbc) as a Cobaya likelihood |
| `desi_lik/fast_theory.py` | a fast w0waCDM background that replaces CAMB where only distances are needed, with CAMB's own radiation densities and recombination redshifts |
| `desi_lik/simulator.py` | the simulator of stage 2: data sets drawn as the theory's prediction plus Gaussian noise with the published covariances, read through the official likelihood code |
| `desi_lik/npe.py` | posterior networks: flows from zuko, compression of the data to one number per parameter, coverage tests |
| `desi_lik/evidence.py` | evidence networks, and exact ln Z by integration on a grid and by nested sampling |
| `desi_lik/evidence_cmb.py` | the same for the row with the CMB prior: exact ln Z on the GPU, and training data simulated on the fly |
| `desi_lik/wilks.py` | the theory in PyTorch and batched best fits on the GPU for stage 2d; stage 3 builds its BAO and supernova predictions on it |
| `stage3_setup.py` | the complete Cobaya models with the full CMB, as DESI ran them, for both CMB data sets |
| `desi_lik/cmb_full.py` | the full CMB likelihoods rewritten as small quadratic forms on the GPU, the spectrum networks, and the BAO and supernova geometry with H0 solved from θ_MC |
| `desi_lik/gpu_sampler.py` | the second sampler of stage 3: thousands of walkers, then importance sampling |
| `desi_lik/camb_pool.py` | many CAMB runs side by side |

### Stage 0: set-up and first check

| Script | What it does |
|---|---|
| `00_setup_env.sh` | creates the virtual environment and installs `requirements.txt` |
| `00_download_data.sh` | downloads the data of stages 0 to 2 and writes `data/raw/MANIFEST.tsv` |
| `00_download_cmb.py` | downloads and unpacks the full CMB data of stage 3, after checking every size |
| `01_smoke_test.py` | evaluates every likelihood at DESI's published best fits and compares each χ² term with DESI's |
| `01b_camb_version_check.py` | the small χ² offset of the rows with the CMB prior: CAMB 2.0.5 here against DESI's CAMB 1.5.4 |

```bash
python -I scripts/01_smoke_test.py
python -I scripts/01b_camb_version_check.py
```

### Stage 1: the exact recreation

Each row is sampled with Cobaya and DESI's settings: four MCMC chains per model, nested sampling for ln Z (dynesty twice and nautilus once), and the best fit with iminuit, started from the best samples of the chains as DESI did.

| Script | What it does |
|---|---|
| `10_mcmc.py` | one MCMC chain for one model and row |
| `11_bestfit.py` | the best fit, the maximum of the posterior, for one model and row |
| `12_evidence.py` | ln Z for one model and row, by nested sampling |
| `13_compare_row.py` | one row against the published numbers and the agreement limits |
| `14_stage1_summary.py` | all rows in `results/stage1/summary.md` |
| `20_validate_fast_bg.py` | the fast background against CAMB |
| `21_fast_vs_camb_rows.py` | cost and agreement of CAMB and the fast background on every row, which decides the theory code each row is sampled with |
| `run_stage1_row.sh` | one row: all chains and nested-sampling runs in parallel with one thread each, then the best fits and the comparison |
| `run_stage1_rest.sh` | the five rows after DESI alone, one after the other |

```bash
bash scripts/run_stage1_row.sh bao        # DESI alone, with CAMB: 35 min
python -I scripts/20_validate_fast_bg.py
bash scripts/run_stage1_rest.sh           # the other five rows: 4.5 h, of which 3 h for the CMB-prior row
python -I scripts/14_stage1_summary.py
```

The supernova rows are sampled with the fast background, which gives the same log posterior as CAMB to within 4e-6 at a quarter of the cost; their best fits and the whole CMB-prior row use CAMB.

### Stage 2: machine learning on the distance data

**2a, the simulator.** `30_check_simulator.py` (16 min) tests `desi_lik/simulator.py` on every row and both models: simulations scored by Cobaya's own likelihood code, the distribution of χ², noise consistent with the likelihoods, and every stage 1 posterior inside the simulation prior. That prior is DESI's box in w0 and wa with w0 + wa < 0, with the other parameters truncated to a box that holds every posterior. Bayes factors learned under it are shifted by ln(15.5/20) before they are compared with stage 1; the code does this.

**2b, posterior networks.** A network learns the posterior from pairs of parameters and simulated data. It is tested on the real data against the chains of stage 1, and for coverage on 1000 simulated data sets whose truth is known. Its input is either the full data vector (`full`) or one number per parameter compressed from it (`score`).

| Script | What it does |
|---|---|
| `40_npe.py` | trains and tests one posterior network for a row, model and input |
| `41_npe_summary.py` | the table of one row |
| `42_npe_score_exact.py` | the exact posterior given the compressed numbers, which separates the network's error from what the compression loses |
| `43_npe_ensemble.py` | the second attempt: four networks with 1 million simulations each, used as one mixture |
| `44_npe_overview.py` | all rows in `results/stage2/npe_overview.md` |
| `83_npe_intervals.py` | the networks' intervals as DESI defines them (GetDist), for the report |
| `run_npe_row.sh`, `run_npe_a2.sh`, `run_npe_rows.sh` | drivers for the first attempt, the second attempt and the other five rows |

```bash
bash scripts/run_npe_row.sh bao           # first attempt, DESI alone: 1 h 50 min
bash scripts/run_npe_a2.sh bao w0wa       # second attempt, DESI alone: 2 h 20 min
bash scripts/run_npe_rows.sh              # the other five rows: 2 h 55 min
python -I scripts/44_npe_overview.py
python -I scripts/83_npe_intervals.py
```

**2c, evidence networks.** An evidence network is a classifier that learns to tell simulations of w0waCDM from simulations of ΛCDM; at the optimum of its training loss, its output is ln B. It is compared with the exact ln B of 200 simulated test sets, computed in two independent ways (integration on a grid and nested sampling), and with the exact ln B of the real data.

| Script | What it does |
|---|---|
| `50_evidence_reference.py` | the 200 test sets and their exact ln B: `grid`, then `sets` (nested sampling), then `check` (the two against each other) |
| `51_evidence_sims.py` | the network's input basis and its training and validation simulations |
| `52_evidence_train.py` | trains one network, `<row> <setting> <seed>`; seed 0 is for choosing the setting, seeds 1 to 4 are the final networks |
| `53_evidence_eval.py` | the four final networks against exact ln B, their calibration, and the real data |
| `54_evidence_savage_dickey.py` | ln B read off the posterior networks of 2b, as a cross-check |
| `55_evidence_summary.py` | table and figure of one row |
| `56_check_grid_integral.py` | tests of the grid integrator |
| `57_evidence_overview.py` | all rows in `results/stage2/evidence_overview.md` and `.png` |
| `58_evidence_calibration_check.py` | whether a calibration miss is the networks' error or counting noise |
| `59_evidence_prior_edges.py` | where the networks' largest errors lie |
| `63_evidence_cmb_checks.py` | follow-up checks of the CMB-prior row |
| `run_evidence_rows.sh` | rows without the CMB prior: a CPU queue (simulations, exact ln B) and a GPU queue (four networks, evaluation, table) side by side |
| `run_evidence_cmb.sh` | the CMB-prior row, whose networks see new simulations at every step |
| `run_evidence_reference.sh`, `run_evidence_nets.sh` | the smaller drivers of the first run, DESI alone |

```bash
bash scripts/run_evidence_rows.sh bao bao,union3 bao,pantheonplus bao,desy5 bao,dovekie   # about 1 h per row
python -I scripts/54_evidence_savage_dickey.py bao full score
python -I scripts/56_check_grid_integral.py
python -I scripts/58_evidence_calibration_check.py bao,pantheonplus A
python -I scripts/59_evidence_prior_edges.py bao,desy5          # any row
bash scripts/run_evidence_cmb.sh                                 # the CMB-prior row: 1 h 40 min
python -I scripts/63_evidence_cmb_checks.py
python -I scripts/57_evidence_overview.py
```

The network setting `A` that the queues use was chosen in the first run, DESI alone, from the settings `A`, `B` and `C` of `52_evidence_train.py`, on the validation loss of seed 0 alone (`bash scripts/run_evidence_nets.sh bao A:0 B:0 C:0`).

**2d, simulated universes.** DESI's σ values assume Wilks' rule. `60_wilks_run.py` simulates 100 000 universes without evolving dark energy at the stage 1 best fit of a row, fits both models to every one of them on the GPU, and reads the real data's significance off their distribution. The evidence networks of 2c give the ln B of every universe, so 2d runs after 2c.

| Script | What it does |
|---|---|
| `60_wilks_run.py` | one row: universes, fits, checks of the fitter, the p-value, ln B |
| `61_wilks_overview.py` | all rows in `results/stage2/wilks_overview.md`, with figures |
| `62_wilks_more.py` | more universes for a row whose verdict the first 100 000 left open |
| `run_wilks.sh` | rows one after the other |

```bash
bash scripts/run_wilks.sh bao bao,pantheonplus bao,union3 bao,desy5 bao,dovekie bao,cmbprior   # about 40 min
python -I scripts/62_wilks_more.py bao,desy5 1000000
python -I scripts/61_wilks_overview.py
```

### Stage 3: the full CMB

With the full CMB data every step of an analysis needs CAMB's spectra, which take 0.65 s per parameter set. Spectrum networks learn them from 2000 CAMB runs and replace CAMB in the fits. Samples of every posterior are then scored again with CAMB itself and the published likelihood code, which gives the exact result and shows how far the networks moved it.

| Script | What it does |
|---|---|
| `70_stage3_timing.py` | sizing: CAMB at DESI's accuracy settings, and the CamSpec χ² on the CPU and the GPU |
| `71_camb_recfast_check.py` | whether the recombination model explains the small CAMB-version offset of stage 0 |
| `72_emulator_pilot.py` | sizing: how many CAMB spectra the networks need |
| `73_stage3_sampler_timing.py` | sizing: one nested-sampling run on a stand-in of the right shape and cost |
| `74_lnb_gaussian_estimate.py` | a rough expectation of ln B with DESI's CMB data, from published numbers and DESI's public `chain.covmat` files (read online, used by nothing else) |
| `75_stage3_checks.py` | the likelihood code before any network is trained: `geometry`, `reduced` (our likelihoods against Cobaya's), `cobaya` (against one complete Cobaya model), `desi_best` and `desi_best_nolens` (χ² at DESI's published best fits) |
| `76_stage3_emulator.py` | the spectrum networks: `maps`, `region`, `make`, `train`, `test` |
| `77_stage3_fit.py` | posterior and ln Z of one row with the networks, by `gpu` (walkers, then importance sampling) or `nested` (nautilus) |
| `78_stage3_bestfit.py` | best fits: Newton's method on the networks, finished with CAMB, scored with the published code |
| `79_stage3_camb_check.py` | samples of each posterior scored again with CAMB and re-weighted |
| `80_stage3_summary.py` | every number and check in `results/stage3/summary.md` and `.json` |
| `81_stage3_figures.py` | the figures |
| `run_stage3.sh` | the queue after the networks: `fits`, `nested`, `best`, `check`, `report`, or `all` of them |
| `run_stage3_extra.sh` | which part of the CMB data moves ln B: the CamSpec likelihood of one data set with the lensing data of the other |

```bash
# sizing, no CMB data needed
python -I scripts/70_stage3_timing.py
python -I scripts/71_camb_recfast_check.py
python -I scripts/72_emulator_pilot.py make 2000 300
python -I scripts/72_emulator_pilot.py fit
python -I scripts/73_stage3_sampler_timing.py
python -I scripts/74_lnb_gaussian_estimate.py

# the likelihoods, checked against the published code
python -I scripts/76_stage3_emulator.py maps
python -I scripts/75_stage3_checks.py geometry
python -I scripts/75_stage3_checks.py reduced
python -I scripts/75_stage3_checks.py cobaya desi
python -I scripts/75_stage3_checks.py cobaya ong
python -I scripts/75_stage3_checks.py desi_best
python -I scripts/75_stage3_checks.py desi_best_nolens

# where the posteriors lie, from trial networks trained on the pilot's spectra
python -I scripts/76_stage3_emulator.py train pilot pilot
python -I scripts/77_stage3_fit.py gpu pilot desi none w0wa 1    # and the same for desi none lcdm, ong none w0wa, ong none lcdm, desi desy5 w0wa
python -I scripts/76_stage3_emulator.py region pilot_desi_none_w0wa_gpu1 pilot_desi_none_lcdm_gpu1 pilot_ong_none_w0wa_gpu1 pilot_ong_none_lcdm_gpu1 pilot_desi_desy5_w0wa_gpu1

# the final networks: 2000 training and 300 test spectra in that region (25 min), four networks, their test
python -I scripts/76_stage3_emulator.py make train 2000 300
python -I scripts/76_stage3_emulator.py train final train
python -I scripts/76_stage3_emulator.py test final train

# 24 posteriors with each sampler, best fits, the check with CAMB, tables and figures: 5.5 h
bash scripts/run_stage3.sh all
bash scripts/run_stage3_extra.sh
```

The pilot's spectra lack one of DESI's CAMB settings (the one that makes CAMB compute σ8), so they serve only to find the region; the final networks are trained on new spectra made with it. `run_stage3.sh all` starts only if the final networks pass their limits.

### The report

```bash
python -I scripts/82_report.py            # report/REPORT.md from scripts/report_template.md and the result files, with its figures
```

## Agreement limits

These limits were fixed before the runs they apply to and were not moved afterwards. A result outside its limit is reported as a miss; the report lists every miss.

| Comparison | Pass if |
|---|---|
| Recreation against DESI: posterior means | within 0.1σ, σ being DESI's error on the same side |
| Recreation against DESI: 68% widths | within 10% |
| Recreation against DESI: Δχ²_MAP | within 0.3 |
| Recreation against Ong et al.: ln B | within 0.3 plus their quoted error |
| Fast background against CAMB (script 20) | θ* within 1e-5, r_d and distances within 1e-4 (relative), over the region the data allow |
| Simulator (script 30) | checks A to F in the script's docstring |
| Posterior networks against the exact posterior, real data | means within 0.1σ; 68% and 95% widths within 10% |
| Posterior networks, 1000 simulated data sets | coverage within 0.05 of nominal at every level |
| Evidence networks against nested sampling, simulated sets with abs(ln B) ≤ 5 | RMS difference at most 0.3; fitted slope 0.9 to 1.1 |
| Evidence networks against nested sampling, real data | within 0.3 plus the sampling error |
| Evidence networks, calibration on 200 000 simulations | within 0.05 in each of ten bins of predicted probability |
| Grid against nested sampling on the test sets | within 0.05 |
| Fitter of 2d | real data within 0.01 of stage 1's Δχ²; fitted points scored again within 0.001; no point lower by more than 0.01 found by iminuit or on the grid of 2c; the linearised model following χ² with two degrees of freedom (KS p > 0.001) |
| Simulated p-value of DESI alone against Ong et al. | within 0.01 of their 0.066 at Δχ² = 4.7 |
| Evidence networks on the universes of 2d | RMS at most 0.3 and slope 0.9 to 1.1, where abs(ln B) ≤ 5 |
| Spectrum networks, per multipole | error below 0.1 of that multipole's experimental error, for 99% of the test spectra |
| Spectrum networks, all multipoles together | χ² between network and CAMB spectra below 0.1, at 99% of the test points a posterior can reach |
| Spectrum networks against CAMB, posteriors | w0 and wa within 0.1σ |
| Full-CMB likelihoods at DESI's best fits | the χ² difference between the two models within 0.1 of DESI's for every likelihood; the χ² values within 1 |
| Full CMB: the two samplers | ln Z within 0.05 |
| Full CMB: the sampling box | weight near its edge below 0.001 |

## License

The code is under the MIT license ([LICENSE](LICENSE)). The data belong to their authors and are not part of this repository.
