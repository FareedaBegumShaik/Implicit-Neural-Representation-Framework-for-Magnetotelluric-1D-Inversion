# Modular INR and Occam inversion for 1-D MT

This repository used an implicit neural representation (INR) to invert 
synthetic and real MT 1D data and compared its results with a Occam 
inversion results using the same 1-D MT forward solver, observations, 
uncertainties, physical mesh, starting model and target RMS.

The main INR architecture is the submitted `1-128-128-64-1` network. Its
training objective contains only uncertainty-normalized apparent-resistivity
and phase residuals. It has no derivative penalty, roughness term, weight
decay or other explicit model regularization. Occam necessarily uses its
conventional first-difference roughness penalty.

## How the package works

The `mt1d/` directory is the reusable scientific library. The files in
`scripts/` only parse command-line options and call that library. Observations,
uncertainties, mesh choices, INR output mapping, plotting scale and Bayesian
prior values are read from external JSON and CSV files.

Every command performs a **fresh execution** and creates a timestamped folder
under `results/`. It never searches for or loads previously saved seed runs.
A seed controls reproducibility of a new initialization; it is not a cache.

Standard run scripts create all applicable standard figures in one command:

- INR for synthetic and coprod data: data fits and recovered model, RMS convergence,
performance metrics, and computational-cost table.
- Occam for synthetic and coprod data: data fits and recovered model, RMS convergence, 
performance metrics, and computational-cost table.
- Comparison of INR and occam for both synthetic and coprod cases: both individual 
figures plus common-target data/model fits, signed normalized residuals, combined 
convergence, performance metrics, and the INR–Occam computational-cost table.
- Architecture Study: INR architecture depth study, width study and combination of
depth and width study.
- Equivalence tests: the Alan Jones example uses a 20-km-thick, 100 ohm m
  lower crust with 200 S longitudinal conductance. A separate original
  synthetic example uses 400/40/1000 ohm m layers and jointly estimates the
  layer resistivities and thicknesses. Both use one synthetic truth, compare
  it with ensemble-median INR results and report data fits, normalized
  residuals, convergence and initialization stability. No second prescribed
  model is used.
- Bayesian MCMC and 100-seed initialization: These are intentionally separate commands because they are more
expensive; their samples describe posterior uncertainty and optimization stability. They create posterior
predictive data intervals, a model credible interval, diagnostics, samples, and a numerical summary.

## Layout

```text
configs/      Dataset, mesh, INR, plotting and Bayesian settings
data/         Observation and uncertainty CSV files
mt1d/         Shared scientific implementation
scripts/      Small, separately executable workflows
tests/        Fast automated checks
results/      Timestamped outputs 
```

## Installation

From the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e .
python -m pip install -r requirements.txt
pytest
```

The scripts also add the repository root to Python's import path, so they can
be executed directly after installing the dependencies.

## Separate synthetic and COPROD commands

### INR (all standard INR plots)

```powershell
python scripts/inr_synthetic.py
python scripts/inr_coprod.py
```
### Occam (all standard occam plots)

```powershell
python scripts/occam_synthetic.py
python scripts/occam_coprod.py
```

### INR–Occam comparison (all standard comparison plots)

```powershell
python scripts/compare_synthetic.py
python scripts/compare_coprod.py
```

Each comparison performs one INR inversion and one Occam inversion after an
untimed warm-up. INR initialization variability is evaluated separately by
the 100-seed optimization-stability workflow.

### Bayesian posterior UQ (MCMC)

```powershell
python scripts/bayesian_inr_synthetic.py
python scripts/bayesian_inr_coprod.py
python scripts/bayesian_occam_synthetic.py
python scripts/bayesian_occam_coprod.py
```

The INR scripts initialize MCMC from a fresh INR model and overlay that model;
the Occam scripts do the same with a fresh Occam model. They target the same
physical-layer posterior because their likelihood, prior, bounds and mesh are
identical. Agreement between the two independently initialized chains is a
useful convergence check; they are not two different posterior definitions.
Each Bayesian script produces its own PNG/PDF figure during the same execution.
The default convergence-controlled MCMC run uses 20,000 burn-in steps and up
to 250,000 production steps with a thinning interval of 50. Diagnostics are
checked every 20,000 production steps after a minimum of 40,000 steps. The run
stops only after two consecutive checks satisfy split-Rhat <= 1.05, minimum
effective sample size >= 400 and an acceptance fraction between 0.1 and 0.8.
If the maximum is reached first, the diagnostic JSON reports `NOT_CONVERGED`
and its intervals must not be treated as definitive posterior results.

### Compare the independently initialized Bayesian ensembles directly

```powershell
python scripts/bayesian_compare_synthetic.py
python scripts/bayesian_compare_coprod.py
```

Each comparison command runs both MCMC ensembles and reports their diagnostic
status, posterior-median differences, 95% interval widths and interval overlap.
Figures are always created, matching the behavior of the earlier Bayesian
script. Convergence values are stored in the accompanying diagnostic JSON;
inspect them before treating an interval as a final posterior result.

### Conductance-equivalence experiments

```powershell
# Alan Jones lower-crust model
python scripts/equivalence_test.py

# Original 400/40/1000 ohm m thin-conductor model
python scripts/equivalence_synthetic_test.py

# Four-layer 1-km lower-crustal thin conductor
python scripts/equivalence_thin_conductor_test.py
```

The Alan Jones experiment uses the submitted `1-128-128-64-1` INR, periods
from 10^-3 to 10^3 s,
5% impedance-equivalent uncertainty floors and a fixed 1-km inversion mesh to
60 km. The original synthetic experiment uses the 400/40/1000 ohm m model,
periods from 10^-5 to 10^0 s (five samples per decade), and jointly recovers three resistivities and two
finite-layer thicknesses. Both workflows display ensemble-median models and
responses and produce signed normalized residuals, convergence, initialization
histograms, parameter tables and numerical summaries. The original synthetic
test additionally reports the rho2-h2 correlation and conductance trade-off.
The separate four-layer workflow uses 10,000/5/10,000/1,000 ohm m layers
with finite thicknesses of 20/1/19 km. It uses a 250-m inversion mesh and
reports INR conductance for both the known 20-21 km target interval and the
complete 20-40 km lower crust, so conductance remains interpretable when the
continuous INR broadens the thin conductor.

### Width and depth architecture study

```powershell
python scripts/architecture_study.py --study all
python scripts/architecture_study.py --study both
python scripts/architecture_study.py --study depth
python scripts/architecture_study.py --study width
python scripts/architecture_study.py --study grid
```

The controlled depth study fixes every hidden layer at 64 neurons and varies
one to five hidden layers. The controlled width study fixes three hidden
layers and scales the `2:2:1` width pattern from `16-16-8` to `256-256-128`,
including the submitted `128-128-64` architecture. Both studies report data
fit, model recovery and computational cost. The additional interaction grid
tests every combination of 1-5 hidden layers with constant widths of 16, 32,
64 and 128 neurons. It produces data-fit/model-error/time heatmaps and a
20-panel recovered-model figure. `--study all` runs all three experiments;
`--study both` retains only the two controlled one-factor studies.

With the default 10 seeds per architecture, `all` performs 300 fresh INR
inversions (5 depth + 5 width + 20 grid architectures). Use, for example,
`--seeds-per-architecture 3` for an initial screening run.

### Regularization and noise-robustness study

```powershell
python scripts/regularization_noise_robustness.py --device auto
```

The default experiment generates 20 independent Gaussian noise realizations
from the configured clean synthetic model. It runs the submitted INR without
an explicit penalty and fixed Occam regularization weights of 0.1, 1, 10, 100
and 1000. The INR initialization seed is held fixed because initialization
variability is tested separately. Complete lambda-sweep results and a matched-
RMS INR/Occam comparison are both saved. Outputs include noisy- and clean-data
RMS, model RMSE, first-difference roughness, total variation, model variability,
paper-style figures, CSV tables and a compressed NumPy archive.

For a quick smoke test only:

```powershell
python scripts/regularization_noise_robustness.py --noise-realizations 2 --max-epochs 20 --occam-iterations 3
```

## Using another MT dataset

Copy one JSON configuration and CSV file, update the column mapping, mesh,
uncertainties and output settings, then pass the new configuration to any
dataset script:

```powershell
python scripts/inr_synthetic.py --config configs/my_station.json
python scripts/compare_coprod.py --config configs/my_station.json
python scripts/bayesian_inr_coprod.py --config configs/my_station.json
```

The script names select convenient defaults only. The supplied `--config`
controls the actual dataset, so no observation values are hard-coded in the
general inversion library.

## Interpretation of uncertainty

The 100-initialization interval quantifies optimization sensitivity under
fixed data and inversion settings. The MCMC interval is conditional on the 
Gaussian likelihood, stated Gaussian prior, bounds and fixed physical mesh. 
The Bayesian prior is part of posterior inference and is not an INR 
training penalty.
