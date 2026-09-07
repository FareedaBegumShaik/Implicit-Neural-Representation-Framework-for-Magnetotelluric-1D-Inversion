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
- Equivalence test: A 3-layer model case study with the middle conductive layer and 
obtained identical inverted model with different resistivity and thickness values because
of the nearly similar longitudinal conductance of the middle conductive layer.
- Bayesian MCMC and 100-seed initialization: These are intentionally a separate command because these are more 
expensive and its samples describe posterior uncertainty and optimization stability. It creates posterior 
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
Increase burn-in and production steps when diagnostics report `NOT_CONVERGED`.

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

### Conductance-equivalence experiment

```powershell
python scripts/equivalence_test.py
```

This preserves the experiment-specific `1-64-64-32-1` INR and plots both true
model, recovered model, observed data with error bars and recovered fits, pearson 
parameter correlation, conductance trade-off, parameter histograms and convergence.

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
