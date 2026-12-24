# ResearchPaper
Go through this link for detailed report of this work in Geophysical Prospecting Journal: https://doi.org/10.1111/1365-2478.70295

# ResearchWork

This repository contains python codes, datasets, numerical experiments and results related to MT1D inversion using Implicit Neural Representation (INR).

## Projects

### [Implicit Neural Representation for 1-D Magnetotelluric Inversion](./MT1D_INR)

A modular Python framework for one-dimensional magnetotelluric inversion using Implicit Neural Representations (INR), with conventional Occam inversion for comparison.

The project includes:

- Synthetic and COPROD field-data inversion
- INR and conventional Occam inversion
- Equal-target data and model comparisons
- Residual and RMS convergence analysis
- Performance metrics and computational-cost evaluation
- Optimization-stability analysis using 100 random initializations
- Bayesian posterior uncertainty quantification using MCMC
- INR architecture studies covering network depth and width
- Thin-conductor resistivity–thickness equivalence analysis
- Output figures, plots and numerical results

For installation instructions, available scripts and execution commands, see the complete [MT1D_INR project README](./MT1D_INR/README.md).
