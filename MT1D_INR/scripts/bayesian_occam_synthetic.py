"""Run physical-model MCMC initialized from a fresh synthetic Occam solution."""
from _cli import posterior
if __name__ == "__main__":
    posterior("synthetic", "occam")

