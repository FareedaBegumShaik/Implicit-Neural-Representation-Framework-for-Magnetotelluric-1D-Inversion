"""Run physical-model MCMC initialized from a fresh COPROD Occam solution."""
from _cli import posterior
if __name__ == "__main__":
    posterior("coprod", "occam")
