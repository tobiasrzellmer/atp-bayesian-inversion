"""
MCMC sampling for Australasian tektite Bayesian inversion.

Uses emcee affine-invariant ensemble sampler.
"""

import numpy as np
import emcee
import h5py
from pathlib import Path
import logging
from typing import Callable, Tuple
import multiprocessing

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# =============================================================================
# POSTERIOR FUNCTION
# =============================================================================


class Posterior:
    """Posterior probability function for MCMC sampling."""

    def __init__(
        self,
        likelihood: Callable[[dict], float],
        prior: Callable[[dict], float],
        param_names: list[str],
    ):
        self.likelihood = likelihood
        self.prior = prior
        self.param_names = param_names
        self.n_params = len(param_names)

    def array_to_dict(self, theta: np.ndarray) -> dict:
        """Convert parameter array to dictionary."""
        return {name: float(theta[i]) for i, name in enumerate(self.param_names)}

    def __call__(self, theta: np.ndarray) -> float:
        """Compute log-posterior."""
        params = self.array_to_dict(theta)
        log_prior = self.prior(params)
        if not np.isfinite(log_prior):
            return -np.inf
        log_lik = self.likelihood(params)
        if not np.isfinite(log_lik):
            return -np.inf
        return float(log_prior + log_lik)


# =============================================================================
# SAMPLER CONFIGURATION
# =============================================================================


def initialize_walkers(
    n_walkers: int,
    param_ranges: dict,
    param_names: list[str],
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Initialize walker positions as small ball around prior center."""
    rng = rng or np.random.default_rng()
    n_params = len(param_names)
    positions = np.zeros((n_walkers, n_params))

    for i, name in enumerate(param_names):
        pmin, pmax = param_ranges[name]
        center = (pmin + pmax) / 2
        width = (pmax - pmin) / 4
        positions[:, i] = center + width * rng.standard_normal(n_walkers)
        positions[:, i] = np.clip(positions[:, i], pmin * 1.01, pmax * 0.99)

    return positions


def run_mcmc(
    posterior: Posterior,
    n_walkers: int = 64,
    n_steps: int = 5000,
    n_burnin: int = 1000,
    param_ranges: dict | None = None,
    output_file: Path | None = None,
    n_processes: int | None = None,
    rng: np.random.Generator | None = None,
) -> Tuple[np.ndarray, emcee.EnsembleSampler]:
    """Run MCMC sampling with emcee."""
    rng = rng or np.random.default_rng()
    n_params = posterior.n_params
    n_walkers = max(n_walkers, 2 * n_params + 2)

    if param_ranges is None:
        param_ranges = {
            "crater_lat": (5, 30),
            "crater_lon": (95, 120),
            "crater_diameter": (10, 100),
            "impact_angle": (5, 45),
            "impact_azimuth": (270, 360),
            "depth_factor": (0.05, 0.3),
            "log_C0": (-5, 5),
        }

    # Ensure all param names have ranges
    for name in posterior.param_names:
        if name not in param_ranges:
            param_ranges[name] = (-5, 5)  # fallback

    initial_positions = initialize_walkers(
        n_walkers, param_ranges, posterior.param_names, rng
    )

    if n_processes is None:
        n_processes = max(1, multiprocessing.cpu_count() - 1)

    logger.info(f"Running MCMC with {n_walkers} walkers, {n_steps} steps")

    with multiprocessing.Pool(n_processes) as pool:
        sampler = emcee.EnsembleSampler(
            n_walkers, n_params, posterior, pool=pool
        )
        logger.info(f"Running burn-in ({n_burnin} steps)...")
        state = sampler.run_mcmc(initial_positions, n_burnin, progress=True)
        sampler.reset()
        logger.info(f"Running production ({n_steps} steps)...")
        sampler.run_mcmc(state, n_steps, progress=True)

    samples = sampler.get_chain(flat=True)

    if output_file is not None:
        save_mcmc_results(Path(output_file), sampler, posterior.param_names)

    print_diagnostics(sampler, posterior.param_names)

    return samples, sampler


def save_mcmc_results(
    output_file: Path,
    sampler: emcee.EnsembleSampler,
    param_names: list[str],
) -> None:
    """Save MCMC results to HDF5 file."""
    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    with h5py.File(output_file, "w") as f:
        f.create_dataset("chain", data=sampler.get_chain())
        f.create_dataset("log_prob", data=sampler.get_log_prob())
        f.create_dataset("samples", data=sampler.get_chain(flat=True))
        # Store param names as string (h5py attrs have limited string support)
        f.attrs["param_names"] = ",".join(param_names)
        f.attrs["n_walkers"] = sampler.nwalkers
        f.attrs["n_steps"] = sampler.iteration

    logger.info(f"Saved results to {output_file}")


def print_diagnostics(
    sampler: emcee.EnsembleSampler,
    param_names: list[str],
) -> None:
    """Print MCMC diagnostics."""
    print("\n" + "=" * 60)
    print("MCMC DIAGNOSTICS")
    print("=" * 60)

    acc = sampler.acceptance_fraction
    print(f"\nAcceptance fraction: {np.mean(acc):.3f} +/- {np.std(acc):.3f}")
    print("  (Ideal: 0.2-0.5)")

    try:
        tau = sampler.get_autocorr_time(quiet=True)
        print("\nAutocorrelation times:")
        for name, t in zip(param_names, tau):
            print(f"  {name}: {t:.1f}")
        print(f"  Mean: {np.mean(tau):.1f}")
        n_samples = sampler.get_chain(flat=True).shape[0]
        ess = n_samples / np.mean(tau)
        print(f"\nEffective sample size: {ess:.0f}")
        print("  (Target: >1000)")
    except Exception as e:
        print(f"\nAutocorrelation time: Could not estimate ({e})")

    samples = sampler.get_chain(flat=True)
    print("\nParameter summaries (median, 16-84%):")
    for i, name in enumerate(param_names):
        q16, q50, q84 = np.percentile(samples[:, i], [16, 50, 84])
        print(f"  {name}: {q50:.2f} (+{q84-q50:.2f} / -{q50-q16:.2f})")

    print("=" * 60 + "\n")
