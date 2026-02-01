#!/usr/bin/env python3
"""
main.py - Complete Bayesian inversion workflow for Australasian tektite source crater.

Usage:
    python main.py           # Full run
    python main.py --quick   # Short development run
"""

import argparse
import numpy as np
import h5py
import yaml
from pathlib import Path
import logging

from src.data_compilation import create_unified_database
from src.forward_model import UnifiedForwardModel
from src.likelihood import CombinedLikelihood
from src.priors import Priors
from src.mcmc_runner import Posterior, run_mcmc
from src.diagnostics import check_convergence, plot_diagnostics
from src.analysis import (
    compute_posterior_summary,
    plot_corner,
    plot_crater_location_posterior,
    compute_hypothesis_probabilities,
    posterior_predictive_check,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_data_from_hdf5(data_path: Path) -> dict:
    """Load HDF5 database into dict format expected by forward model and likelihood."""
    data = {}
    with h5py.File(data_path, "r") as f:
        if "microtektites" in f:
            g = f["microtektites"]
            data["microtektites"] = {
                "latitude": np.array(g["latitude"]),
                "longitude": np.array(g["longitude"]),
                "concentration": np.array(g["concentration"]),
                "concentration_error": np.array(g["concentration_error"]),
            }
        if "be10" in f:
            g = f["be10"]
            data["be10"] = {
                "latitude": np.array(g["latitude"]),
                "longitude": np.array(g["longitude"]),
                "be10": np.array(g["be10"]),
                "be10_error": np.array(g["be10_error"]),
            }
        if "nickel" in f:
            g = f["nickel"]
            data["nickel"] = {
                "latitude": np.array(g["latitude"]),
                "longitude": np.array(g["longitude"]),
                "ni_ppm": np.array(g["ni_ppm"]),
                "ni_error": np.array(g["ni_error"]),
            }
        if "muong_nong" in f:
            g = f["muong_nong"]
            data["muong_nong"] = {
                "latitude": np.array(g["latitude"]),
                "longitude": np.array(g["longitude"]),
            }
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description="Australasian tektite Bayesian inversion")
    parser.add_argument("--quick", action="store_true", help="Short run for development")
    args = parser.parse_args()

    if args.quick:
        n_walkers = 16
        n_steps = 200
        n_burnin = 100
        logger.info("Quick mode: reduced MCMC steps")
    else:
        n_walkers = 64
        n_steps = 5000
        n_burnin = 1000

    config = {
        "data_file": Path("data/processed/tektite_database.hdf5"),
        "output_dir": Path("results"),
        "n_walkers": n_walkers,
        "n_steps": n_steps,
        "n_burnin": n_burnin,
        "random_seed": 42,
    }

    config["output_dir"].mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(config["random_seed"])

    param_names = [
        "crater_lat",
        "crater_lon",
        "crater_diameter",
        "impact_angle",
        "impact_azimuth",
        "depth_factor",
        "log_C0",
    ]

    param_ranges = {
        "crater_lat": (10, 25),
        "crater_lon": (100, 115),
        "crater_diameter": (15, 50),
        "impact_angle": (5, 30),
        "impact_azimuth": (290, 350),
        "depth_factor": (0.08, 0.2),
        "log_C0": (-2, 2),
    }

    # Step 1: Data compilation
    logger.info("Step 1: Compiling data...")
    if not config["data_file"].exists():
        create_unified_database(config["data_file"])

    data = load_data_from_hdf5(config["data_file"])
    logger.info(f"  Loaded {len(data)} datasets")

    # Step 2: Build model components
    logger.info("Step 2: Building model components...")
    forward_model = UnifiedForwardModel()
    likelihood = CombinedLikelihood(forward_model, data)
    prior = Priors()
    posterior = Posterior(likelihood, prior, param_names)
    logger.info("  Model components ready")

    # Step 3: Run MCMC
    logger.info("Step 3: Running MCMC...")
    samples, sampler = run_mcmc(
        posterior=posterior,
        n_walkers=config["n_walkers"],
        n_steps=config["n_steps"],
        n_burnin=config["n_burnin"],
        param_ranges=param_ranges,
        output_file=config["output_dir"] / "mcmc_results.hdf5",
        rng=rng,
    )

    # Step 4: Check convergence
    logger.info("Step 4: Checking convergence...")
    chain = sampler.get_chain()
    converged, diagnostics = check_convergence(samples, chain, param_names)

    if not converged:
        logger.warning("MCMC may not have converged! Check diagnostics.")
    else:
        logger.info("  Convergence diagnostics passed")

    # Save diagnostics (convert to serializable format)
    diag_serializable = {}
    for k, v in diagnostics.items():
        diag_serializable[k] = {kk: float(vv) if isinstance(vv, (np.floating, np.integer)) else vv
                               for kk, vv in v.items()}
    with open(config["output_dir"] / "diagnostics.yaml", "w") as f:
        yaml.dump(diag_serializable, f)

    plot_diagnostics(
        samples, param_names, chain,
        output_file=str(config["output_dir"] / "diagnostic_plots.png"),
    )

    # Step 5: Analyze posterior
    logger.info("Step 5: Analyzing posterior...")
    summary = compute_posterior_summary(samples, param_names)

    print("\nPosterior Summary:")
    print("=" * 60)
    for name, s in summary.items():
        print(f"{name}:")
        print(f"  Median: {s['median']:.2f}")
        print(f"  68% CI: [{s['q16']:.2f}, {s['q84']:.2f}]")
        print(f"  95% CI: [{s['ci_95_low']:.2f}, {s['ci_95_high']:.2f}]")

    with open(config["output_dir"] / "posterior_summary.yaml", "w") as f:
        yaml.dump({k: {kk: float(vv) if isinstance(vv, np.floating) else vv
                      for kk, vv in v.items()} for k, v in summary.items()}, f)

    plot_corner(
        samples, param_names,
        output_file=str(config["output_dir"] / "corner_plot.png"),
    )

    lat_idx = param_names.index("crater_lat")
    lon_idx = param_names.index("crater_lon")

    map_lat, map_lon = plot_crater_location_posterior(
        samples, lat_idx, lon_idx,
        output_file=str(config["output_dir"] / "location_posterior.png"),
    )
    print(f"\nMAP estimate: {map_lat:.2f} N, {map_lon:.2f} E")

    # Step 6: Hypothesis testing
    logger.info("Step 6: Computing hypothesis probabilities...")
    hypotheses = {
        "Bolaven Plateau": (15.5, 106.5, 100),
        "Gulf of Tonkin": (19.5, 108.0, 150),
        "Badain Jaran": (40.0, 100.0, 200),
    }
    probs = compute_hypothesis_probabilities(samples, lat_idx, lon_idx, hypotheses)

    print("\nHypothesis Probabilities:")
    print("=" * 60)
    for name, prob in probs.items():
        print(f"  {name}: {prob:.1%}")

    # Step 7: Posterior predictive check
    logger.info("Step 7: Posterior predictive check...")
    posterior_predictive_check(
        samples, param_names, forward_model, data,
        n_posterior_samples=min(50, len(samples)),
        output_file=str(config["output_dir"] / "ppc_plot.png"),
    )

    logger.info("Analysis complete!")
    logger.info(f"Results saved to {config['output_dir']}")


if __name__ == "__main__":
    main()
