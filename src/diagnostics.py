"""
MCMC convergence diagnostics.

Provides R-hat, ESS, trace plots, and convergence checks.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for headless use
import matplotlib.pyplot as plt
from typing import List, Tuple


def compute_rhat(chains: np.ndarray) -> float:
    """
    Compute Gelman-Rubin R-hat statistic.

    Parameters
    ----------
    chains : array
        Shape (n_chains, n_samples)

    Returns
    -------
    float
        R-hat value (should be < 1.01 for convergence)
    """
    n_chains, n_samples = chains.shape
    if n_samples < 2:
        return np.inf

    chain_means = np.mean(chains, axis=1)
    B = n_samples * np.var(chain_means, ddof=1)
    W = np.mean(np.var(chains, axis=1, ddof=1))
    if W < 1e-300:
        return np.inf
    V_hat = (1 - 1 / n_samples) * W + (1 / n_samples) * B
    return float(np.sqrt(V_hat / W))


def compute_ess(samples: np.ndarray) -> float:
    """
    Compute effective sample size using autocorrelation.

    Parameters
    ----------
    samples : array
        1D array of samples

    Returns
    -------
    float
        Effective sample size
    """
    n = len(samples)
    if n < 4:
        return 0.0

    centered = samples - np.mean(samples)
    acf = np.correlate(centered, centered, mode="full")
    acf = acf[n - 1 :] / (acf[n - 1] + 1e-300)

    tau = 1.0
    for k in range(1, min(n // 2, 500)):
        if k + 1 < len(acf) and acf[k] + acf[k + 1] > 0:
            tau += 2 * acf[k]
        else:
            break

    return n / max(tau, 0.01)


def plot_diagnostics(
    samples: np.ndarray,
    param_names: List[str],
    chain: np.ndarray | None = None,
    output_file: str | None = None,
) -> None:
    """
    Generate diagnostic plots: trace, histogram, ACF per parameter.
    """
    n_params = len(param_names)
    fig, axes = plt.subplots(n_params, 3, figsize=(15, 3 * n_params))
    if n_params == 1:
        axes = axes.reshape(1, -1)

    for i, name in enumerate(param_names):
        if chain is not None:
            ax = axes[i, 0]
            n_plot = min(10, chain.shape[0])
            for j in range(n_plot):
                ax.plot(chain[j, :, i], alpha=0.3, lw=0.5)
            ax.set_ylabel(name)
            ax.set_xlabel("Step")
            ax.set_title(f"Trace: {name}")

        ax = axes[i, 1]
        ax.hist(samples[:, i], bins=50, density=True, alpha=0.7)
        ax.axvline(np.median(samples[:, i]), color="r", linestyle="--", label="Median")
        q16, q84 = np.percentile(samples[:, i], [16, 84])
        ax.axvline(q16, color="r", linestyle=":", alpha=0.5)
        ax.axvline(q84, color="r", linestyle=":", alpha=0.5)
        ax.set_xlabel(name)
        ax.set_title(f"Posterior: {name}")
        ax.legend(fontsize=8)

        ax = axes[i, 2]
        max_lag = min(100, len(samples[:, i]) // 10)
        centered = samples[:, i] - np.mean(samples[:, i])
        acf = np.correlate(centered, centered, mode="full")
        acf = acf[len(acf) // 2 :][:max_lag] / (acf[len(acf) // 2] + 1e-300)
        ax.bar(range(len(acf)), acf, width=1, alpha=0.7)
        ax.axhline(0, color="k", linestyle="-", lw=0.5)
        ax.axhline(0.05, color="r", linestyle="--", lw=0.5)
        ax.axhline(-0.05, color="r", linestyle="--", lw=0.5)
        ax.set_xlabel("Lag")
        ax.set_ylabel("ACF")
        ax.set_title(f"Autocorrelation: {name}")

    plt.tight_layout()

    if output_file:
        plt.savefig(output_file, dpi=150, bbox_inches="tight")
        plt.close()
    else:
        plt.close()


def check_convergence(
    samples: np.ndarray,
    chain: np.ndarray,
    param_names: List[str],
) -> Tuple[bool, dict]:
    """
    Check if MCMC has converged.

    Returns
    -------
    converged : bool
        True if R-hat < 1.01 and ESS > 400 for all params
    diagnostics : dict
        Per-parameter diagnostic values
    """
    n_params = len(param_names)
    diagnostics = {}
    all_passed = True

    for i, name in enumerate(param_names):
        walker_chains = chain[:, :, i]
        rhat = compute_rhat(walker_chains)
        ess = compute_ess(samples[:, i])

        rhat_ok = rhat < 1.01
        ess_ok = ess > 400

        diagnostics[name] = {
            "rhat": rhat,
            "ess": ess,
            "rhat_ok": rhat_ok,
            "ess_ok": ess_ok,
        }

        if not (rhat_ok and ess_ok):
            all_passed = False

    return all_passed, diagnostics
