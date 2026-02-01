"""
Posterior analysis and visualization for Australasian tektite inversion.

Includes summary statistics, corner plots, location maps, hypothesis testing,
and posterior predictive checks.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from scipy import stats
import corner
from typing import Dict, List, Tuple, Any

from src.forward_model import haversine_distance, calculate_distances_and_azimuths


def compute_posterior_summary(
    samples: np.ndarray,
    param_names: List[str],
    credible_interval: float = 0.95,
) -> Dict:
    """Compute posterior summary statistics for each parameter."""
    alpha = 1 - credible_interval
    q_low = alpha / 2 * 100
    q_high = (1 - alpha / 2) * 100

    summary = {}
    for i, name in enumerate(param_names):
        x = samples[:, i]
        try:
            mode_val = float(stats.mode(np.round(x, 2), keepdims=False).mode)
        except Exception:
            mode_val = float(np.median(x))

        summary[name] = {
            "mean": float(np.mean(x)),
            "std": float(np.std(x)),
            "median": float(np.median(x)),
            "mode": mode_val,
            f"ci_{int(credible_interval*100)}_low": float(np.percentile(x, q_low)),
            f"ci_{int(credible_interval*100)}_high": float(np.percentile(x, q_high)),
            "q16": float(np.percentile(x, 16)),
            "q84": float(np.percentile(x, 84)),
        }
    return summary


def plot_corner(
    samples: np.ndarray,
    param_names: List[str],
    truths: List[float] | None = None,
    output_file: str | None = None,
) -> None:
    """Create corner plot of posterior distributions."""
    fig = corner.corner(
        samples,
        labels=param_names,
        truths=truths,
        quantiles=[0.16, 0.5, 0.84],
        show_titles=True,
        title_kwargs={"fontsize": 10},
        smooth=1.0,
        smooth1d=1.0,
    )
    if output_file:
        fig.savefig(output_file, dpi=150, bbox_inches="tight")
        plt.close(fig)
    else:
        plt.close(fig)


def plot_crater_location_posterior(
    samples: np.ndarray,
    lat_idx: int,
    lon_idx: int,
    output_file: str | None = None,
) -> Tuple[float, float]:
    """Plot posterior probability map for crater location. Returns (map_lat, map_lon)."""
    lats = samples[:, lat_idx]
    lons = samples[:, lon_idx]

    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection=ccrs.PlateCarree())
    ax.set_extent([90, 130, 0, 35], crs=ccrs.PlateCarree())

    ax.add_feature(cfeature.LAND, facecolor="lightgray")
    ax.add_feature(cfeature.OCEAN, facecolor="lightblue")
    ax.add_feature(cfeature.COASTLINE, linewidth=0.5)
    ax.add_feature(cfeature.BORDERS, linewidth=0.3, linestyle=":")
    ax.gridlines(draw_labels=True, linewidth=0.3, alpha=0.5)

    H, xedges, yedges = np.histogram2d(
        lons, lats, bins=50, range=[[90, 130], [0, 35]]
    )
    H = H / (np.sum(H) + 1e-300)

    H_sorted = np.sort(H.ravel())[::-1]
    H_cumsum = np.cumsum(H_sorted)
    levels = []
    for ci in [0.95, 0.68, 0.50]:
        idx = np.searchsorted(H_cumsum, ci)
        idx = min(idx, len(H_sorted) - 1)
        levels.append(H_sorted[idx])
    levels = sorted(levels)

    x_centers = (xedges[:-1] + xedges[1:]) / 2
    y_centers = (yedges[:-1] + yedges[1:]) / 2
    X, Y = np.meshgrid(x_centers, y_centers)

    ax.contourf(
        X, Y, H.T, levels=20,
        cmap="YlOrRd", alpha=0.7,
        transform=ccrs.PlateCarree(),
    )
    ax.contour(
        X, Y, H.T, levels=levels,
        colors=["darkred", "red", "orange"],
        linewidths=[2, 1.5, 1],
        transform=ccrs.PlateCarree(),
    )

    candidates = {"Bolaven Plateau": (15.5, 106.5), "Gulf of Tonkin": (19.5, 108.0)}
    for name, (lat, lon) in candidates.items():
        ax.plot(lon, lat, "k^", markersize=10, transform=ccrs.PlateCarree())
        ax.text(lon + 0.5, lat + 0.5, name, fontsize=9, transform=ccrs.PlateCarree())

    # MAP estimate via KDE
    try:
        kde = stats.gaussian_kde(np.vstack([lons, lats]))
        lon_grid = np.linspace(90, 130, 200)
        lat_grid = np.linspace(0, 35, 175)
        LON, LAT = np.meshgrid(lon_grid, lat_grid)
        Z = kde(np.vstack([LON.ravel(), LAT.ravel()])).reshape(LON.shape)
        max_idx = np.unravel_index(np.argmax(Z), Z.shape)
        map_lat, map_lon = float(lat_grid[max_idx[0]]), float(lon_grid[max_idx[1]])
    except Exception:
        map_lat, map_lon = float(np.median(lats)), float(np.median(lons))

    ax.plot(
        map_lon, map_lat, "w*", markersize=15,
        markeredgecolor="k", markeredgewidth=1,
        transform=ccrs.PlateCarree(),
    )

    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], color="orange", lw=1, label="50% credible"),
        Line2D([0], [0], color="red", lw=1.5, label="68% credible"),
        Line2D([0], [0], color="darkred", lw=2, label="95% credible"),
        Line2D([0], [0], marker="*", color="w", markeredgecolor="k",
               markersize=12, lw=0, label="MAP estimate"),
        Line2D([0], [0], marker="^", color="k", lw=0, markersize=8, label="Candidates"),
    ]
    ax.legend(handles=legend_elements, loc="lower right")
    ax.set_title("Posterior Probability Distribution for Crater Location", fontsize=14)

    if output_file:
        plt.savefig(output_file, dpi=200, bbox_inches="tight")
        plt.close(fig)
    else:
        plt.close(fig)

    return map_lat, map_lon


def compute_hypothesis_probabilities(
    samples: np.ndarray,
    lat_idx: int,
    lon_idx: int,
    hypotheses: Dict[str, Tuple[float, float, float]],
) -> Dict[str, float]:
    """
    Compute posterior probability that crater is within radius of each hypothesis.

    hypotheses: {name: (center_lat, center_lon, radius_km)}
    """
    lats = np.asarray(samples[:, lat_idx])
    lons = np.asarray(samples[:, lon_idx])
    n_samples = len(lats)
    probabilities = {}

    for name, (center_lat, center_lon, radius) in hypotheses.items():
        distances, _ = calculate_distances_and_azimuths(
            center_lat, center_lon, lats, lons
        )
        prob = float(np.sum(distances <= radius) / n_samples)
        probabilities[name] = prob

    return probabilities


def posterior_predictive_check(
    samples: np.ndarray,
    param_names: List[str],
    forward_model: Any,
    data: dict,
    n_posterior_samples: int = 100,
    output_file: str | None = None,
) -> None:
    """Compare observed data to predictions from posterior samples."""
    rng = np.random.default_rng(42)
    idx = rng.choice(len(samples), size=min(n_posterior_samples, len(samples)), replace=False)

    predictions_list = []
    for i in idx:
        params = {name: samples[i, j] for j, name in enumerate(param_names)}
        pred = forward_model.predict_all(params, data)
        predictions_list.append(pred)

    dataset_keys = [k for k in data.keys() if k in ["microtektites", "be10", "nickel"]]
    n_datasets = len(dataset_keys)
    if n_datasets == 0:
        return

    fig, axes = plt.subplots(1, n_datasets, figsize=(5 * n_datasets, 5))
    if n_datasets == 1:
        axes = [axes]

    for plot_idx, key in enumerate(dataset_keys):
        ax = axes[plot_idx]
        if key == "microtektites":
            observed = data[key]["concentration"]
            preds = np.array([p[key] for p in predictions_list])
        elif key == "be10":
            observed = data[key]["be10"]
            preds = np.array([p[key] for p in predictions_list])
        elif key == "nickel":
            observed = data[key]["ni_ppm"]
            preds = np.array([p[key] for p in predictions_list])
        else:
            continue

        pred_median = np.median(preds, axis=0)
        pred_low = np.percentile(preds, 16, axis=0)
        pred_high = np.percentile(preds, 84, axis=0)

        ax.errorbar(
            observed, pred_median,
            yerr=[pred_median - pred_low, pred_high - pred_median],
            fmt="o", alpha=0.5, markersize=4,
        )
        lims = [
            min(float(np.min(observed)), float(np.min(pred_median))),
            max(float(np.max(observed)), float(np.max(pred_median))),
        ]
        ax.plot(lims, lims, "k--", lw=1, label="1:1")
        ax.set_xlabel("Observed")
        ax.set_ylabel("Predicted")
        ax.set_title(key.replace("_", " ").title())
        if key in ["microtektites", "be10"]:
            ax.set_xscale("log")
            ax.set_yscale("log")
        ax.legend()

    plt.tight_layout()
    if output_file:
        plt.savefig(output_file, dpi=150, bbox_inches="tight")
        plt.close(fig)
    else:
        plt.close(fig)
