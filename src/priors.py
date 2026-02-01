"""
Prior distributions for Australasian tektite Bayesian inversion.

Weakly informative priors that constrain parameters to physically reasonable ranges.
"""

import numpy as np
import scipy.stats as stats
from scipy.special import i0


class Priors:
    """Prior distributions for all model parameters."""

    def __init__(self):
        self.crater_lat_prior = stats.uniform(loc=5, scale=25)  # 5-30 N
        self.crater_lon_prior = stats.uniform(loc=95, scale=25)  # 95-120 E
        self.crater_diameter_prior = stats.lognorm(s=0.5, scale=np.exp(np.log(30)))
        self.depth_factor_prior = stats.uniform(loc=0.05, scale=0.25)  # 0.05-0.30
        self.log_C0_prior = stats.norm(loc=0, scale=2)
        self.azimuth_prior_mu = np.radians(315)
        self.azimuth_prior_kappa = 2.0

    def log_prior_angle(self, theta: float) -> float:
        """Log-prior for impact angle. Sin(2*theta) with preference for low angles."""
        if theta < 1 or theta > 89:
            return -np.inf
        geometric = np.sin(np.radians(2 * theta))
        evidence = np.exp(-((theta - 10) ** 2) / (2 * 15**2))
        return float(np.log(geometric * evidence + 1e-300))

    def log_prior_azimuth(self, psi: float) -> float:
        """Log-prior for impact azimuth (von Mises)."""
        psi_rad = np.radians(psi)
        log_p = self.azimuth_prior_kappa * np.cos(psi_rad - self.azimuth_prior_mu)
        log_p -= np.log(2 * np.pi * i0(self.azimuth_prior_kappa))
        return float(log_p)

    def __call__(self, params: dict) -> float:
        """Compute total log-prior."""
        log_prior = 0.0

        lat = params["crater_lat"]
        lon = params["crater_lon"]
        if not (5 <= lat <= 30 and 95 <= lon <= 120):
            return -np.inf

        log_prior += self.crater_lat_prior.logpdf(lat)
        log_prior += self.crater_lon_prior.logpdf(lon)

        D = params["crater_diameter"]
        if D < 5 or D > 200:
            return -np.inf
        log_prior += self.crater_diameter_prior.logpdf(D)

        theta = params["impact_angle"]
        log_prior += self.log_prior_angle(theta)

        psi = params["impact_azimuth"]
        log_prior += self.log_prior_azimuth(psi)

        fd = params.get("depth_factor", 0.1)
        if not (0.05 <= fd <= 0.3):
            return -np.inf
        log_prior += self.depth_factor_prior.logpdf(fd)

        log_C0 = params.get("log_C0", 0.0)
        if not (-10 <= log_C0 <= 10):
            return -np.inf
        log_prior += self.log_C0_prior.logpdf(log_C0)

        return float(log_prior)
