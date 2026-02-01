"""
Combined likelihood function for Australasian tektite Bayesian inversion.

Each dataset contributes independently to the total log-likelihood.
"""

import numpy as np
from typing import Any

# Type hint for forward model - avoid circular import
# from src.forward_model import UnifiedForwardModel


class CombinedLikelihood:
    """Combined likelihood function for all datasets."""

    def __init__(
        self,
        forward_model: Any,
        data: dict,
        weights: dict | None = None,
    ):
        self.forward_model = forward_model
        self.data = data
        self.weights = weights or {
            "microtektites": 1.0,
            "be10": 1.0,
            "nickel": 1.0,
            "muong_nong": 1.0,
        }

    def log_likelihood_microtektites(self, predictions: np.ndarray) -> float:
        """Log-likelihood for microtektite concentrations. Uses log-normal."""
        observed = self.data["microtektites"]["concentration"]
        errors = self.data["microtektites"]["concentration_error"]

        log_obs = np.log(np.maximum(observed, 1e-300))
        log_pred = np.log(np.maximum(predictions, 1e-300))

        log_errors = errors / np.maximum(observed, 1e-300)
        log_errors = np.maximum(log_errors, 0.1)

        chi2 = np.sum(((log_obs - log_pred) / log_errors) ** 2)
        return -0.5 * chi2

    def log_likelihood_be10(self, predictions: np.ndarray) -> float:
        """Log-likelihood for 10Be data. Uses log-normal."""
        observed = self.data["be10"]["be10"]
        errors = self.data["be10"]["be10_error"]

        log_obs = np.log(observed)
        log_pred = np.log(np.maximum(predictions, 1e6))
        log_errors = errors / observed
        log_errors = np.maximum(log_errors, 0.01)

        chi2 = np.sum(((log_obs - log_pred) / log_errors) ** 2)
        return -0.5 * chi2

    def log_likelihood_nickel(self, predictions: np.ndarray) -> float:
        """Log-likelihood for Ni data. Uses Gaussian."""
        observed = self.data["nickel"]["ni_ppm"]
        errors = self.data["nickel"]["ni_error"]

        chi2 = np.sum(((observed - predictions) / np.maximum(errors, 0.1)) ** 2)
        return -0.5 * chi2

    def log_likelihood_muong_nong(self, predictions: np.ndarray) -> float:
        """Log-likelihood for Muong Nong presence. Uses Bernoulli."""
        p = np.clip(predictions, 1e-300, 1 - 1e-300)
        return float(np.sum(np.log(p)))

    def __call__(self, params: dict) -> float:
        """Compute total log-likelihood."""
        predictions = self.forward_model.predict_all(params, self.data)
        total_log_lik = 0.0

        if "microtektites" in predictions:
            ll = self.log_likelihood_microtektites(predictions["microtektites"])
            total_log_lik += self.weights["microtektites"] * ll

        if "be10" in predictions:
            ll = self.log_likelihood_be10(predictions["be10"])
            total_log_lik += self.weights["be10"] * ll

        if "nickel" in predictions:
            ll = self.log_likelihood_nickel(predictions["nickel"])
            total_log_lik += self.weights["nickel"] * ll

        if "muong_nong" in predictions:
            ll = self.log_likelihood_muong_nong(predictions["muong_nong"])
            total_log_lik += self.weights["muong_nong"] * ll

        return total_log_lik
