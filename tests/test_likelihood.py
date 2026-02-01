"""Tests for likelihood function."""

import numpy as np

from src.forward_model import UnifiedForwardModel
from src.likelihood import CombinedLikelihood


def test_likelihood_increases_with_better_fit():
    """Likelihood should increase when predictions match data better."""
    data = {
        "microtektites": {
            "latitude": np.array([15.0]),
            "longitude": np.array([106.0]),
            "concentration": np.array([10.0]),
            "concentration_error": np.array([2.0]),
        },
        "be10": {
            "latitude": np.array([16.0]),
            "longitude": np.array([107.0]),
            "be10": np.array([2e8]),
            "be10_error": np.array([0.2e8]),
        },
        "nickel": {
            "latitude": np.array([15.0]),
            "longitude": np.array([106.0]),
            "ni_ppm": np.array([50.0]),
            "ni_error": np.array([5.0]),
        },
        "muong_nong": {
            "latitude": np.array([15.5]),
            "longitude": np.array([106.5]),
        },
    }
    fm = UnifiedForwardModel()
    likelihood = CombinedLikelihood(fm, data)

    # Bad params (far from data)
    params_bad = {
        "crater_lat": 5.0,
        "crater_lon": 95.0,
        "crater_diameter": 10.0,
        "impact_angle": 45.0,
        "impact_azimuth": 270.0,
        "depth_factor": 0.1,
        "log_C0": -5.0,
    }
    ll_bad = likelihood(params_bad)

    # Reasonable params (near Indochina)
    params_good = {
        "crater_lat": 15.0,
        "crater_lon": 106.0,
        "crater_diameter": 30.0,
        "impact_angle": 15.0,
        "impact_azimuth": 315.0,
        "depth_factor": 0.1,
        "log_C0": 2.0,
    }
    ll_good = likelihood(params_good)

    assert np.isfinite(ll_bad)
    assert np.isfinite(ll_good)
    assert ll_good > ll_bad


def test_likelihood_returns_finite():
    """Likelihood should return finite values for valid params."""
    data = {
        "microtektites": {
            "latitude": np.array([15.0]),
            "longitude": np.array([106.0]),
            "concentration": np.array([10.0]),
            "concentration_error": np.array([2.0]),
        },
        "be10": {
            "latitude": np.array([16.0]),
            "longitude": np.array([107.0]),
            "be10": np.array([2e8]),
            "be10_error": np.array([0.2e8]),
        },
        "nickel": {
            "latitude": np.array([15.0]),
            "longitude": np.array([106.0]),
            "ni_ppm": np.array([50.0]),
            "ni_error": np.array([5.0]),
        },
        "muong_nong": {
            "latitude": np.array([15.5]),
            "longitude": np.array([106.5]),
        },
    }
    fm = UnifiedForwardModel()
    likelihood = CombinedLikelihood(fm, data)
    params = {
        "crater_lat": 15.0,
        "crater_lon": 106.0,
        "crater_diameter": 30.0,
        "impact_angle": 15.0,
        "impact_azimuth": 315.0,
        "depth_factor": 0.1,
        "log_C0": 0.0,
    }
    ll = likelihood(params)
    assert np.isfinite(ll)
