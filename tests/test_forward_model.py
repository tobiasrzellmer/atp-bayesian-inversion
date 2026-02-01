"""Integration tests for forward model."""

import numpy as np
import pytest

from src.forward_model import (
    UnifiedForwardModel,
    MicrotektiteConcentrationModel,
    haversine_distance,
)


def test_concentration_decreases_with_distance():
    """Predictions should be positive and radial decay should reduce far-field values."""
    model = MicrotektiteConcentrationModel()
    crater_lat, crater_lon = 15.0, 106.0
    # Points at increasing distance along same azimuth
    obs_lats = np.array([15.0, 16.0, 20.0, 30.0])
    obs_lons = np.array([106.0, 106.0, 106.0, 106.0])

    pred = model.predict(
        crater_lat=crater_lat,
        crater_lon=crater_lon,
        crater_diameter=30.0,
        impact_angle=15.0,
        impact_azimuth=315.0,
        obs_lats=obs_lats,
        obs_lons=obs_lons,
        log_C0=0.0,
    )
    assert np.all(pred > 0)
    # Along same direction, concentration should decrease with distance
    assert pred[0] > pred[2]
    assert pred[2] > pred[3]


def test_unified_forward_model_shapes():
    """Unified model should return predictions matching data shapes."""
    data = {
        "microtektites": {
            "latitude": np.array([15.0, 20.0]),
            "longitude": np.array([106.0, 110.0]),
        },
        "be10": {
            "latitude": np.array([16.0]),
            "longitude": np.array([107.0]),
        },
        "nickel": {
            "latitude": np.array([14.0, 18.0]),
            "longitude": np.array([105.0, 108.0]),
        },
        "muong_nong": {
            "latitude": np.array([15.5]),
            "longitude": np.array([106.5]),
        },
    }
    params = {
        "crater_lat": 15.0,
        "crater_lon": 106.0,
        "crater_diameter": 30.0,
        "impact_angle": 15.0,
        "impact_azimuth": 315.0,
        "depth_factor": 0.1,
        "log_C0": 0.0,
    }
    fm = UnifiedForwardModel()
    pred = fm.predict_all(params, data)

    assert pred["microtektites"].shape == (2,)
    assert pred["be10"].shape == (1,)
    assert pred["nickel"].shape == (2,)
    assert pred["muong_nong"].shape == (1,)
    assert np.all(pred["muong_nong"] >= 0) and np.all(pred["muong_nong"] <= 1)
