"""Unit tests for geometry utilities."""

import numpy as np
import pytest

from src.forward_model import (
    haversine_distance,
    calculate_azimuth,
    calculate_distances_and_azimuths,
    calculate_angular_offset,
)


def test_haversine_equator_to_pole():
    """Equator to pole should be ~10004 km (1/4 of Earth circumference)."""
    d = haversine_distance(0, 0, 90, 0)
    assert 10000 < d < 10010


def test_haversine_same_point():
    """Distance from point to itself should be 0."""
    d = haversine_distance(15.5, 106.5, 15.5, 106.5)
    assert d < 0.001


def test_haversine_symmetric():
    """Distance should be symmetric."""
    d1 = haversine_distance(0, 0, 15, 100)
    d2 = haversine_distance(15, 100, 0, 0)
    assert abs(d1 - d2) < 0.001


def test_calculate_azimuth_north():
    """Bearing from equator to North Pole should be 0 (or 360)."""
    a = calculate_azimuth(0, 0, 1, 0)
    assert a < 1 or a > 359


def test_calculate_azimuth_east():
    """Bearing along equator eastward should be ~90."""
    a = calculate_azimuth(0, 0, 0, 1)
    assert 89 < a < 91


def test_calculate_distances_and_azimuths_vectorized():
    """Vectorized function should return correct shapes."""
    crater_lat, crater_lon = 15.0, 106.0
    obs_lats = np.array([15.0, 20.0, 10.0])
    obs_lons = np.array([106.0, 110.0, 100.0])

    distances, azimuths = calculate_distances_and_azimuths(
        crater_lat, crater_lon, obs_lats, obs_lons
    )

    assert distances.shape == (3,)
    assert azimuths.shape == (3,)
    assert distances[0] < 1  # Same point
    assert distances[1] > 0 and distances[2] > 0


def test_calculate_angular_offset_downrange():
    """Point in downrange direction (opposite to impact) should have offset 0."""
    # Impact from NW (315), downrange is SE (135)
    # Azimuth to point SE is 135
    offset = calculate_angular_offset(135, 315)
    assert offset < 1


def test_calculate_angular_offset_uprange():
    """Point uprange should have offset ~180."""
    # Impact from NW (315), uprange is NW (315)
    offset = calculate_angular_offset(315, 315)
    assert 179 < offset < 181
