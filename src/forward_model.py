"""
Forward model for Australasian tektite source crater inversion.

Includes:
- Geometry utilities (haversine, azimuth, vectorized distances)
- Microtektite concentration model
- Be10 model
- Nickel model
- Muong Nong model
- Unified forward model
"""

import numpy as np
from typing import Tuple


# =============================================================================
# GEOMETRY UTILITIES
# =============================================================================

def haversine_distance(
    lat1: float, lon1: float,
    lat2: float, lon2: float,
    R: float = 6371.0
) -> float:
    """
    Calculate great-circle distance between two points.

    Parameters
    ----------
    lat1, lon1 : float
        First point coordinates (degrees)
    lat2, lon2 : float
        Second point coordinates (degrees)
    R : float
        Earth radius (km)

    Returns
    -------
    float
        Distance in km
    """
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lon2 - lon1)

    a = np.sin(dphi/2)**2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda/2)**2
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))

    return R * c


def calculate_azimuth(
    lat1: float, lon1: float,
    lat2: float, lon2: float
) -> float:
    """
    Calculate initial bearing from point 1 to point 2.

    Returns azimuth in degrees (0-360, clockwise from North).
    """
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dlambda = np.radians(lon2 - lon1)

    x = np.sin(dlambda) * np.cos(phi2)
    y = np.cos(phi1) * np.sin(phi2) - np.sin(phi1) * np.cos(phi2) * np.cos(dlambda)

    theta = np.arctan2(x, y)

    return (np.degrees(theta) + 360) % 360


def calculate_angular_offset(
    azimuth_to_point: float,
    impact_azimuth: float
) -> float:
    """
    Calculate angular offset between point direction and downrange direction.

    The "downrange" direction is opposite to the impact azimuth
    (if impactor came from NW, downrange is to SE).

    Parameters
    ----------
    azimuth_to_point : float
        Azimuth from crater to observation point (degrees)
    impact_azimuth : float
        Direction impactor came FROM (degrees)

    Returns
    -------
    float
        Angular offset in degrees (0 = directly downrange, 180 = uprange)
    """
    downrange_azimuth = (impact_azimuth + 180) % 360
    offset = abs(azimuth_to_point - downrange_azimuth)
    if offset > 180:
        offset = 360 - offset
    return offset


def calculate_distances_and_azimuths(
    crater_lat: float,
    crater_lon: float,
    obs_lats: np.ndarray,
    obs_lons: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Calculate distances and azimuths for multiple observation points.

    Parameters
    ----------
    crater_lat, crater_lon : float
        Crater coordinates
    obs_lats, obs_lons : array
        Observation point coordinates

    Returns
    -------
    distances : array
        Distances from crater to each point (km)
    azimuths : array
        Azimuths from crater to each point (degrees)
    """
    phi_c = np.radians(crater_lat)
    lambda_c = np.radians(crater_lon)
    phi_obs = np.radians(np.asarray(obs_lats))
    lambda_obs = np.radians(np.asarray(obs_lons))

    dphi = phi_obs - phi_c
    dlambda = lambda_obs - lambda_c

    a = np.sin(dphi/2)**2 + np.cos(phi_c) * np.cos(phi_obs) * np.sin(dlambda/2)**2
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
    distances = 6371.0 * c

    x = np.sin(dlambda) * np.cos(phi_obs)
    y = np.cos(phi_c) * np.sin(phi_obs) - np.sin(phi_c) * np.cos(phi_obs) * np.cos(dlambda)
    azimuths = (np.degrees(np.arctan2(x, y)) + 360) % 360

    return distances, azimuths


# =============================================================================
# MICROTEKTITE CONCENTRATION MODEL
# =============================================================================


class MicrotektiteConcentrationModel:
    """Forward model for microtektite concentration."""

    def __init__(
        self,
        decay_type: str = "exponential",
        include_asymmetry: bool = True,
    ):
        self.decay_type = decay_type
        self.include_asymmetry = include_asymmetry
        self.k_decay = 100.0
        self.n_power = 2.5
        self.A_max = 3.0
        self.theta_ref = 45.0

    def radial_decay(self, r: np.ndarray, D_crater: float) -> np.ndarray:
        if self.decay_type == "exponential":
            r0 = self.k_decay * D_crater
            return np.exp(-r / r0)
        elif self.decay_type == "power_law":
            r_safe = np.maximum(r, D_crater)
            r_ref = 2 * D_crater
            return (r_ref / r_safe) ** self.n_power
        else:
            raise ValueError(f"Unknown decay type: {self.decay_type}")

    def angular_modulation(self, alpha: np.ndarray, theta: float) -> np.ndarray:
        if not self.include_asymmetry:
            return np.ones_like(alpha)
        if theta >= self.theta_ref:
            return np.ones_like(alpha)
        A = self.A_max * (1 - theta / self.theta_ref)
        alpha_rad = np.radians(alpha)
        modulation = 1 + A * np.cos(alpha_rad)
        return np.maximum(modulation, 0.01)

    def predict(
        self,
        crater_lat: float,
        crater_lon: float,
        crater_diameter: float,
        impact_angle: float,
        impact_azimuth: float,
        obs_lats: np.ndarray,
        obs_lons: np.ndarray,
        log_C0: float = 0.0,
    ) -> np.ndarray:
        distances, azimuths = calculate_distances_and_azimuths(
            crater_lat, crater_lon, obs_lats, obs_lons
        )
        downrange_azimuth = (impact_azimuth + 180) % 360
        alpha = np.abs(azimuths - downrange_azimuth)
        alpha = np.where(alpha > 180, 360 - alpha, alpha)

        f_radial = self.radial_decay(distances, crater_diameter)
        f_angular = self.angular_modulation(alpha, impact_angle)
        C0 = np.exp(log_C0)
        concentrations = C0 * f_radial * f_angular
        return concentrations


# =============================================================================
# BE10 MODEL
# =============================================================================


class Be10Model:
    """Forward model for 10Be concentration in tektites."""

    def __init__(self):
        self.be10_surface = 5e8
        self.be10_deep = 1e7
        self.decay_depth = 2.0
        self.Z = 2.7

    def soil_be10_profile(self, depth: np.ndarray) -> np.ndarray:
        return self.be10_deep + (self.be10_surface - self.be10_deep) * np.exp(
            -np.asarray(depth) / self.decay_depth
        )

    def excavation_depth(
        self,
        distance: float,
        crater_diameter: float,
        depth_factor: float = 0.1,
    ) -> float:
        R_c = crater_diameter / 2
        d_max = depth_factor * crater_diameter * 1000
        R_exc = 1.5 * R_c

        if distance < R_c:
            return d_max / 2
        elif distance > R_exc * 5:
            return 0.1
        else:
            x = (distance - R_c) / (R_exc * 5 - R_c)
            return float(d_max * (1 - x**self.Z))

    def predict(
        self,
        crater_lat: float,
        crater_lon: float,
        crater_diameter: float,
        depth_factor: float,
        obs_lats: np.ndarray,
        obs_lons: np.ndarray,
    ) -> np.ndarray:
        distances, _ = calculate_distances_and_azimuths(
            crater_lat, crater_lon, obs_lats, obs_lons
        )
        source_depths = np.array(
            [
                self.excavation_depth(d, crater_diameter, depth_factor)
                for d in distances
            ]
        )
        return self.soil_be10_profile(source_depths)


# =============================================================================
# NICKEL MODEL
# =============================================================================


class NickelModel:
    """Forward model for Ni contamination in tektites."""

    def __init__(self):
        self.ni_target = 20.0
        self.ni_projectile = 10000.0
        self.r_contam = 500.0

    def projectile_fraction(
        self,
        distance: float,
        crater_diameter: float,
        impact_angle: float,
    ) -> float:
        r_scale = self.r_contam * (crater_diameter / 20)
        f_base = np.exp(-distance / r_scale)
        angle_factor = 1.0 + 0.5 * (45 - impact_angle) / 45
        angle_factor = float(np.clip(angle_factor, 0.5, 2.0))
        return f_base * angle_factor * 0.01

    def predict(
        self,
        crater_lat: float,
        crater_lon: float,
        crater_diameter: float,
        impact_angle: float,
        obs_lats: np.ndarray,
        obs_lons: np.ndarray,
    ) -> np.ndarray:
        distances, _ = calculate_distances_and_azimuths(
            crater_lat, crater_lon, obs_lats, obs_lons
        )
        f_proj = np.array(
            [
                self.projectile_fraction(d, crater_diameter, impact_angle)
                for d in distances
            ]
        )
        ni = (1 - f_proj) * self.ni_target + f_proj * self.ni_projectile
        return ni


# =============================================================================
# MUONG NONG MODEL
# =============================================================================


class MuongNongModel:
    """Model for Muong Nong tektite occurrence probability."""

    def __init__(self):
        self.r_max = 300.0
        self.r_sigma = 50.0

    def probability(self, distance: float) -> float:
        x = (distance - self.r_max) / self.r_sigma
        return float(1 / (1 + np.exp(x)))

    def predict(
        self,
        crater_lat: float,
        crater_lon: float,
        obs_lats: np.ndarray,
        obs_lons: np.ndarray,
    ) -> np.ndarray:
        distances, _ = calculate_distances_and_azimuths(
            crater_lat, crater_lon, obs_lats, obs_lons
        )
        return np.array([self.probability(d) for d in distances])


# =============================================================================
# UNIFIED FORWARD MODEL
# =============================================================================


class UnifiedForwardModel:
    """Unified forward model combining all sub-models."""

    def __init__(self):
        self.concentration_model = MicrotektiteConcentrationModel()
        self.be10_model = Be10Model()
        self.nickel_model = NickelModel()
        self.muong_nong_model = MuongNongModel()

    def predict_all(self, params: dict, data: dict) -> dict:
        predictions = {}

        if "microtektites" in data:
            d = data["microtektites"]
            predictions["microtektites"] = self.concentration_model.predict(
                crater_lat=params["crater_lat"],
                crater_lon=params["crater_lon"],
                crater_diameter=params["crater_diameter"],
                impact_angle=params["impact_angle"],
                impact_azimuth=params["impact_azimuth"],
                obs_lats=d["latitude"],
                obs_lons=d["longitude"],
                log_C0=params.get("log_C0", 0),
            )

        if "be10" in data:
            d = data["be10"]
            predictions["be10"] = self.be10_model.predict(
                crater_lat=params["crater_lat"],
                crater_lon=params["crater_lon"],
                crater_diameter=params["crater_diameter"],
                depth_factor=params.get("depth_factor", 0.1),
                obs_lats=d["latitude"],
                obs_lons=d["longitude"],
            )

        if "nickel" in data:
            d = data["nickel"]
            predictions["nickel"] = self.nickel_model.predict(
                crater_lat=params["crater_lat"],
                crater_lon=params["crater_lon"],
                crater_diameter=params["crater_diameter"],
                impact_angle=params["impact_angle"],
                obs_lats=d["latitude"],
                obs_lons=d["longitude"],
            )

        if "muong_nong" in data:
            d = data["muong_nong"]
            predictions["muong_nong"] = self.muong_nong_model.predict(
                crater_lat=params["crater_lat"],
                crater_lon=params["crater_lon"],
                obs_lats=d["latitude"],
                obs_lons=d["longitude"],
            )

        return predictions
