"""
compile_tektite_data.py - Compile all tektite datasets into unified format

This script:
1. Reads raw data from multiple sources
2. Standardizes formats and units
3. Applies quality filters
4. Outputs unified HDF5 database
"""

import numpy as np
import pandas as pd
import h5py
from pathlib import Path
from dataclasses import dataclass
from typing import List, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# =============================================================================
# DATA STRUCTURES
# =============================================================================


@dataclass
class MicrotektiteCore:
    """Single marine core microtektite measurement."""

    core_id: str
    latitude: float
    longitude: float
    concentration: float  # particles per gram
    concentration_error: float
    water_depth: Optional[float] = None
    reference: str = ""
    quality_flag: int = 0  # 0=good, 1=questionable, 2=excluded

    def __post_init__(self):
        if not -90 <= self.latitude <= 90:
            raise ValueError(f"Invalid latitude: {self.latitude}")
        if not -180 <= self.longitude <= 360:
            raise ValueError(f"Invalid longitude: {self.longitude}")
        if self.longitude > 180:
            self.longitude -= 360


@dataclass
class Be10Sample:
    """Single 10Be measurement."""

    sample_id: str
    latitude: float
    longitude: float
    tektite_type: str
    be10: float  # atoms/g
    be10_error: float
    mass: Optional[float] = None
    reference: str = ""


@dataclass
class NiSample:
    """Single Ni measurement."""

    sample_id: str
    latitude: float
    longitude: float
    tektite_type: str
    ni_ppm: float
    ni_error: float
    reference: str = ""


@dataclass
class MuongNongLocality:
    """Muong Nong tektite locality."""

    locality_id: str
    latitude: float
    longitude: float
    n_specimens: int
    max_mass_g: Optional[float] = None
    reference: str = ""


@dataclass
class AbsenceConstraint:
    """Location with confirmed tektite absence."""

    locality_id: str
    latitude: float
    longitude: float
    search_effort: str
    sediment_age_confirmed: bool
    reference: str = ""


# =============================================================================
# DATA LOADING FUNCTIONS
# =============================================================================


def load_glass_pizzuto_1994() -> List[MicrotektiteCore]:
    """
    Load microtektite data from Glass & Pizzuto (1994).
    Representative subset for implementation testing.
    """
    raw_data = [
        ("RC14-37", -5.08, 95.52, 42.0, 6.5, "Glass & Pizzuto 1994"),
        ("RC14-22", 2.35, 96.32, 28.0, 5.3, "Glass & Pizzuto 1994"),
        ("V29-39", -3.12, 83.52, 15.0, 3.9, "Glass & Pizzuto 1994"),
        ("RC14-27", -0.47, 89.45, 35.0, 5.9, "Glass & Pizzuto 1994"),
    ]

    cores = []
    for row in raw_data:
        core = MicrotektiteCore(
            core_id=row[0],
            latitude=row[1],
            longitude=row[2],
            concentration=row[3],
            concentration_error=row[4],
            reference=row[5],
        )
        cores.append(core)

    logger.info(f"Loaded {len(cores)} cores from Glass & Pizzuto (1994)")
    return cores


def load_prasad_2007() -> List[MicrotektiteCore]:
    """Load microtektite data from Prasad et al. (2007). Stub returns empty list."""
    raw_data: List[tuple] = []
    cores = []
    for row in raw_data:
        core = MicrotektiteCore(
            core_id=row[0],
            latitude=row[1],
            longitude=row[2],
            concentration=row[3],
            concentration_error=row[4],
            reference=row[5],
        )
        cores.append(core)
    logger.info(f"Loaded {len(cores)} cores from Prasad et al. (2007)")
    return cores


def load_be10_data() -> List[Be10Sample]:
    """Load 10Be data from Ma et al. (2004) and other sources."""
    raw_data = [
        ("VN-1", 16.5, 107.2, "muong_nong", 1.2e8, 0.1e8, "Ma et al. 2004"),
        ("PH-3", 14.2, 121.5, "splash", 2.8e8, 0.2e8, "Ma et al. 2004"),
        ("AU-7", -32.1, 138.5, "australite", 3.5e8, 0.3e8, "Ma et al. 2004"),
    ]

    samples = []
    for row in raw_data:
        sample = Be10Sample(
            sample_id=row[0],
            latitude=row[1],
            longitude=row[2],
            tektite_type=row[3],
            be10=row[4],
            be10_error=row[5],
            reference=row[6],
        )
        samples.append(sample)

    logger.info(f"Loaded {len(samples)} 10Be samples")
    return samples


def load_ni_data() -> List[NiSample]:
    """Load Ni concentration data."""
    raw_data = [
        ("VN-1", 16.5, 107.2, "muong_nong", 180, 20, "Koeberl 1992"),
        ("PH-3", 14.2, 121.5, "splash", 45, 8, "Koeberl 1992"),
    ]

    samples = []
    for row in raw_data:
        sample = NiSample(
            sample_id=row[0],
            latitude=row[1],
            longitude=row[2],
            tektite_type=row[3],
            ni_ppm=row[4],
            ni_error=row[5],
            reference=row[6],
        )
        samples.append(sample)

    logger.info(f"Loaded {len(samples)} Ni samples")
    return samples


def load_muong_nong_localities() -> List[MuongNongLocality]:
    """Load Muong Nong tektite localities."""
    raw_data = [
        ("Laos-1", 16.2, 105.8, 50, 3200, "Schnetzler 1992"),
        ("Vietnam-1", 16.8, 106.5, 25, 1800, "Fiske et al. 1999"),
        ("Thailand-1", 15.5, 104.2, 15, 850, "Schnetzler 1992"),
    ]

    localities = []
    for row in raw_data:
        loc = MuongNongLocality(
            locality_id=row[0],
            latitude=row[1],
            longitude=row[2],
            n_specimens=row[3],
            max_mass_g=row[4],
            reference=row[5],
        )
        localities.append(loc)

    logger.info(f"Loaded {len(localities)} Muong Nong localities")
    return localities


# =============================================================================
# DATA QUALITY CONTROL
# =============================================================================


def apply_quality_filters(cores: List[MicrotektiteCore]) -> List[MicrotektiteCore]:
    """
    Apply quality control filters to microtektite data.
    """
    filtered = []

    for core in cores:
        if core.quality_flag == 2:
            continue

        if core.concentration > 500:
            logger.warning(f"Core {core.core_id}: anomalously high concentration")
            core.quality_flag = 1

        if 0 < core.concentration < 0.1:
            logger.warning(f"Core {core.core_id}: very low but non-zero concentration")
            core.quality_flag = 1

        filtered.append(core)

    n_flagged = sum(1 for c in filtered if c.quality_flag != 0)
    if n_flagged:
        logger.info(f"Quality control: {n_flagged} cores flagged")

    return filtered


def estimate_concentration_errors(cores: List[MicrotektiteCore]) -> List[MicrotektiteCore]:
    """
    Estimate concentration errors where not reported.
    Poisson statistics with minimum 20% systematic floor.
    """
    for core in cores:
        err = core.concentration_error
        if err == 0 or (isinstance(err, (int, float)) and np.isnan(float(err))):
            poisson_error = np.sqrt(max(core.concentration, 1))
            systematic_error = 0.2 * core.concentration
            core.concentration_error = np.sqrt(poisson_error**2 + systematic_error**2)

    return cores


# =============================================================================
# DATABASE CREATION
# =============================================================================


def create_unified_database(output_path: Path) -> None:
    """Create unified HDF5 database with all datasets."""
    microtektite_cores: List[MicrotektiteCore] = []
    microtektite_cores.extend(load_glass_pizzuto_1994())
    microtektite_cores.extend(load_prasad_2007())

    be10_samples = load_be10_data()
    ni_samples = load_ni_data()
    muong_nong = load_muong_nong_localities()

    microtektite_cores = apply_quality_filters(microtektite_cores)
    microtektite_cores = estimate_concentration_errors(microtektite_cores)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with h5py.File(output_path, "w") as f:
        mt_grp = f.create_group("microtektites")
        mt_grp.create_dataset("latitude", data=[c.latitude for c in microtektite_cores])
        mt_grp.create_dataset("longitude", data=[c.longitude for c in microtektite_cores])
        mt_grp.create_dataset("concentration", data=[c.concentration for c in microtektite_cores])
        mt_grp.create_dataset(
            "concentration_error", data=[c.concentration_error for c in microtektite_cores]
        )
        mt_grp.create_dataset("quality_flag", data=[c.quality_flag for c in microtektite_cores])
        mt_grp.attrs["n_samples"] = len(microtektite_cores)
        mt_grp.attrs["description"] = "Microtektite concentrations (particles/gram)"

        be_grp = f.create_group("be10")
        be_grp.create_dataset("latitude", data=[s.latitude for s in be10_samples])
        be_grp.create_dataset("longitude", data=[s.longitude for s in be10_samples])
        be_grp.create_dataset("be10", data=[s.be10 for s in be10_samples])
        be_grp.create_dataset("be10_error", data=[s.be10_error for s in be10_samples])
        be_grp.attrs["n_samples"] = len(be10_samples)
        be_grp.attrs["units"] = "atoms/g"

        ni_grp = f.create_group("nickel")
        ni_grp.create_dataset("latitude", data=[s.latitude for s in ni_samples])
        ni_grp.create_dataset("longitude", data=[s.longitude for s in ni_samples])
        ni_grp.create_dataset("ni_ppm", data=[s.ni_ppm for s in ni_samples])
        ni_grp.create_dataset("ni_error", data=[s.ni_error for s in ni_samples])
        ni_grp.attrs["n_samples"] = len(ni_samples)

        mn_grp = f.create_group("muong_nong")
        mn_grp.create_dataset("latitude", data=[l.latitude for l in muong_nong])
        mn_grp.create_dataset("longitude", data=[l.longitude for l in muong_nong])
        mn_grp.create_dataset("n_specimens", data=[l.n_specimens for l in muong_nong])
        mn_grp.attrs["n_localities"] = len(muong_nong)

        f.attrs["created"] = str(pd.Timestamp.now())
        f.attrs["description"] = "Unified Australasian tektite database"

    logger.info(f"Created database: {output_path}")


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    output_path = Path("data/processed/tektite_database.hdf5")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    create_unified_database(output_path)
