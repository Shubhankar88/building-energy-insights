"""Loading, validating and generating hourly building energy data.

The synthetic generator produces realistic-looking (but entirely invented) data so the
project runs end to end without any private or licensed dataset. Real data can be
uploaded as a CSV with the same columns.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = [
    "timestamp",
    "building_id",
    "building_type",
    "floor_area_m2",
    "energy_kwh",
    "outdoor_temp_c",
]

# Baseline annual energy use intensity (kWh per m2 per year) and how strongly
# consumption follows occupancy, per building type. Values are illustrative.
BUILDING_PROFILES = {
    "office": {"eui": 120, "occupancy_sensitivity": 0.9, "always_open": False},
    "hospital": {"eui": 300, "occupancy_sensitivity": 0.3, "always_open": True},
    "school": {"eui": 90, "occupancy_sensitivity": 1.2, "always_open": False},
    "laboratory": {"eui": 250, "occupancy_sensitivity": 0.5, "always_open": False},
}


def generate_synthetic_data(
    n_buildings: int = 6,
    days: int = 120,
    start: str = "2026-01-01",
    anomaly_rate: float = 0.01,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate hourly energy readings for a small portfolio of buildings.

    Consumption is driven by floor area, building type, occupancy (working hours),
    and heating demand (colder weather means more energy), plus noise. A small share
    of hours are inflated to act as known anomalies, flagged in ``is_injected_anomaly``
    so detection can be tested.
    """
    if n_buildings < 1 or days < 1:
        raise ValueError("n_buildings and days must both be at least 1")

    rng = np.random.default_rng(seed)
    hours = pd.date_range(start, periods=days * 24, freq="h")
    hour = hours.hour.to_numpy()
    dow = hours.dayofweek.to_numpy()
    doy = hours.dayofyear.to_numpy()
    types = list(BUILDING_PROFILES)

    # One shared weather series for the whole portfolio (same city).
    temp = (
        9
        + 6 * np.sin(2 * np.pi * (doy - 110) / 365)
        + 4 * np.sin(2 * np.pi * (hour - 9) / 24)
        + rng.normal(0, 1.5, len(hours))
    )

    frames = []
    for i in range(n_buildings):
        btype = types[i % len(types)]
        profile = BUILDING_PROFILES[btype]
        area = float(rng.uniform(2_000, 15_000))

        # Share of load that keeps running when the building is empty (e.g. HVAC left on).
        # Varies per building so some sites waste noticeably more energy out of hours.
        idle_factor = float(rng.uniform(0.15, 0.8))

        if profile["always_open"]:
            occupancy = np.clip(rng.normal(0.8, 0.05, len(hours)), 0, 1)
            heating_schedule = np.ones(len(hours))
        else:
            working = ((hour >= 8) & (hour < 18) & (dow < 5)).astype(float)
            occupancy = working * rng.uniform(0.6, 1.0, len(hours))
            # Well-run buildings set heating back when empty; poorly run ones don't.
            heating_schedule = idle_factor + (1 - idle_factor) * working

        base_load = area * profile["eui"] / 8760  # average kWh per hour
        heating = np.clip(15 - temp, 0, None) * area * 0.0015 * heating_schedule
        energy = (
            base_load * (idle_factor + profile["occupancy_sensitivity"] * occupancy)
            + heating
            + rng.normal(0, base_load * 0.05, len(hours))
        )

        injected = rng.random(len(hours)) < anomaly_rate
        energy = np.where(injected, energy * rng.uniform(1.8, 2.5, len(hours)), energy)

        frames.append(
            pd.DataFrame(
                {
                    "timestamp": hours,
                    "building_id": f"B{i + 1:02d}",
                    "building_type": btype,
                    "floor_area_m2": round(area),
                    "energy_kwh": np.clip(energy, 0, None).round(2),
                    "outdoor_temp_c": temp.round(1),
                    "occupancy": occupancy.round(2),
                    "is_injected_anomaly": injected,
                }
            )
        )

    return pd.concat(frames, ignore_index=True)


def validate(df: pd.DataFrame) -> list[str]:
    """Return a list of human-readable data quality issues (empty if none)."""
    issues: list[str] = []
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        return [f"Missing required columns: {', '.join(missing)}"]

    if df.empty:
        issues.append("The dataset has no rows.")
        return issues

    nulls = df[REQUIRED_COLUMNS].isna().sum()
    for col, n in nulls[nulls > 0].items():
        issues.append(f"{n} missing value(s) in '{col}'.")

    if (pd.to_numeric(df["energy_kwh"], errors="coerce") < 0).any():
        issues.append("Negative values found in 'energy_kwh'.")

    if (pd.to_numeric(df["floor_area_m2"], errors="coerce") <= 0).any():
        issues.append("Non-positive values found in 'floor_area_m2'.")

    dupes = df.duplicated(subset=["building_id", "timestamp"]).sum()
    if dupes:
        issues.append(f"{dupes} duplicate building/timestamp row(s).")

    return issues


def load_csv(source) -> pd.DataFrame:
    """Load and clean a CSV of hourly readings. Raises ValueError on blocking issues."""
    df = pd.read_csv(source)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")

    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    for col in ["floor_area_m2", "energy_kwh", "outdoor_temp_c"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["building_id"] = df["building_id"].astype(str)

    df = df.dropna(subset=REQUIRED_COLUMNS)
    df = df.drop_duplicates(subset=["building_id", "timestamp"])
    df = df[df["energy_kwh"] >= 0]
    if df.empty:
        raise ValueError("No valid rows remain after cleaning.")
    return df.sort_values(["building_id", "timestamp"]).reset_index(drop=True)
