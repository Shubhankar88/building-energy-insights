"""Exploratory statistics, anomaly detection and forecasting for building energy data."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error

FORECAST_FEATURES = ["hour", "dayofweek", "is_weekend", "outdoor_temp_c"]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add calendar features used by the anomaly baseline and the forecast model."""
    out = df.copy()
    ts = pd.to_datetime(out["timestamp"])
    out["hour"] = ts.dt.hour
    out["dayofweek"] = ts.dt.dayofweek
    out["is_weekend"] = (out["dayofweek"] >= 5).astype(int)
    out["date"] = ts.dt.date
    out["out_of_hours"] = ((out["hour"] < 8) | (out["hour"] >= 18) | (out["is_weekend"] == 1)).astype(int)
    return out


def building_summary(df: pd.DataFrame) -> pd.DataFrame:
    """One row per building with headline consumption metrics.

    ``kwh_per_m2_annualised`` scales the observed period to a full year so buildings
    can be compared with typical energy use intensity benchmarks.
    """
    feats = add_features(df)
    days = feats.groupby("building_id")["date"].nunique()

    grouped = feats.groupby("building_id")
    summary = pd.DataFrame(
        {
            "building_type": grouped["building_type"].first(),
            "floor_area_m2": grouped["floor_area_m2"].first(),
            "total_kwh": grouped["energy_kwh"].sum(),
            "avg_daily_kwh": grouped["energy_kwh"].sum() / days,
        }
    )
    summary["kwh_per_m2_annualised"] = summary["total_kwh"] / summary["floor_area_m2"] * (365 / days)

    ooh = feats[feats["out_of_hours"] == 1].groupby("building_id")["energy_kwh"].sum()
    summary["out_of_hours_share"] = (ooh / summary["total_kwh"]).fillna(0)

    # Weather sensitivity: correlation between daily consumption and daily mean temperature.
    # Daily (not hourly) values avoid confusing the heating effect with the daily routine,
    # since afternoons are both warmer and busier.
    daily = feats.groupby(["building_id", "date"]).agg(
        kwh=("energy_kwh", "sum"), temp=("outdoor_temp_c", "mean")
    )
    summary["temp_correlation"] = daily.groupby(level="building_id").apply(
        lambda g: g["kwh"].corr(g["temp"])
    )
    return summary.round(3).sort_values("kwh_per_m2_annualised", ascending=False)


def detect_anomalies(df: pd.DataFrame, threshold: float = 3.5, min_tolerance: float = 0.08) -> pd.DataFrame:
    """Flag unusually high or low readings with a robust z-score.

    Each reading is compared with the median for the same building, hour of day and
    weekday/weekend, scaled by the median absolute deviation (MAD). This is robust to
    the anomalies themselves and easy to explain to non-technical stakeholders.

    Readings are only compared within the same 4-week period, so seasonal changes in
    heating don't widen what counts as "normal". ``min_tolerance`` sets a floor on the
    MAD as a share of the median, so very steady periods (e.g. weekend nights) don't
    flag tiny, meaningless fluctuations.
    """
    feats = add_features(df)
    ts = pd.to_datetime(feats["timestamp"])
    day_index = (ts.dt.normalize() - ts.min().normalize()).dt.days
    period = day_index // 28
    # Fold a short final period (under 2 weeks) into the one before it.
    last = period.max()
    if last > 0 and (day_index[period == last].nunique() < 14):
        period = period.where(period < last, last - 1)
    feats["period"] = period
    keys = ["building_id", "period", "hour", "is_weekend"]
    median = feats.groupby(keys)["energy_kwh"].transform("median")
    mad = feats.groupby(keys)["energy_kwh"].transform(lambda s: (s - s.median()).abs().median())
    mad = np.maximum(mad, median.abs() * min_tolerance).replace(0, np.nan)

    feats["expected_kwh"] = median
    feats["robust_z"] = (0.6745 * (feats["energy_kwh"] - median) / mad).fillna(0)
    feats["is_anomaly"] = feats["robust_z"].abs() > threshold
    feats["excess_kwh"] = (feats["energy_kwh"] - feats["expected_kwh"]).where(feats["is_anomaly"], 0)
    return feats


def train_forecast(df: pd.DataFrame, building_id: str, test_days: int = 14, seed: int = 0) -> dict:
    """Train a gradient boosting model for one building and evaluate on the last ``test_days``.

    The split is by time (train on the past, test on the most recent period) so the
    evaluation reflects how the model would perform forecasting forward.
    """
    feats = add_features(df[df["building_id"] == building_id]).sort_values("timestamp")
    if feats.empty:
        raise ValueError(f"No data for building '{building_id}'")

    cutoff = pd.to_datetime(feats["timestamp"]).max() - pd.Timedelta(days=test_days)
    ts = pd.to_datetime(feats["timestamp"])
    train, test = feats[ts <= cutoff], feats[ts > cutoff]
    if len(train) < 24 * 7 or test.empty:
        raise ValueError("Not enough history to train and test a forecast (need at least a week plus the test period).")

    model = GradientBoostingRegressor(random_state=seed)
    model.fit(train[FORECAST_FEATURES], train["energy_kwh"])
    preds = model.predict(test[FORECAST_FEATURES])

    mae = mean_absolute_error(test["energy_kwh"], preds)
    mean_actual = test["energy_kwh"].mean()
    results = test[["timestamp", "energy_kwh"]].copy()
    results["forecast_kwh"] = preds.round(2)

    return {
        "model": model,
        "results": results.reset_index(drop=True),
        "mae_kwh": float(mae),
        "mae_pct_of_mean": float(mae / mean_actual) if mean_actual else float("nan"),
        "test_days": test_days,
    }


def build_insight_payload(summary: pd.DataFrame, anomalies: pd.DataFrame, forecast: dict | None = None) -> dict:
    """Aggregate results into a small, JSON-safe dictionary for the language model.

    Only aggregated statistics are included, never raw rows. This keeps prompts small,
    reduces the risk of exposing sensitive operational data, and gives the model a
    fixed set of numbers it must stick to.
    """
    flagged = anomalies[anomalies["is_anomaly"]]
    by_building = flagged.groupby("building_id").agg(
        anomaly_hours=("is_anomaly", "size"), excess_kwh=("excess_kwh", "sum")
    )

    buildings = []
    for bid, row in summary.iterrows():
        a = by_building.loc[bid] if bid in by_building.index else None
        buildings.append(
            {
                "building_id": bid,
                "building_type": row["building_type"],
                "floor_area_m2": int(row["floor_area_m2"]),
                "kwh_per_m2_annualised": round(float(row["kwh_per_m2_annualised"]), 1),
                "avg_daily_kwh": round(float(row["avg_daily_kwh"]), 1),
                "out_of_hours_share_pct": round(float(row["out_of_hours_share"]) * 100, 1),
                "temp_correlation": round(float(row["temp_correlation"]), 2),
                "anomaly_hours": int(a["anomaly_hours"]) if a is not None else 0,
                "anomaly_excess_kwh": round(float(a["excess_kwh"]), 1) if a is not None else 0.0,
            }
        )

    ts = pd.to_datetime(anomalies["timestamp"])
    payload = {
        "period": {"start": str(ts.min().date()), "end": str(ts.max().date())},
        "portfolio": {
            "buildings": len(summary),
            "total_kwh": round(float(summary["total_kwh"].sum()), 0),
            "total_anomaly_hours": int(len(flagged)),
            "total_anomaly_excess_kwh": round(float(flagged["excess_kwh"].sum()), 1),
        },
        "buildings": buildings,
    }
    if forecast is not None:
        payload["forecast_evaluation"] = {
            "test_days": forecast["test_days"],
            "mae_kwh_per_hour": round(forecast["mae_kwh"], 2),
            "mae_pct_of_mean": round(forecast["mae_pct_of_mean"] * 100, 1),
        }
    return payload
