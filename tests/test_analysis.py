import json

import pytest

from energy_insights.analysis import (
    build_insight_payload,
    building_summary,
    detect_anomalies,
    train_forecast,
)


def test_building_summary_one_row_per_building(sample_df):
    summary = building_summary(sample_df)
    assert len(summary) == sample_df["building_id"].nunique()
    assert (summary["kwh_per_m2_annualised"] > 0).all()
    assert summary["out_of_hours_share"].between(0, 1).all()


def test_heating_makes_consumption_rise_when_cold(sample_df):
    # Colder weather should mean more energy, i.e. a negative temperature correlation.
    summary = building_summary(sample_df)
    assert (summary["temp_correlation"] < 0).all()


def test_anomaly_detection_finds_planted_anomalies(sample_df):
    result = detect_anomalies(sample_df, threshold=3.5)
    injected = result["is_injected_anomaly"]
    flagged = result["is_anomaly"]
    recall = (flagged & injected).sum() / injected.sum()
    precision = (flagged & injected).sum() / flagged.sum()
    assert recall > 0.8
    assert precision > 0.7


def test_lower_threshold_flags_more(sample_df):
    strict = detect_anomalies(sample_df, threshold=5).is_anomaly.sum()
    loose = detect_anomalies(sample_df, threshold=3).is_anomaly.sum()
    assert loose >= strict


def test_forecast_is_reasonably_accurate(sample_df):
    forecast = train_forecast(sample_df, "B01", test_days=14)
    assert forecast["mae_pct_of_mean"] < 0.15
    assert len(forecast["results"]) == 14 * 24


def test_forecast_rejects_unknown_building(sample_df):
    with pytest.raises(ValueError):
        train_forecast(sample_df, "NOPE")


def test_payload_contains_only_aggregates(sample_df):
    summary = building_summary(sample_df)
    anomalies = detect_anomalies(sample_df)
    payload = build_insight_payload(summary, anomalies, train_forecast(sample_df, "B01"))

    text = json.dumps(payload)  # must be JSON-serialisable
    assert len(payload["buildings"]) == len(summary)
    # No raw hourly rows: payload stays small whatever the dataset size.
    assert len(text) < 5_000
    assert "timestamp" not in text
