import io

import pandas as pd
import pytest

from energy_insights.data import REQUIRED_COLUMNS, generate_synthetic_data, load_csv, validate


def test_synthetic_data_shape_and_columns(sample_df):
    assert len(sample_df) == 4 * 60 * 24
    assert set(REQUIRED_COLUMNS).issubset(sample_df.columns)
    assert sample_df["building_id"].nunique() == 4


def test_synthetic_data_is_reproducible():
    a = generate_synthetic_data(n_buildings=2, days=10, seed=1)
    b = generate_synthetic_data(n_buildings=2, days=10, seed=1)
    pd.testing.assert_frame_equal(a, b)


def test_synthetic_data_has_no_quality_issues(sample_df):
    assert validate(sample_df) == []
    assert (sample_df["energy_kwh"] >= 0).all()


def test_validate_reports_missing_columns():
    issues = validate(pd.DataFrame({"timestamp": []}))
    assert issues and "Missing required columns" in issues[0]


def test_validate_reports_duplicates_and_negatives(sample_df):
    bad = pd.concat([sample_df.head(3), sample_df.head(1)], ignore_index=True)
    bad.loc[0, "energy_kwh"] = -5
    issues = " ".join(validate(bad))
    assert "duplicate" in issues
    assert "Negative" in issues


def test_load_csv_cleans_bad_rows(sample_df):
    raw = sample_df.head(5).copy()
    raw.loc[1, "energy_kwh"] = -1  # should be dropped
    raw = pd.concat([raw, raw.head(1)])  # duplicate, should be dropped
    buf = io.StringIO(raw.to_csv(index=False))
    cleaned = load_csv(buf)
    assert len(cleaned) == 4
    assert (cleaned["energy_kwh"] >= 0).all()


def test_load_csv_rejects_missing_columns():
    with pytest.raises(ValueError):
        load_csv(io.StringIO("timestamp,energy_kwh\n2026-01-01,5\n"))


def test_generator_rejects_bad_arguments():
    with pytest.raises(ValueError):
        generate_synthetic_data(n_buildings=0)
