import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from energy_insights.data import generate_synthetic_data  # noqa: E402


@pytest.fixture(scope="session")
def sample_df():
    return generate_synthetic_data(n_buildings=4, days=60, seed=7)
