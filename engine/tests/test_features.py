"""Tests de features de serie temporal — Hito 2.

Valida: forma del output, rango de features, NaN-free, comportamiento
esperado por arquetipo.
"""

from pathlib import Path

import pandas as pd
import pytest

from ade.features.ts_features import FEATURE_COLS, compute_features
from ade.features.calendar import build_regressors, fourier_terms

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "synthetic"


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def demand():
    return pd.read_parquet(DATA_DIR / "demand_weekly.parquet")


@pytest.fixture(scope="module")
def sku_master():
    return pd.read_parquet(DATA_DIR / "sku_master.parquet")


@pytest.fixture(scope="module")
def calendar():
    return pd.read_parquet(DATA_DIR / "calendar_weekly.parquet")


@pytest.fixture(scope="module")
def campaign():
    return pd.read_parquet(DATA_DIR / "campaign_master.parquet")


@pytest.fixture(scope="module")
def features(demand):
    return compute_features(demand)


# ---------------------------------------------------------------------------
# Forma y estructura
# ---------------------------------------------------------------------------

class TestFeatureShape:
    def test_one_row_per_sku(self, features, sku_master):
        assert len(features) == len(sku_master)

    def test_all_feature_cols_present(self, features):
        for col in FEATURE_COLS:
            assert col in features.columns, f"Falta columna {col}"

    def test_no_nan(self, features):
        for col in FEATURE_COLS:
            assert features[col].notna().all(), f"NaN en {col}"

    def test_sku_id_present(self, features, sku_master):
        assert set(features["sku_id"]) == set(sku_master["sku_id"])


# ---------------------------------------------------------------------------
# Rango de features
# ---------------------------------------------------------------------------

class TestFeatureRange:
    def test_cv_non_negative(self, features):
        assert (features["cv"] >= 0).all()

    def test_pct_zeros_between_0_and_1(self, features):
        assert (features["pct_zeros"] >= 0).all()
        assert (features["pct_zeros"] <= 1).all()

    def test_entropy_between_0_and_1(self, features):
        assert (features["entropy"] >= 0).all()
        assert (features["entropy"] <= 1).all()

    def test_hist_len_positive(self, features):
        assert (features["hist_len"] > 0).all()

    def test_acf1_between_minus1_and_1(self, features):
        assert (features["acf1"] >= -1).all()
        assert (features["acf1"] <= 1).all()


# ---------------------------------------------------------------------------
# Comportamiento por arquetipo
# ---------------------------------------------------------------------------

class TestFeatureArchetypeBehavior:
    def test_archetype_b_high_pct_zeros(self, features, sku_master):
        """Arq. B (intermitente) debe tener pct_zeros >> que A, C, D."""
        merged = features.merge(sku_master[["sku_id", "archetype"]], on="sku_id")
        b_mean = merged.loc[merged["archetype"] == "B", "pct_zeros"].mean()
        rest_mean = merged.loc[merged["archetype"] != "B", "pct_zeros"].mean()
        assert b_mean > rest_mean + 0.15, (
            f"B pct_zeros={b_mean:.3f} no es significativamente mayor que resto={rest_mean:.3f}"
        )

    def test_archetype_d_short_history(self, features, sku_master):
        """Arq. D (cold-start) debe tener hist_len << que A, B, C."""
        merged = features.merge(sku_master[["sku_id", "archetype"]], on="sku_id")
        d_mean = merged.loc[merged["archetype"] == "D", "hist_len"].mean()
        rest_mean = merged.loc[merged["archetype"] != "D", "hist_len"].mean()
        assert d_mean < rest_mean * 0.6, (
            f"D hist_len={d_mean:.0f} no es significativamente menor que resto={rest_mean:.0f}"
        )

    def test_archetype_a_high_seasonality(self, features, sku_master):
        """Arq. A (estacional) debe tener seasonal_strength mas alto."""
        merged = features.merge(sku_master[["sku_id", "archetype"]], on="sku_id")
        a_mean = merged.loc[merged["archetype"] == "A", "seasonal_strength"].mean()
        b_mean = merged.loc[merged["archetype"] == "B", "seasonal_strength"].mean()
        assert a_mean > b_mean, (
            f"A seasonal={a_mean:.3f} deberia ser > B seasonal={b_mean:.3f}"
        )


# ---------------------------------------------------------------------------
# Regresores de calendario
# ---------------------------------------------------------------------------

class TestCalendar:
    def test_fourier_terms_shape(self):
        weeks = pd.Series([1, 2, 3, 52])
        ft = fourier_terms(weeks.values, n_harmonics=3)
        assert ft.shape == (4, 6)  # 3 pares sin/cos

    def test_fourier_range(self):
        weeks = pd.Series(range(1, 53))
        ft = fourier_terms(weeks.values, n_harmonics=3)
        assert (ft.values >= -1.0).all()
        assert (ft.values <= 1.0).all()

    def test_build_regressors_shape(self, calendar, campaign, sku_master):
        cal = build_regressors(calendar, campaign, sku_master)
        # Debe tener filas para cada (semana, sku_id)
        n_weeks = calendar["week_start"].nunique()
        n_skus = len(sku_master)
        assert len(cal) == n_weeks * n_skus

    def test_build_regressors_has_campaign(self, calendar, campaign, sku_master):
        cal = build_regressors(calendar, campaign, sku_master)
        assert "has_campaign" in cal.columns
        assert "uplift_factor" in cal.columns
        assert cal["has_campaign"].isin([0, 1]).all()
        assert (cal["uplift_factor"] >= 1.0).all()
