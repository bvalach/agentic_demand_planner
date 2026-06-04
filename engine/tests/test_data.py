"""Tests del generador sintetico — Hito 1.

Valida: dimensiones, no-negatividad, % ceros por arquetipo, picos de campana
y que la verdad-terreno esta bien formada.
"""

from pathlib import Path

import pandas as pd
import pytest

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
def ground_truth():
    return pd.read_json(DATA_DIR / "ground_truth.json")


# ---------------------------------------------------------------------------
# Dimensiones y columnas
# ---------------------------------------------------------------------------

class TestShape:
    def test_has_rows(self, demand):
        assert len(demand) > 10_000, "Dataset demasiado pequeno"

    def test_columns(self, demand):
        expected = {"week_start", "iso_year", "iso_week", "sku_id",
                    "customer_id", "warehouse_id", "units", "revenue_eur",
                    "promo_flag", "campaign_id"}
        assert set(demand.columns) == expected

    def test_no_negative_units(self, demand):
        assert (demand["units"] >= 0).all(), "Hay units negativas"

    def test_no_negative_revenue(self, demand):
        assert (demand["revenue_eur"] >= 0).all(), "Hay revenue negativo"


# ---------------------------------------------------------------------------
# Maestros
# ---------------------------------------------------------------------------

class TestMasters:
    def test_sku_count(self, sku_master):
        assert 30 <= len(sku_master) <= 45, f"SKUs fuera de rango: {len(sku_master)}"

    def test_archetypes_present(self, sku_master):
        archetypes = set(sku_master["archetype"])
        assert archetypes == {"A", "B", "C", "D"}, f"Faltan arquetipos: {archetypes}"

    def test_valid_lines(self, sku_master):
        valid = {"Crystal", "Scout", "Mars"}
        assert set(sku_master["line"]).issubset(valid)


# ---------------------------------------------------------------------------
# Verdad-terreno
# ---------------------------------------------------------------------------

class TestGroundTruth:
    def test_one_gt_per_sku(self, sku_master, ground_truth):
        assert len(ground_truth) == len(sku_master)

    def test_archetype_b_is_intermittent(self, ground_truth):
        b_series = ground_truth[ground_truth["archetype"] == "B"]
        assert (b_series["intermittency_p"] < 1.0).all(), "Arq. B debe ser intermitente"

    def test_archetype_a_not_intermittent(self, ground_truth):
        a_series = ground_truth[ground_truth["archetype"] == "A"]
        assert (a_series["intermittency_p"] == 1.0).all(), "Arq. A no debe ser intermitente"

    def test_archetype_d_has_launch(self, ground_truth):
        d_series = ground_truth[ground_truth["archetype"] == "D"]
        assert d_series["launch_week"].notna().all(), "Arq. D debe tener launch_week"

    def test_seasonal_weights_match_harmonics(self, ground_truth):
        for _, row in ground_truth.iterrows():
            assert len(row["seasonal_weights"]) == row["seasonal_n_harmonics"] * 2

    def test_ground_truth_not_regenerated_as_extra_series(self, tmp_path, monkeypatch):
        """Ground truth debe salir de los parámetros usados para demanda."""
        from ade.data import generator

        calls = 0
        original_generate_series = generator._generate_series

        def wrapped_generate_series(*args, **kwargs):
            nonlocal calls
            calls += 1
            return original_generate_series(*args, **kwargs)

        monkeypatch.setattr(generator, "_generate_series", wrapped_generate_series)
        generator.generate(tmp_path / "run", seed=42)

        expected_calls = len(generator._build_sku_master()) * len(generator.CUSTOMERS)
        assert calls == expected_calls, (
            "El generador no debe llamar a _generate_series una vez extra "
            "para fabricar ground_truth independiente"
        )


# ---------------------------------------------------------------------------
# Comportamiento por arquetipo (senal plantada)
# ---------------------------------------------------------------------------

class TestArchetypeBehavior:
    def test_b_has_more_zeros_than_a(self, demand, sku_master):
        """Arquetipo B (intermitente) debe tener mas ceros que A (estable)."""
        merged = demand.merge(sku_master[["sku_id", "archetype"]], on="sku_id")
        pct_zeros = merged.groupby("archetype")["units"].apply(
            lambda s: (s == 0).mean()
        )
        assert pct_zeros.get("B", 0) > pct_zeros.get("A", 0) + 0.1, (
            f"B ({pct_zeros.get('B', 0):.2f}) no es mas intermitente que A ({pct_zeros.get('A', 0):.2f})"
        )

    def test_c_has_campaign_peaks(self, demand):
        """Arquetipo C (promo-driven) debe tener picos en semanas de campana."""
        # Semanas de campana de verano (24-35) para chorizo/salchichon
        promo_weeks = demand[demand["promo_flag"] == 1]["units"]
        non_promo_weeks = demand[demand["promo_flag"] == 0]["units"]
        assert promo_weeks.mean() > non_promo_weeks.mean(), (
            "Las semanas con promo deberian tener mas demanda media"
        )

    def test_d_shorter_history(self, demand, sku_master):
        """Arquetipo D (cold-start) debe tener menos semanas que A."""
        merged = demand.merge(sku_master[["sku_id", "archetype"]], on="sku_id")
        n_weeks = merged.groupby("archetype")["sku_id"].nunique()
        # D debe tener menos filas totales que A
        rows_per_arch = merged.groupby("archetype").size()
        assert rows_per_arch.get("D", 0) < rows_per_arch.get("A", 0), (
            "D debe tener menos filas (historico corto) que A"
        )

    def test_archetype_a_seasonal_peak(self, demand, sku_master):
        """Arq. A debe tener pico de demanda en semanas 48-52 (Navidad)."""
        merged = demand.merge(sku_master[["sku_id", "archetype"]], on="sku_id")
        a_data = merged[merged["archetype"] == "A"]
        xmas = a_data[a_data["iso_week"].between(48, 52)]["units"].mean()
        rest = a_data[~a_data["iso_week"].between(48, 52)]["units"].mean()
        assert xmas > rest * 1.15, (
            f"Navidad ({xmas:.0f}) no es >15% superior al resto ({rest:.0f})"
        )


# ---------------------------------------------------------------------------
# Reproducibilidad
# ---------------------------------------------------------------------------

class TestReproducibility:
    def test_same_seed_same_output(self, tmp_path):
        from ade.data.generator import generate
        r1 = generate(tmp_path / "run1", seed=42)
        r2 = generate(tmp_path / "run2", seed=42)
        d1 = pd.read_parquet(r1["demand_weekly"])
        d2 = pd.read_parquet(r2["demand_weekly"])
        pd.testing.assert_frame_equal(d1, d2)
