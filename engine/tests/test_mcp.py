"""Tests de contrato MCP — Hito 4.

Valida: cada tool devuelve JSON válido, summary presente, manejo de errores,
refs trazables, idempotencia.

Los tests llaman a las funciones de tools/ directamente (sin transporte MCP),
lo que permite testear el contrato sin levantar el servidor.
"""

import json
from pathlib import Path

import pytest

from ade.tools.store import RefStore

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "synthetic"


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def store():
    """RefStore fresco para cada test."""
    return RefStore(data_dir=DATA_DIR, ttl_seconds=300)


@pytest.fixture
def store_with_series(store):
    """Store con una serie cargada (SKU A Scout para resultados limpios)."""
    from ade.tools import data_tools
    sku_master = store.load_parquet("sku_master")
    # Buscar un SKU A Scout (sin efectos de campaña)
    scout_a = sku_master[
        (sku_master["archetype"] == "A") & (sku_master["line"] == "Scout")
    ]["sku_id"].iloc[0]
    result = data_tools.load_series(store, {"sku_id": scout_a})
    return store, result


@pytest.fixture
def store_with_features(store):
    """Store con features computados."""
    from ade.tools import forecast_tools
    result = forecast_tools.features(store, {})
    return store, result


# ===========================================================================
# RefStore
# ===========================================================================

class TestRefStore:
    def test_put_and_get(self, store):
        ref = store.put("run-test", "series", "SKU-1", {"data": [1, 2, 3]})
        assert ref == "series:run-test:SKU-1"
        assert store.get(ref) == {"data": [1, 2, 3]}

    def test_missing_ref_returns_none(self, store):
        assert store.get("series:run-test:nonexistent") is None

    def test_cleanup(self, store):
        import time
        store._ttl = 0  # TTL = 0 → expira inmediatamente
        store.put("run-test", "series", "SKU-1", "data")
        time.sleep(0.01)
        removed = store.cleanup()
        assert removed >= 1
        assert store.get("series:run-test:SKU-1") is None

    def test_parse_ref(self):
        rtype, run_id, key = RefStore.parse_ref("series:run-abc:SKU-1")
        assert rtype == "series"
        assert run_id == "run-abc"
        assert key == "SKU-1"

    def test_refs_for_run(self, store):
        store.put("run-test", "series", "SKU-1", "d1")
        store.put("run-test", "model", "SKU-1:sarimax", "d2")
        refs = store.refs_for_run("run-test")
        assert len(refs) == 2

    def test_trace(self, store):
        store.trace("run-test", "test_tool", {"a": 1}, {"b": 2})
        trace = store.get_trace("run-test")
        assert len(trace) == 1
        assert trace[0]["tool"] == "test_tool"


class TestMCPServerContract:
    def test_public_tool_names_match_docs(self):
        from ade.mcp.server import mcp

        expected = {
            "data.list_skus",
            "data.load_series",
            "data.describe_series",
            "stat.seasonality",
            "stat.detect_outliers",
            "stat.backtest",
            "stat.metrics",
            "calendar.festivos",
            "calendar.campaigns",
            "calendar.efectos_calendario",
            "forecast.features",
            "forecast.cluster",
            "forecast.fit_predict",
            "forecast.select_model",
        }
        assert set(mcp._tool_manager._tools) == expected

    def test_select_model_signature_exposes_math_contract(self):
        import inspect
        from ade.mcp import server

        params = inspect.signature(server.select_model).parameters
        assert "folds" in params
        assert "exog_ref" in params


# ===========================================================================
# data_tools
# ===========================================================================

class TestDataTools:
    def test_list_skus_returns_all(self, store):
        from ade.tools import data_tools
        result = data_tools.list_skus(store, {})
        assert "skus" in result
        assert "count" in result
        assert "summary" in result
        assert result["count"] > 0
        assert isinstance(result["summary"], str)
        # Cada SKU tiene los campos requeridos
        for sku in result["skus"]:
            assert "sku_id" in sku
            assert "name" in sku
            assert "line" in sku
            assert "category" in sku
            assert "archetype" in sku

    def test_list_skus_filters(self, store):
        from ade.tools import data_tools
        result = data_tools.list_skus(store, {"archetype": "B"})
        assert result["count"] > 0
        assert all(s["archetype"] == "B" for s in result["skus"])

    def test_load_series(self, store):
        from ade.tools import data_tools
        result = data_tools.load_series(store, {"sku_id": "SKU-JAM-SATURN"})
        assert "series_ref" in result
        assert "run_id" in result
        assert "n_obs" in result
        assert "start" in result
        assert "end" in result
        assert "total_units" in result
        assert "head" in result
        assert "summary" in result
        assert result["n_obs"] > 0
        assert result["run_id_created"] is True
        # El ref es trazable
        assert store.get(result["series_ref"]) is not None

    def test_load_series_empty(self, store):
        from ade.tools import data_tools
        result = data_tools.load_series(store, {"sku_id": "NONEXISTENT"})
        assert "error" in result
        assert result["error"]["code"] == "EMPTY"

    def test_describe_series(self, store_with_series):
        from ade.tools import data_tools
        store, series_result = store_with_series
        result = data_tools.describe_series(
            store, {"series_ref": series_result["series_ref"]})
        assert "mean" in result
        assert "std" in result
        assert "cv" in result
        assert "pct_zeros" in result
        assert "n_obs" in result
        assert "summary" in result
        assert result["mean"] > 0

    def test_describe_series_bad_ref(self, store):
        from ade.tools import data_tools
        result = data_tools.describe_series(
            store, {"series_ref": "series:run-x:nonexistent"})
        assert "error" in result
        assert result["error"]["code"] == "REF_NOT_FOUND"


# ===========================================================================
# stat_tools
# ===========================================================================

class TestStatTools:
    def test_seasonality(self, store_with_series):
        from ade.tools import stat_tools
        store, series_result = store_with_series
        result = stat_tools.seasonality(
            store, {"series_ref": series_result["series_ref"]})
        assert "seasonal_strength" in result
        assert "trend_strength" in result
        assert "adf_pvalue" in result
        assert "acf_significant_lags" in result
        assert "is_seasonal" in result
        assert "recommended_family" in result
        assert "summary" in result
        assert result["recommended_family"] in ("sarimax", "lgbm")
        # SKU tipo A debería ser seasonal
        assert result["is_seasonal"] == True

    def test_detect_outliers(self, store_with_series):
        from ade.tools import stat_tools
        store, series_result = store_with_series
        result = stat_tools.detect_outliers(
            store, {"series_ref": series_result["series_ref"], "method": "iqr"})
        assert "outlier_weeks" in result
        assert "n_outliers" in result
        assert "summary" in result
        assert isinstance(result["outlier_weeks"], list)

    def test_backtest_sarimax(self, store_with_series):
        from ade.tools import stat_tools, forecast_tools
        store, series_result = store_with_series

        # Primero fittear modelo
        fit = forecast_tools.fit_predict(store, {
            "series_ref": series_result["series_ref"],
            "model": "sarimax_fourier",
            "horizon": 13,
        })
        assert "model_ref" in fit

        # Luego backtest
        result = stat_tools.backtest(store, {
            "model_ref": fit["model_ref"],
            "folds": 2,
            "horizon": 13,
        })
        assert "mase" in result
        assert "smape" in result
        assert "mase_scale" in result
        assert "interval_calibration" in result
        assert "coverage_empirical" in result
        assert "beats_seasonal_naive" in result
        assert "summary" in result
        assert result["n_folds"] >= 1

    def test_metrics(self, store_with_series):
        from ade.tools import stat_tools
        store, series_result = store_with_series

        series_df = store.get(series_result["series_ref"])
        forecast_df = (
            series_df.tail(4)[["week_start", "units"]]
            .rename(columns={"units": "forecast"})
            .reset_index(drop=True)
        )
        forecast_ref = store.put(series_result["run_id"], "forecast",
                                 "perfect-overlap", forecast_df)

        result = stat_tools.metrics(store, {
            "actual_ref": series_result["series_ref"],
            "forecast_ref": forecast_ref,
        })
        assert "smape" in result
        assert "bias" in result
        assert "rmse" in result
        assert "summary" in result
        assert result["rmse"] == 0

    def test_metrics_rejects_non_overlapping_future(self, store_with_series):
        from ade.tools import stat_tools, forecast_tools
        store, series_result = store_with_series

        fit = forecast_tools.fit_predict(store, {
            "series_ref": series_result["series_ref"],
            "model": "sarimax_fourier",
            "horizon": 4,
        })

        result = stat_tools.metrics(store, {
            "actual_ref": series_result["series_ref"],
            "forecast_ref": fit["forecast_ref"],
        })
        assert result["error"]["code"] == "NO_OVERLAP"


# ===========================================================================
# calendar_tools
# ===========================================================================

class TestCalendarTools:
    def test_festivos(self, store):
        from ade.tools import calendar_tools
        result = calendar_tools.festivos(store, {
            "from": "2023-01-01", "to": "2025-12-31",
        })
        assert "holidays" in result
        assert "count" in result
        assert "summary" in result
        assert result["count"] > 0
        for h in result["holidays"]:
            assert "date" in h
            assert "name" in h
            assert "type" in h

    def test_campaigns(self, store):
        from ade.tools import calendar_tools
        result = calendar_tools.campaigns(store, {
            "from": "2023-01-01", "to": "2025-12-31",
        })
        assert "campaigns" in result
        assert "count" in result
        assert "summary" in result
        assert result["count"] > 0
        for c in result["campaigns"]:
            assert "campaign_id" in c
            assert "name" in c
            assert "uplift_factor" in c

    def test_efectos_calendario(self, store):
        from ade.tools import calendar_tools
        result = calendar_tools.efectos_calendario(store, {
            "from": "2023-01-01", "to": "2025-12-31",
        })
        assert "exog_ref" in result
        assert "columns" in result
        assert "n_rows" in result
        assert "summary" in result
        assert result["n_rows"] > 0
        # El ref es accesible
        assert store.get(result["exog_ref"]) is not None


# ===========================================================================
# forecast_tools
# ===========================================================================

class TestForecastTools:
    def test_features(self, store):
        from ade.tools import forecast_tools
        result = forecast_tools.features(store, {})
        assert "features_ref" in result
        assert "columns" in result
        assert "n_skus" in result
        assert "summary" in result
        assert result["n_skus"] > 0
        assert store.get(result["features_ref"]) is not None

    def test_cluster(self, store_with_features):
        from ade.tools import forecast_tools
        store, feat_result = store_with_features
        result = forecast_tools.cluster(store, {
            "features_ref": feat_result["features_ref"],
        })
        assert "labels" in result
        assert "n_clusters" in result
        assert "outliers" in result
        assert "cluster_profiles" in result
        assert "stability" in result
        assert "summary" in result
        assert result["n_clusters"] >= 2
        assert isinstance(result["labels"], dict)
        assert result["stability"]["cluster_stability"]

    def test_fit_predict_sarimax(self, store_with_series):
        from ade.tools import forecast_tools
        store, series_result = store_with_series
        result = forecast_tools.fit_predict(store, {
            "series_ref": series_result["series_ref"],
            "model": "sarimax_fourier",
            "horizon": 13,
        })
        assert "model_ref" in result
        assert "forecast" in result
        assert "model" in result
        assert "fit_summary" in result
        assert "summary" in result
        assert result["model"] == "sarimax_fourier"
        assert len(result["forecast"]) == 13
        for f in result["forecast"]:
            assert "week_start" in f
            assert "yhat" in f
            assert "lo" in f
            assert "hi" in f
        # model_ref trazable
        assert store.get(result["model_ref"]) is not None

    def test_fit_predict_ets(self, store):
        from ade.tools import data_tools, forecast_tools
        load = data_tools.load_series(store, {
            "sku_id": "SKU-SAL-MOON",
            "run_id": "run-ets",
        })
        result = forecast_tools.fit_predict(store, {
            "series_ref": load["series_ref"],
            "model": "ets",
            "horizon": 13,
            "run_id": load["run_id"],
        })
        assert "error" not in result
        assert result["model"] == "ets"
        assert len(result["forecast"]) == 13
        assert store.get(result["model_ref"]) is not None

    def test_select_model(self, store_with_series):
        from ade.tools import forecast_tools
        store, series_result = store_with_series
        result = forecast_tools.select_model(store, {
            "series_ref": series_result["series_ref"],
            "candidates": ["sarimax_fourier"],
            "horizon": 13,
        })
        assert "winner" in result
        assert "ranking" in result
        assert "rationale" in result
        assert "summary" in result
        assert len(result["ranking"]) >= 1
        assert result["winner"] in ("sarimax", "lgbm", "sarimax_fourier", "ets")


# ===========================================================================
# Trazabilidad
# ===========================================================================

class TestTraceability:
    def test_full_pipeline_creates_trace(self, store):
        """Un flujo completo genera entradas en la traza."""
        from ade.tools import data_tools, forecast_tools, stat_tools

        # 1. Cargar serie
        load = data_tools.load_series(store, {"sku_id": "SKU-SAL-VENUS"})
        assert "series_ref" in load
        run_id = load["run_id"]

        # 2. Features
        feat = forecast_tools.features(store, {"run_id": run_id})
        assert "features_ref" in feat

        # 3. Fit + predict
        fit = forecast_tools.fit_predict(store, {
            "series_ref": load["series_ref"],
            "model": "sarimax_fourier",
            "horizon": 13,
            "run_id": run_id,
        })
        assert "model_ref" in fit

        # Verificar traza
        trace = store.get_trace(run_id)
        assert len(trace) >= 3
        tools_called = [t["tool"] for t in trace]
        assert "data.load_series" in tools_called
        assert "forecast.features" in tools_called
        assert "forecast.fit_predict" in tools_called

    def test_run_id_propagates(self, store):
        """El run_id fluye entre tools y se mantiene en los refs."""
        from ade.tools import data_tools

        r1 = data_tools.load_series(store, {"sku_id": "SKU-SAL-VENUS",
                                             "run_id": "my-run"})
        assert r1["run_id"] == "my-run"
        assert "my-run" in r1["series_ref"]

        r2 = data_tools.load_series(store, {"sku_id": "SKU-LAC-JUPITER",
                                             "run_id": "my-run"})
        assert r2["run_id"] == "my-run"
        refs = store.refs_for_run("my-run")
        assert len(refs) == 2

    def test_auto_generated_run_id(self, store):
        """Si no se proporciona run_id, se genera uno."""
        from ade.tools import data_tools
        result = data_tools.load_series(store, {"sku_id": "SKU-JAM-SATURN"})
        assert result["run_id"].startswith("run-")
        assert result.get("run_id_created") is True
