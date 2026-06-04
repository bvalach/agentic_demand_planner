"""Tests de forecasting + seleccion — Hito 3.

Valida: SARIMAX ajusta y predice, LightGBM entrena global, backtest
temporal funciona, metricas en rango, seleccion por MASE.

Nota: los tests de backtest completos son lentos (entrenan modelos).
Se usan subsets pequenos para rapidez.
"""

from pathlib import Path

import numpy as np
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
def calendar():
    return pd.read_parquet(DATA_DIR / "calendar_weekly.parquet")


@pytest.fixture(scope="module")
def campaign():
    return pd.read_parquet(DATA_DIR / "campaign_master.parquet")


@pytest.fixture(scope="module")
def ground_truth():
    with open(DATA_DIR / "ground_truth.json") as f:
        return pd.read_json(f)


def _aggregate_sku(demand: pd.DataFrame) -> pd.DataFrame:
    """Agrega demanda a nivel SKU semanal."""
    return (
        demand
        .groupby(["sku_id", "week_start", "iso_year", "iso_week"])["units"]
        .sum()
        .reset_index()
        .sort_values(["sku_id", "week_start"])
    )


def _get_sku_series(agg: pd.DataFrame, sku_id: str) -> pd.Series:
    """Devuelve una serie temporal pd.Series para un SKU."""
    s = agg.loc[agg["sku_id"] == sku_id].set_index("week_start")["units"]
    s.index = pd.DatetimeIndex(s.index, freq="W-MON")
    return s


# ---------------------------------------------------------------------------
# SARIMAX-Fourier
# ---------------------------------------------------------------------------

class TestSARIMAX:
    def test_fit_and_predict(self, demand, sku_master):
        from ade.models.sarimax_fourier import fit_sarimax, predict_sarimax
        agg = _aggregate_sku(demand)
        # Usar Scout A (sin efectos de campana) para test mas limpio
        scout_a = sku_master[
            (sku_master["archetype"] == "A") & (sku_master["line"] == "Scout")
        ]["sku_id"].iloc[0]
        y = _get_sku_series(agg, scout_a)

        result = fit_sarimax(y, order=(1, 1, 1), n_harmonics=2)
        assert "result" in result
        assert np.isfinite(result["aic"])

        pred = predict_sarimax(result, horizon=13)
        assert len(pred) == 13
        assert "forecast" in pred.columns
        assert "lo" in pred.columns
        assert "hi" in pred.columns
        assert (pred["forecast"] >= -50).all()  # tolerancia para negativos pequenos

    def test_forecast_non_negative_mostly(self, demand, sku_master):
        """El forecast debe ser mayoritariamente no-negativo."""
        from ade.models.sarimax_fourier import fit_sarimax, predict_sarimax
        agg = _aggregate_sku(demand)
        scout_a = sku_master[
            (sku_master["archetype"] == "A") & (sku_master["line"] == "Scout")
        ]["sku_id"].iloc[0]
        y = _get_sku_series(agg, scout_a)
        result = fit_sarimax(y, order=(1, 1, 1), n_harmonics=2)
        pred = predict_sarimax(result, horizon=13)
        neg_frac = (pred["forecast"] < 0).mean()
        assert neg_frac < 0.3, f"Demasiados forecasts negativos: {neg_frac:.0%}"

    def test_intervals_wider_than_zero(self, demand, sku_master):
        """Los intervalos deben tener amplitud > 0."""
        from ade.models.sarimax_fourier import fit_sarimax, predict_sarimax
        agg = _aggregate_sku(demand)
        scout_a = sku_master[
            (sku_master["archetype"] == "A") & (sku_master["line"] == "Scout")
        ]["sku_id"].iloc[0]
        y = _get_sku_series(agg, scout_a)
        result = fit_sarimax(y, order=(1, 1, 1), n_harmonics=2)
        pred = predict_sarimax(result, horizon=13)
        widths = pred["hi"] - pred["lo"]
        assert (widths > 0).all(), "Intervalos con ancho <= 0"

    def test_fit_predict_accepts_calendar_exog(self):
        """La ruta MCP con exógenas de calendario debe ajustar y predecir futuro."""
        from ade.tools.store import RefStore
        from ade.tools import calendar_tools, data_tools, forecast_tools

        store = RefStore(data_dir=DATA_DIR)
        load = data_tools.load_series(store, {"sku_id": "SKU-SAL-VENUS"})
        exog = calendar_tools.efectos_calendario(store, {"run_id": load["run_id"]})
        result = forecast_tools.fit_predict(store, {
            "series_ref": load["series_ref"],
            "model": "sarimax_fourier",
            "horizon": 4,
            "exog_ref": exog["exog_ref"],
            "run_id": load["run_id"],
        })

        assert "error" not in result
        assert pd.Timestamp(result["forecast"][0]["week_start"]) > pd.Timestamp(load["end"])


# ---------------------------------------------------------------------------
# ETS / Holt-Winters
# ---------------------------------------------------------------------------

class TestETS:
    def test_fit_and_predict(self, demand):
        from ade.models.ets import fit_ets, predict_ets

        agg = _aggregate_sku(demand)
        y = _get_sku_series(agg, "SKU-SAL-MOON")

        result = fit_ets(y)
        pred = predict_ets(result, horizon=13)

        assert result["seasonal_periods"] == 52
        assert len(pred) == 13
        assert {"forecast", "lo", "hi"}.issubset(pred.columns)
        assert (pred["forecast"] >= 0).all()
        assert (pred["hi"] >= pred["lo"]).all()

    def test_backtest_beats_seasonal_naive_on_clean_demo_sku(self, demand):
        from ade.models.selection import backtest_ets

        agg = _aggregate_sku(demand)
        y = _get_sku_series(agg, "SKU-SAL-MOON")
        metrics = backtest_ets(y, horizon=13, n_folds=4)

        assert metrics["n_folds"] == 4
        assert metrics["mase"] < 1.0


# ---------------------------------------------------------------------------
# LightGBM
# ---------------------------------------------------------------------------

class TestLightGBM:
    def test_build_features(self, demand, sku_master, calendar, campaign):
        from ade.features.calendar import build_regressors
        from ade.models.lgbm import build_lgb_features

        cal_reg = build_regressors(calendar, campaign, sku_master)
        agg = _aggregate_sku(demand)
        df = build_lgb_features(agg, calendar_regressors=cal_reg,
                                sku_master=sku_master)
        assert len(df) > 0
        assert "lag_1" in df.columns
        assert "rolling_mean_4" in df.columns
        assert "line" in df.columns

    def test_train_and_predict(self, demand, sku_master, calendar, campaign):
        from ade.features.calendar import build_regressors
        from ade.models.lgbm import build_lgb_features, train_lgbm, predict_lgbm

        cal_reg = build_regressors(calendar, campaign, sku_master)
        agg = _aggregate_sku(demand)
        df = build_lgb_features(agg, calendar_regressors=cal_reg,
                                sku_master=sku_master)

        # Entrenar en todas las series con datos completos
        clean = df.dropna(subset=["units"])
        model_dict = train_lgbm(clean, n_estimators=50)

        # Predecir las ultimas 13 semanas de un SKU A
        sku_a = "SKU-JAM-SATURN"
        sku_data = clean[clean["sku_id"] == sku_a].tail(13)
        pred = predict_lgbm(model_dict, sku_data)
        assert len(pred) == 13
        assert (pred["forecast"] >= 0).all()

    def test_fit_predict_forecasts_future_dates(self):
        """forecast.fit_predict(lgbm) no debe devolver las últimas semanas observadas."""
        from ade.tools.store import RefStore
        from ade.tools import data_tools, forecast_tools

        store = RefStore(data_dir=DATA_DIR)
        load = data_tools.load_series(store, {"sku_id": "SKU-JAM-SATURN"})
        result = forecast_tools.fit_predict(store, {
            "series_ref": load["series_ref"],
            "model": "lgbm",
            "horizon": 4,
            "params": {"n_estimators": 50},
        })

        assert "error" not in result
        first_forecast_date = pd.Timestamp(result["forecast"][0]["week_start"])
        assert first_forecast_date > pd.Timestamp(load["end"])

    def test_backtest_lgbm_cold_start_has_fold(self, demand, sku_master, calendar, campaign):
        """Cold-start debe poder evaluarse con LightGBM global aunque lag_52 sea NaN."""
        from ade.features.calendar import build_regressors
        from ade.models.lgbm import build_lgb_features
        from ade.models.selection import backtest_lgbm

        cal_reg = build_regressors(calendar, campaign, sku_master)
        agg = _aggregate_sku(demand)
        df = build_lgb_features(agg, calendar_regressors=cal_reg,
                                sku_master=sku_master)
        sku_d = sku_master.loc[sku_master["archetype"] == "D", "sku_id"].iloc[0]
        metrics = backtest_lgbm(df, sku_d, horizon=4, n_folds=2)

        assert metrics["n_folds"] >= 1
        assert np.isfinite(metrics["mase"])
        assert "interval_calibration" in metrics
        assert metrics["interval_calibration"]["residual_count"] > 0
        assert "mase_scale" in metrics

    def test_backtest_lgbm_mase_uses_target_series_scale(self, monkeypatch):
        """MASE de LGBM debe escalarse con la serie evaluada, no con todos los SKUs."""
        from ade.models import selection
        from ade.models import lgbm

        weeks = pd.date_range("2025-01-06", periods=20, freq="W-MON")
        df = pd.DataFrame({
            "sku_id": ["SKU-A"] * 20 + ["SKU-B"] * 20,
            "week_start": [d.date().isoformat() for d in weeks] * 2,
            "iso_year": [int(d.isocalendar().year) for d in weeks] * 2,
            "iso_week": [int(d.isocalendar().week) for d in weeks] * 2,
            "units": list(range(1, 21)) + list(range(10_000, 10_020)),
            "cluster_id": [0] * 20 + [1] * 20,
            "lag_1": [np.nan] + list(range(1, 20)) + [np.nan] + list(range(10_000, 10_019)),
        })

        captured = {}

        monkeypatch.setattr(lgbm, "train_lgbm", lambda *args, **kwargs: {"feature_cols": ["lag_1", "cluster_id"]})
        monkeypatch.setattr(lgbm, "train_quantile_models", lambda *args, **kwargs: {})
        monkeypatch.setattr(lgbm, "predict_lgbm_recursive", lambda *args, **kwargs: pd.DataFrame({
            "forecast": np.zeros(4),
            "lo": np.zeros(4),
            "hi": np.ones(4),
        }))

        def fake_mase(y_true, y_pred, y_train, season=52):
            captured["y_train"] = y_train.copy()
            return 0.5

        monkeypatch.setattr(selection, "mase", fake_mase)
        metrics = selection.backtest_lgbm(df, "SKU-A", horizon=4, n_folds=1)

        assert metrics["n_folds"] == 1
        assert captured["y_train"].tolist() == list(range(1, 17))

    def test_fit_predict_lgbm_uses_cluster_id(self):
        """La ruta real LightGBM debe incluir cluster_id como feature."""
        from ade.tools.store import RefStore
        from ade.tools import data_tools, forecast_tools

        store = RefStore(data_dir=DATA_DIR)
        load = data_tools.load_series(store, {"sku_id": "SKU-JAM-SATURN"})
        result = forecast_tools.fit_predict(store, {
            "series_ref": load["series_ref"],
            "model": "lgbm",
            "horizon": 4,
            "params": {"n_estimators": 30},
        })
        model_cfg = store.get(result["model_ref"])

        assert "cluster_id" in model_cfg["model_dict"]["feature_cols"]


# ---------------------------------------------------------------------------
# Metricas
# ---------------------------------------------------------------------------

class TestMetrics:
    def test_mase_perfect(self):
        from ade.models.selection import mase
        y_true = np.array([100, 110, 105])
        y_pred = np.array([100, 110, 105])
        y_train = np.arange(100, 200, dtype=float)
        assert mase(y_true, y_pred, y_train) < 0.01

    def test_mase_worse_than_naive(self):
        from ade.models.selection import mase
        y_true = np.array([100.0])
        y_pred = np.array([200.0])
        y_train = np.arange(100, 200, dtype=float)
        val = mase(y_true, y_pred, y_train, season=52)
        assert val > 1.0

    def test_mase_scale_documents_denominator(self):
        from ade.models.selection import mase_scale

        short = mase_scale(np.arange(10, dtype=float), season=52)
        assert short["mase_scale"] == "naive_1"
        assert "historico_insuficiente" in short["scale_warning"]

        seasonal = mase_scale(np.arange(120, dtype=float), season=52)
        assert seasonal["mase_scale"] == "seasonal_naive_52"
        assert seasonal["scale_value"] > 0

    def test_calibrate_interval_frame_keeps_raw_bounds(self):
        from ade.models.selection import calibrate_interval_frame

        forecast = pd.DataFrame({
            "forecast": [10.0, 20.0],
            "lo": [1.0, 2.0],
            "hi": [30.0, 40.0],
        })
        out = calibrate_interval_frame(
            forecast,
            {
                "method": "absolute_residual_conformal",
                "calibrated_half_width": 5.0,
                "coverage_empirical_calibrated": 0.8,
            },
        )

        assert out["lo_raw"].tolist() == [1.0, 2.0]
        assert out["hi_raw"].tolist() == [30.0, 40.0]
        assert out["lo"].tolist() == [5.0, 15.0]
        assert out["hi"].tolist() == [15.0, 25.0]
        assert out["coverage_empirical"].iloc[0] == 0.8

    def test_smape_range(self):
        from ade.models.selection import smape
        y_true = np.array([100, 110, 105])
        y_pred = np.array([102, 108, 103])
        val = smape(y_true, y_pred)
        assert 0 <= val <= 100

    def test_coverage_perfect(self):
        from ade.models.selection import coverage
        y_true = np.array([100, 110, 105])
        lo = np.array([90, 100, 95])
        hi = np.array([110, 120, 115])
        assert coverage(y_true, lo, hi) == 1.0


# ---------------------------------------------------------------------------
# Backtest (rapido: 2 folds, pocas series)
# ---------------------------------------------------------------------------

class TestBacktest:
    def test_expanding_window_splits(self):
        from ade.models.selection import expanding_window_splits
        splits = expanding_window_splits(156, n_folds=4, horizon=13, min_train=52)
        assert len(splits) >= 2
        # Cada split: train_end < test_end
        for tr, te in splits:
            assert tr < te

    def test_backtest_sarimax_on_series_a(self, demand, sku_master):
        """Backtest SARIMAX en un SKU tipo A (Scout, sin campana) — MASE < 2.0."""
        from ade.models.selection import backtest_sarimax
        agg = _aggregate_sku(demand)
        scout_a = sku_master[
            (sku_master["archetype"] == "A") & (sku_master["line"] == "Scout")
        ]["sku_id"].iloc[1]  # segundo SKU para variedad
        y = _get_sku_series(agg, scout_a)

        metrics = backtest_sarimax(
            y, horizon=13, n_folds=2,
            order=(1, 1, 1), n_harmonics=2,
        )
        assert metrics["n_folds"] >= 1, "Ningun fold completo"
        assert metrics["eligible"] is True
        assert metrics["n_attempted"] == 2
        assert metrics["interval_calibration"]["residual_count"] > 0
        assert metrics["mase_scale"] == "seasonal_naive_52"
        assert metrics["mase"] < 2.0, (
            f"MASE={metrics['mase']:.3f} demasiado alto para serie A ({scout_a})"
        )

    def test_ets_marks_short_common_folds_not_eligible(self):
        from ade.models.selection import backtest_ets

        dates = pd.date_range("2025-01-06", periods=60, freq="W-MON")
        y = pd.Series(np.arange(60, dtype=float), index=dates)
        metrics = backtest_ets(
            y,
            horizon=4,
            n_folds=2,
            splits=[(30, 34), (40, 44)],
        )

        assert metrics["eligible"] is False
        assert metrics["status"] == "not_eligible"
        assert metrics["n_attempted"] == 2
        assert metrics["n_folds"] == 0
        assert all(fold["status"] == "not_eligible" for fold in metrics["per_fold"])

    def test_select_model_passes_common_splits_and_sarimax_exog(self, monkeypatch):
        from ade.models import selection
        from ade.tools import calendar_tools, data_tools, forecast_tools
        from ade.tools.store import RefStore

        store = RefStore(data_dir=DATA_DIR)
        load = data_tools.load_series(store, {"sku_id": "SKU-SAL-VENUS"})
        exog = calendar_tools.efectos_calendario(store, {"run_id": load["run_id"]})
        captured = {}

        def fake_metrics(mase_value, splits):
            return {
                "mase": mase_value,
                "smape": 1.0,
                "bias": 0.0,
                "rmse": 2.0,
                "coverage": 0.8,
                "coverage_empirical": 0.8,
                "n_folds": len(splits),
                "n_attempted": len(splits),
                "eligible": True,
                "status": "eligible",
                "mase_scale": "seasonal_naive_52",
                "scale_value": 1.0,
                "scale_warning": None,
                "interval_calibration": {"calibrated_half_width": 1.0},
                "per_fold": [
                    {"train_end": train_end, "test_end": test_end, "status": "ok"}
                    for train_end, test_end in splits
                ],
            }

        def fake_sarimax(y, exog=None, horizon=13, n_folds=4, splits=None, **kwargs):
            captured["sarimax"] = {
                "splits": list(splits),
                "exog_columns": list(exog.columns) if exog is not None else [],
            }
            return fake_metrics(0.7, splits)

        def fake_lgbm(df, sku_id, horizon=13, n_folds=4, splits=None, **kwargs):
            captured["lgbm"] = {"splits": list(splits)}
            return fake_metrics(0.9, splits)

        def fake_ets(y, horizon=13, n_folds=4, splits=None, **kwargs):
            captured["ets"] = {"splits": list(splits)}
            return fake_metrics(0.8, splits)

        monkeypatch.setattr(selection, "backtest_sarimax", fake_sarimax)
        monkeypatch.setattr(selection, "backtest_lgbm", fake_lgbm)
        monkeypatch.setattr(selection, "backtest_ets", fake_ets)

        result = forecast_tools.select_model(store, {
            "series_ref": load["series_ref"],
            "candidates": ["sarimax_fourier", "ets", "lgbm"],
            "horizon": 4,
            "folds": 3,
            "exog_ref": exog["exog_ref"],
            "run_id": load["run_id"],
        })

        expected_splits = [
            (fold["train_end"], fold["test_end"])
            for fold in result["backtest_policy"]["splits"]
        ]
        assert captured["sarimax"]["splits"] == expected_splits
        assert captured["ets"]["splits"] == expected_splits
        assert captured["lgbm"]["splits"] == expected_splits
        assert captured["sarimax"]["exog_columns"] == forecast_tools.SARIMAX_EXOG_COLS
        assert result["ranking"][0]["model"] == "sarimax_fourier"
        assert result["ranking"][0]["uses_exog"] is True

    def test_select_best_model(self):
        from ade.models.selection import select_best_model
        # SARIMAX gana (MASE menor)
        result = select_best_model(
            {"mase": 0.8}, {"mase": 1.2}
        )
        assert result["winner"] == "sarimax_fourier"

        # LGBM gana
        result = select_best_model(
            {"mase": 1.5}, {"mase": 0.9}
        )
        assert result["winner"] == "lgbm"

        # Gana siempre el menor MASE: la interpretabilidad se documenta, no altera ranking.
        result = select_best_model(
            {"mase": 1.0}, {"mase": 0.97}
        )
        assert result["winner"] == "lgbm"

        # ETS entra como tercer candidato clásico.
        result = select_best_model(
            {"mase": 1.0}, {"mase": 0.97}, {"mase": 0.7}
        )
        assert result["winner"] == "ets"
