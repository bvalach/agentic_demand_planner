"""stat_tools — seasonality, detect_outliers, backtest, metrics.

Herramientas de análisis estadístico sobre series temporales.
Contrato en docs/MCP_TOOLS.md §stat_tools.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from ade.tools.store import RefStore


def _round_metric(value):
    if value is None:
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return round(value, 4) if np.isfinite(value) else None


def seasonality(store: RefStore, params: dict) -> dict:
    """Diagnóstico de estacionalidad y estacionariedad."""
    ref = params["series_ref"]
    df = store.get(ref)

    if df is None:
        return {"error": {"code": "REF_NOT_FOUND",
                          "message": f"Ref not found or expired: {ref}"}}

    period = params.get("period", 52)
    values = df.sort_values("week_start")["units"].values.astype(float)
    n = len(values)

    # --- STL ---
    seasonal_strength = None
    trend_strength = None
    if n >= 2 * period:
        try:
            from statsmodels.tsa.seasonal import STL
            res = STL(values, period=period, robust=True).fit()
            var_r = np.var(res.resid, ddof=1)
            var_rs = np.var(res.resid + res.seasonal, ddof=1)
            var_rt = np.var(res.resid + res.trend, ddof=1)
            seasonal_strength = round(max(0, 1 - var_r / var_rs), 4) if var_rs > 1e-10 else 0.0
            trend_strength = round(max(0, 1 - var_r / var_rt), 4) if var_rt > 1e-10 else 0.0
        except Exception:
            pass

    # --- ADF ---
    from statsmodels.tsa.stattools import adfuller
    try:
        adf_pvalue = round(float(adfuller(values, autolag="AIC")[1]), 4)
    except Exception:
        adf_pvalue = None

    # --- ACF ---
    from statsmodels.tsa.stattools import acf
    max_lags = min(period, n // 2)
    acf_significant = []
    if max_lags >= 1:
        acf_vals = acf(values, nlags=max_lags, fft=True)
        threshold = 2 / np.sqrt(n)
        acf_significant = [int(i) for i in range(1, len(acf_vals))
                           if abs(acf_vals[i]) > threshold]

    is_seasonal = bool(seasonal_strength is not None and seasonal_strength > 0.4)
    recommended_family = "sarimax" if is_seasonal else "lgbm"

    parts = []
    if seasonal_strength is not None:
        parts.append(f"seasonal_strength={seasonal_strength:.2f}")
    if adf_pvalue is not None:
        parts.append(f"ADF p={adf_pvalue:.3f}")
    if acf_significant:
        parts.append(f"ACF lags={acf_significant[:5]}")
    summary = (f"{'Seasonal' if is_seasonal else 'Non-seasonal'} series. "
               + "; ".join(parts)
               + f". Recommended: {recommended_family}")

    result = {
        "seasonal_strength": seasonal_strength,
        "trend_strength": trend_strength,
        "adf_pvalue": adf_pvalue,
        "acf_significant_lags": acf_significant[:10],
        "is_seasonal": is_seasonal,
        "recommended_family": recommended_family,
        "summary": summary,
    }

    _, run_id, _ = RefStore.parse_ref(ref)
    store.trace(run_id, "stat.seasonality", params, result)
    return result


def detect_outliers(store: RefStore, params: dict) -> dict:
    """Detecta outliers en una serie temporal."""
    ref = params["series_ref"]
    df = store.get(ref)

    if df is None:
        return {"error": {"code": "REF_NOT_FOUND",
                          "message": f"Ref not found or expired: {ref}"}}

    method = params.get("method", "iqr")
    df_s = df.sort_values("week_start")
    values = df_s["units"].values.astype(float)
    dates = df_s["week_start"].values

    if method == "iqr":
        q1, q3 = np.percentile(values, [25, 75])
        iqr = q3 - q1
        mask = (values < q1 - 1.5 * iqr) | (values > q3 + 1.5 * iqr)
    elif method == "zscore":
        z = (values - np.mean(values)) / (np.std(values, ddof=1) + 1e-10)
        mask = np.abs(z) > 3
    elif method == "stl_resid":
        period = params.get("period", 52)
        if len(values) < 2 * period:
            return {"outlier_weeks": [], "n_outliers": 0,
                    "summary": "Series too short for STL residual method"}
        from statsmodels.tsa.seasonal import STL
        res = STL(values, period=period, robust=True).fit()
        resid = res.resid
        q1, q3 = np.percentile(resid, [25, 75])
        iqr = q3 - q1
        mask = (resid < q1 - 1.5 * iqr) | (resid > q3 + 1.5 * iqr)
    else:
        return {"error": {"code": "INVALID_METHOD",
                          "message": f"Unknown method: {method}"}}

    outlier_weeks = [str(d)[:10] for d in dates[mask]]
    n_outliers = len(outlier_weeks)

    summary = f"{n_outliers} outlier(s) detected via {method}"
    result = {"outlier_weeks": outlier_weeks, "n_outliers": n_outliers,
              "summary": summary}

    _, run_id, _ = RefStore.parse_ref(ref)
    store.trace(run_id, "stat.detect_outliers", params, result)
    return result


def backtest(store: RefStore, params: dict) -> dict:
    """Validación temporal de un modelo ya ajustado."""
    model_ref = params["model_ref"]
    model_cfg = store.get(model_ref)

    if model_cfg is None:
        return {"error": {"code": "REF_NOT_FOUND",
                          "message": f"Model ref not found: {model_ref}"}}

    series_ref = model_cfg.get("series_ref")
    series_df = store.get(series_ref)
    if series_df is None:
        return {"error": {"code": "REF_NOT_FOUND",
                          "message": f"Series ref expired: {series_ref}"}}

    folds = params.get("folds", 4)
    horizon = params.get("horizon", 13)
    model_type = model_cfg["model_type"]

    # Reconstruir serie temporal con índice
    import pandas as pd
    series_df_s = series_df.sort_values("week_start")
    y = series_df_s.set_index("week_start")["units"].copy()
    y.index = pd.DatetimeIndex(y.index, freq="W-MON")

    if model_type == "sarimax_fourier":
        from ade.models.selection import backtest_sarimax
        exog = None
        exog_ref = model_cfg.get("exog_ref")
        if exog_ref:
            exog_df = store.get(exog_ref)
            if exog_df is None:
                return {"error": {"code": "REF_NOT_FOUND",
                                  "message": f"Exog ref expired: {exog_ref}"}}
            from ade.tools.forecast_tools import _sarimax_exog_for_dates
            exog = _sarimax_exog_for_dates(exog_df, model_cfg["sku_id"], y.index)
        metrics = backtest_sarimax(
            y,
            exog=exog,
            horizon=horizon,
            n_folds=folds,
            order=model_cfg.get("order", (1, 1, 1)),
            n_harmonics=model_cfg.get("n_harmonics", 3),
        )
    elif model_type == "ets":
        from ade.models.selection import backtest_ets
        metrics = backtest_ets(
            y,
            horizon=horizon,
            n_folds=folds,
            seasonal_periods=model_cfg.get("seasonal_periods", 52),
        )
    elif model_type == "lgbm":
        from ade.models.selection import backtest_lgbm
        sku_id = model_cfg["sku_id"]
        # Reconstruir features
        demand = store.load_parquet("demand_weekly")
        calendar = store.load_parquet("calendar_weekly")
        campaign = store.load_parquet("campaign_master")
        sku_master = store.load_parquet("sku_master")

        from ade.features.calendar import build_regressors
        from ade.models.lgbm import build_lgb_features
        from ade.models.cluster import cluster_labels_from_demand

        agg = (demand.groupby(["sku_id", "week_start", "iso_year", "iso_week"])
               ["units"].sum().reset_index().sort_values(["sku_id", "week_start"]))
        cal_reg = build_regressors(calendar, campaign, sku_master)
        cluster_labels = cluster_labels_from_demand(demand)
        df_feat = build_lgb_features(agg, calendar_regressors=cal_reg,
                                     cluster_labels=cluster_labels,
                                     sku_master=sku_master)
        metrics = backtest_lgbm(df_feat, sku_id, horizon=horizon, n_folds=folds)
    else:
        return {"error": {"code": "UNKNOWN_MODEL",
                          "message": f"Unknown model type: {model_type}"}}

    beats_naive = bool(
        metrics.get("eligible", False)
        and np.isfinite(metrics.get("mase", np.nan))
        and metrics.get("mase", float("inf")) < 1.0
    )
    mase_val = metrics.get("mase")
    mase_txt = f"{mase_val:.3f}" if mase_val is not None and np.isfinite(mase_val) else "n/a"
    summary = (f"MASE {mase_txt} "
               f"({'<' if beats_naive else '>='} 1 => "
               f"{'beats' if beats_naive else 'does not beat'} seasonal naive) "
               f"in {metrics.get('n_folds', '?')} folds")

    result = {
        "mase": _round_metric(mase_val),
        "smape": _round_metric(metrics.get("smape")),
        "mape": None,
        "bias": _round_metric(metrics.get("bias")),
        "rmse": _round_metric(metrics.get("rmse")),
        "coverage": _round_metric(metrics.get("coverage")),
        "coverage_empirical": _round_metric(metrics.get("coverage_empirical")),
        "interval_calibration": metrics.get("interval_calibration", {}),
        "mase_scale": metrics.get("mase_scale"),
        "scale_value": _round_metric(metrics.get("scale_value")),
        "scale_warning": metrics.get("scale_warning"),
        "eligible": metrics.get("eligible", False),
        "status": metrics.get("status"),
        "per_fold": metrics.get("per_fold", []),
        "n_folds": metrics.get("n_folds", 0),
        "n_attempted": metrics.get("n_attempted", 0),
        "beats_seasonal_naive": beats_naive,
        "summary": summary,
    }

    _, run_id, _ = RefStore.parse_ref(model_ref)
    store.trace(run_id, "stat.backtest", params, result)
    return result


def metrics(store: RefStore, params: dict) -> dict:
    """Métricas puntuales entre actual y forecast."""
    actual_ref = params["actual_ref"]
    forecast_ref = params["forecast_ref"]

    actual_df = store.get(actual_ref)
    forecast_df = store.get(forecast_ref)

    if actual_df is None:
        return {"error": {"code": "REF_NOT_FOUND",
                          "message": f"Actual ref not found: {actual_ref}"}}
    if forecast_df is None:
        return {"error": {"code": "REF_NOT_FOUND",
                          "message": f"Forecast ref not found: {forecast_ref}"}}

    if "week_start" not in actual_df.columns or "week_start" not in forecast_df.columns:
        return {"error": {"code": "MISSING_WEEK_START",
                          "message": "Both actual and forecast refs need week_start"}}

    actual = actual_df[["week_start", "units"]].copy()
    forecast = forecast_df[["week_start", "forecast"]].copy()
    actual["week_start"] = pd.to_datetime(actual["week_start"]).dt.date.astype(str)
    forecast["week_start"] = pd.to_datetime(forecast["week_start"]).dt.date.astype(str)

    merged = actual.merge(forecast, on="week_start", how="inner")
    if merged.empty:
        return {"error": {"code": "NO_OVERLAP",
                          "message": "Actual and forecast refs have no overlapping weeks"}}

    y_true = merged["units"].values.astype(float)
    y_pred = merged["forecast"].values.astype(float)
    n = len(merged)

    from ade.models.selection import smape as _smape, bias as _bias, rmse as _rmse

    s = _smape(y_true, y_pred)
    b = _bias(y_true, y_pred)
    r = _rmse(y_true, y_pred)

    # MAPE (informativo, no fiable con ceros)
    denom = np.abs(y_true)
    mask = denom > 0
    mape_val = float(np.mean(np.abs(y_true[mask] - y_pred[mask]) / denom[mask]) * 100) if mask.any() else None

    summary = f"sMAPE={s:.2f}%, bias={b:.1f}, RMSE={r:.1f}"
    result = {
        "smape": round(s, 4),
        "mape": round(mape_val, 4) if mape_val is not None else None,
        "bias": round(b, 4),
        "rmse": round(r, 4),
        "n_points": n,
        "summary": summary,
    }

    _, run_id, _ = RefStore.parse_ref(actual_ref)
    store.trace(run_id, "stat.metrics", params, result)
    return result
