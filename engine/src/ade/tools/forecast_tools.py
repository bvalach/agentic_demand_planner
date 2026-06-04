"""forecast_tools — features, cluster, fit_predict, select_model.

Herramientas de forecasting: features, clustering, ajuste+predicción,
selección de modelo.
Contrato en docs/MCP_TOOLS.md §forecast_tools.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from ade.tools.store import RefStore

SARIMAX_EXOG_COLS = [
    "n_working_days",
    "is_bridge_week",
    "has_campaign",
    "uplift_factor",
]


def _sarimax_exog_for_dates(
    exog_df: pd.DataFrame,
    sku_id: str,
    dates: pd.DatetimeIndex,
) -> pd.DataFrame:
    """Extrae exógenas numéricas alineadas por fecha para SARIMAX."""
    exog_sku = exog_df[exog_df["sku_id"] == sku_id].copy()
    if exog_sku.empty:
        return pd.DataFrame(index=range(len(dates)))

    exog_sku["week_start_dt"] = pd.to_datetime(exog_sku["week_start"])
    rows = []
    for dt in dates:
        match = exog_sku[exog_sku["week_start_dt"] == dt]
        if match.empty and "iso_week" in exog_sku.columns:
            match = exog_sku[exog_sku["iso_week"] == int(dt.isocalendar().week)]

        row = {}
        if match.empty:
            iso_week = int(dt.isocalendar().week)
            row = {
                "n_working_days": 4 if iso_week in (1, 13, 14, 15) else 3 if iso_week in (52, 53) else 5,
                "is_bridge_week": int(iso_week in (52, 53)),
                "has_campaign": 0,
                "uplift_factor": 1.0,
            }
        else:
            src = match.iloc[0]
            for col in SARIMAX_EXOG_COLS:
                if col in src and pd.notna(src[col]):
                    row[col] = int(src[col]) if col in ("is_bridge_week", "has_campaign") else float(src[col])
        rows.append(row)

    return pd.DataFrame(rows, columns=SARIMAX_EXOG_COLS).fillna({
        "n_working_days": 5,
        "is_bridge_week": 0,
        "has_campaign": 0,
        "uplift_factor": 1.0,
    })


def _metric_value(metrics: dict, key: str):
    value = metrics.get(key)
    if value is None:
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return round(value, 4) if np.isfinite(value) else None


def _ranking_row(model: str, metrics: dict) -> dict:
    mase_value = _metric_value(metrics, "mase")
    eligible = bool(metrics.get("eligible", mase_value is not None))
    return {
        "model": model,
        "mase": mase_value,
        "selection_score": mase_value if eligible else None,
        "eligible": eligible,
        "status": metrics.get("status", "eligible" if eligible else "not_eligible"),
        "smape": _metric_value(metrics, "smape"),
        "bias": _metric_value(metrics, "bias"),
        "rmse": _metric_value(metrics, "rmse"),
        "coverage": _metric_value(metrics, "coverage"),
        "coverage_empirical": _metric_value(metrics, "coverage_empirical"),
        "n_folds": metrics.get("n_folds", 0),
        "n_attempted": metrics.get("n_attempted", 0),
        "mase_scale": metrics.get("mase_scale"),
        "scale_value": _metric_value(metrics, "scale_value"),
        "scale_warning": metrics.get("scale_warning"),
        "interval_calibration": metrics.get("interval_calibration", {}),
        "per_fold": metrics.get("per_fold", []),
    }


def _format_ranking_row(row: dict) -> str:
    mase_txt = f"{row['mase']:.3f}" if row.get("mase") is not None else "n/a"
    suffix = "" if row.get("eligible") else ", no elegible"
    return f"{row['model']} (MASE={mase_txt}{suffix})"


def features(store: RefStore, params: dict) -> dict:
    """Calcula el vector de features de serie temporal para clustering."""
    run_id, created = store.ensure_run_id(params.get("run_id"))

    demand = store.load_parquet("demand_weekly")

    from ade.features.ts_features import compute_features, FEATURE_COLS

    feat_df = compute_features(demand)

    # Filtrar SKUs si se solicita
    if params.get("sku_ids"):
        feat_df = feat_df[feat_df["sku_id"].isin(params["sku_ids"])]

    ref = store.put(run_id, "features", "all", feat_df)
    n_skus = len(feat_df)

    summary = f"Computed {len(FEATURE_COLS)} features for {n_skus} SKU(s)"

    result = {
        "features_ref": ref,
        "run_id": run_id,
        "columns": FEATURE_COLS,
        "n_skus": n_skus,
        "summary": summary,
    }
    if created:
        result["run_id_created"] = True

    store.trace(run_id, "forecast.features", params, result)
    return result


def cluster(store: RefStore, params: dict) -> dict:
    """DBSCAN sobre los features. Devuelve asignación y outliers."""
    features_ref = params["features_ref"]
    feat_df = store.get(features_ref)

    if feat_df is None:
        return {"error": {"code": "REF_NOT_FOUND",
                          "message": f"Features ref not found: {features_ref}"}}

    run_id, _ = store.ensure_run_id(
        params.get("run_id") or RefStore.parse_ref(features_ref)[1]
    )

    from ade.models.cluster import cluster_skus, cluster_stability
    from ade.features.ts_features import FEATURE_COLS

    eps = params.get("eps")
    min_samples = params.get("min_samples", 3)
    stability_bootstrap = params.get("stability_bootstrap", 30)

    result_cluster = cluster_skus(feat_df, eps=eps, min_samples=min_samples)

    labels = {
        str(sku_id): int(label)
        for sku_id, label in zip(feat_df["sku_id"].values, result_cluster["labels"])
    }
    outlier_skus = list(result_cluster["outlier_skus"])

    # Perfil por cluster
    profile_df = result_cluster["profile"]
    cluster_profiles = []
    for col in profile_df.columns:
        cluster_profiles.append({
            "feature": col,
            "values": {str(k): round(float(v), 4)
                       for k, v in profile_df[col].items()},
        })

    n_clusters = result_cluster["n_clusters"]
    stability = cluster_stability(
        feat_df,
        labels=np.asarray(result_cluster["labels"]),
        eps=float(result_cluster["eps"]),
        min_samples=min_samples,
        n_bootstrap=stability_bootstrap,
    )

    summary = (f"{n_clusters} cluster(s) + {len(outlier_skus)} outlier(s). "
               f"Outliers suggest cold-start or unusual SKUs. "
               f"{stability.get('summary', '')}")

    result = {
        "labels": labels,
        "n_clusters": n_clusters,
        "outliers": outlier_skus,
        "cluster_profiles": cluster_profiles,
        "stability": stability,
        "summary": summary,
    }

    store.trace(run_id, "forecast.cluster", params, result)
    return result


def fit_predict(store: RefStore, params: dict) -> dict:
    """Ajusta un modelo y predice el horizonte."""
    series_ref = params["series_ref"]
    series_df = store.get(series_ref)

    if series_df is None:
        return {"error": {"code": "REF_NOT_FOUND",
                          "message": f"Series ref not found: {series_ref}"}}

    run_id, _ = store.ensure_run_id(
        params.get("run_id") or RefStore.parse_ref(series_ref)[1]
    )

    model_type = params["model"]
    horizon = params.get("horizon", 13)
    override_params = params.get("params", {})

    # Serie temporal con índice
    series_s = series_df.sort_values("week_start").set_index("week_start")["units"].copy()
    series_s.index = pd.DatetimeIndex(series_s.index, freq="W-MON")

    sku_id = RefStore.parse_ref(series_ref)[2]

    if model_type == "sarimax_fourier":
        return _fit_predict_sarimax(store, run_id, series_ref, series_s,
                                    sku_id, horizon, override_params, params)
    elif model_type == "ets":
        return _fit_predict_ets(store, run_id, series_ref, series_s,
                                sku_id, horizon, override_params, params)
    elif model_type == "lgbm":
        return _fit_predict_lgbm(store, run_id, series_ref, series_s,
                                 sku_id, horizon, override_params, params)
    else:
        return {"error": {"code": "UNKNOWN_MODEL",
                          "message": f"Unknown model: {model_type}"}}


def _fit_predict_sarimax(store, run_id, series_ref, y, sku_id,
                         horizon, override_params, params):
    """Ajuste y predicción SARIMAX-Fourier."""
    from ade.models.sarimax_fourier import fit_sarimax, predict_sarimax

    order = override_params.get("order", (1, 1, 1))
    n_harmonics = override_params.get("n_harmonics", 3)
    last_date = y.index[-1]
    future_dates = pd.date_range(last_date + pd.Timedelta(weeks=1),
                                  periods=horizon, freq="W-MON")

    # Exógenas adicionales (si se proporcionan)
    exog_ref = params.get("exog_ref")
    exog = None
    exog_future = None
    if exog_ref:
        exog_df = store.get(exog_ref)
        if exog_df is not None:
            exog = _sarimax_exog_for_dates(exog_df, sku_id, y.index)
            exog_future = _sarimax_exog_for_dates(exog_df, sku_id, future_dates)
        else:
            return {"error": {"code": "REF_NOT_FOUND",
                              "message": f"Exog ref not found: {exog_ref}"}}

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit_result = fit_sarimax(y, exog=exog, order=order,
                                 n_harmonics=n_harmonics)

    pred = predict_sarimax(fit_result, horizon=horizon,
                           exog_future=exog_future)

    forecast = []
    for i in range(horizon):
        forecast.append({
            "week_start": str(future_dates[i].date()),
            "yhat": round(float(pred["forecast"].iloc[i]), 2),
            "lo": round(float(pred["lo"].iloc[i]), 2),
            "hi": round(float(pred["hi"].iloc[i]), 2),
        })

    # Almacenar model_ref (config + modelo ajustado)
    model_cfg = {
        "model_type": "sarimax_fourier",
        "sku_id": sku_id,
        "series_ref": series_ref,
        "order": order,
        "n_harmonics": n_harmonics,
        "exog_ref": exog_ref,
        "uses_exog": exog is not None,
        "exog_columns": fit_result.get("extra_exog_columns", []),
        "fit_result": fit_result,
    }
    model_ref = store.put(run_id, "model", f"{sku_id}:sarimax", model_cfg)

    # Almacenar forecast_ref para stat.metrics
    forecast_df = pred.copy()
    forecast_df["week_start"] = future_dates
    forecast_ref = store.put(run_id, "forecast", f"{sku_id}:sarimax", forecast_df)

    fit_summary = {
        "aic": round(fit_result["aic"], 2),
        "bic": round(fit_result["bic"], 2),
        "n_params": fit_result["n_params"],
        "order": str(order),
        "n_fourier": n_harmonics,
        "uses_exog": exog is not None,
        "exog_columns": fit_result.get("extra_exog_columns", []),
    }

    summary = (f"SARIMAX{order}+{n_harmonics} harmonics. "
               f"AIC={fit_summary['aic']:.1f}. "
               f"Forecast: {horizon} weeks ahead.")

    result = {
        "model_ref": model_ref,
        "forecast_ref": forecast_ref,
        "run_id": run_id,
        "forecast": forecast,
        "model": "sarimax_fourier",
        "fit_summary": fit_summary,
        "summary": summary,
    }

    store.trace(run_id, "forecast.fit_predict", params, result)
    return result


def _fit_predict_ets(store, run_id, series_ref, y, sku_id,
                     horizon, override_params, params):
    """Ajuste y predicción ETS/Holt-Winters estacional."""
    from ade.models.ets import fit_ets, predict_ets

    seasonal_periods = override_params.get("seasonal_periods", 52)
    fit_result = fit_ets(y, seasonal_periods=seasonal_periods)
    pred = predict_ets(fit_result, horizon=horizon)

    last_date = y.index[-1]
    future_dates = pd.date_range(last_date + pd.Timedelta(weeks=1),
                                 periods=horizon, freq="W-MON")

    forecast = []
    for i in range(horizon):
        forecast.append({
            "week_start": str(future_dates[i].date()),
            "yhat": round(float(pred["forecast"].iloc[i]), 2),
            "lo": round(float(pred["lo"].iloc[i]), 2),
            "hi": round(float(pred["hi"].iloc[i]), 2),
        })

    model_cfg = {
        "model_type": "ets",
        "sku_id": sku_id,
        "series_ref": series_ref,
        "seasonal_periods": seasonal_periods,
        "fit_result": fit_result,
    }
    model_ref = store.put(run_id, "model", f"{sku_id}:ets", model_cfg)

    forecast_df = pred.copy()
    forecast_df["week_start"] = future_dates
    forecast_ref = store.put(run_id, "forecast", f"{sku_id}:ets", forecast_df)

    fit_summary = {
        "seasonal_periods": seasonal_periods,
        "seasonal": fit_result.get("seasonal", "add"),
        "trend": fit_result.get("trend"),
        "sse": round(float(fit_result.get("sse", 0.0)), 2),
    }
    summary = (
        f"ETS/Holt-Winters additive seasonality "
        f"(period={seasonal_periods}). Forecast: {horizon} weeks."
    )

    result = {
        "model_ref": model_ref,
        "forecast_ref": forecast_ref,
        "run_id": run_id,
        "forecast": forecast,
        "model": "ets",
        "fit_summary": fit_summary,
        "summary": summary,
    }

    store.trace(run_id, "forecast.fit_predict", params, result)
    return result


def _fit_predict_lgbm(store, run_id, series_ref, y, sku_id,
                      horizon, override_params, params):
    """Ajuste y predicción LightGBM global."""
    from ade.models.lgbm import (build_lgb_features, train_lgbm,
                                  train_quantile_models,
                                  predict_lgbm_recursive)
    from ade.features.calendar import build_regressors
    from ade.models.cluster import cluster_labels_from_demand

    demand = store.load_parquet("demand_weekly")
    calendar = store.load_parquet("calendar_weekly")
    campaign = store.load_parquet("campaign_master")
    sku_master = store.load_parquet("sku_master")

    # Agregar demanda a nivel SKU
    agg = (demand.groupby(["sku_id", "week_start", "iso_year", "iso_week"])
           ["units"].sum().reset_index().sort_values(["sku_id", "week_start"]))

    cal_reg = build_regressors(calendar, campaign, sku_master)
    cluster_labels = cluster_labels_from_demand(demand)
    df_feat = build_lgb_features(agg, calendar_regressors=cal_reg,
                                 cluster_labels=cluster_labels,
                                 sku_master=sku_master)

    n_est = override_params.get("n_estimators", 200)
    model_dict = train_lgbm(df_feat, n_estimators=n_est)
    q_models = train_quantile_models(df_feat, n_estimators=n_est)

    history = agg[agg["sku_id"] == sku_id]
    pred = predict_lgbm_recursive(
        model_dict,
        history,
        horizon=horizon,
        calendar_regressors=cal_reg,
        cluster_labels=cluster_labels,
        sku_master=sku_master,
        quantile_models=q_models,
    )

    forecast = []
    for i in range(len(pred)):
        row_data = pred.iloc[i]
        forecast.append({
            "week_start": str(row_data.get("week_start", ""))[:10],
            "yhat": round(float(pred["forecast"].iloc[i]), 2),
            "lo": round(float(pred.get("lo", pd.Series()).iloc[i]), 2) if "lo" in pred else None,
            "hi": round(float(pred.get("hi", pd.Series()).iloc[i]), 2) if "hi" in pred else None,
        })

    model_cfg = {
        "model_type": "lgbm",
        "sku_id": sku_id,
        "series_ref": series_ref,
        "model_dict": model_dict,
    }
    model_ref = store.put(run_id, "model", f"{sku_id}:lgbm", model_cfg)

    # forecast_ref
    keep_cols = ["week_start", "forecast"]
    keep_cols += [c for c in ("lo", "hi") if c in pred.columns]
    forecast_df = pred[keep_cols].copy()
    forecast_ref = store.put(run_id, "forecast", f"{sku_id}:lgbm", forecast_df)

    summary = (f"LightGBM (Tweedie, {n_est} trees). "
               f"Forecast: {horizon} weeks for {sku_id}.")

    result = {
        "model_ref": model_ref,
        "forecast_ref": forecast_ref,
        "run_id": run_id,
        "forecast": forecast,
        "model": "lgbm",
        "fit_summary": {"n_estimators": n_est, "objective": "tweedie"},
        "summary": summary,
    }

    store.trace(run_id, "forecast.fit_predict", params, result)
    return result


def select_model(store: RefStore, params: dict) -> dict:
    """Compara modelos candidatos por backtest y devuelve el ganador."""
    series_ref = params["series_ref"]
    series_df = store.get(series_ref)

    if series_df is None:
        return {"error": {"code": "REF_NOT_FOUND",
                          "message": f"Series ref not found: {series_ref}"}}

    run_id, _ = store.ensure_run_id(
        params.get("run_id") or RefStore.parse_ref(series_ref)[1]
    )

    candidates = params.get("candidates", ["sarimax_fourier", "ets", "lgbm"])
    horizon = params.get("horizon", 13)
    folds = params.get("folds", params.get("n_folds", 4))

    sku_id = RefStore.parse_ref(series_ref)[2]
    series_s = series_df.sort_values("week_start").set_index("week_start")["units"].copy()
    series_s.index = pd.DatetimeIndex(series_s.index, freq="W-MON")

    from ade.models.selection import expanding_window_splits

    common_min_train = params.get("min_train", max(8, min(52, 2 * horizon)))
    common_splits = expanding_window_splits(
        len(series_s),
        n_folds=folds,
        horizon=horizon,
        min_train=common_min_train,
    )

    exog_ref = params.get("exog_ref")
    sarimax_exog = None
    if exog_ref:
        exog_df = store.get(exog_ref)
        if exog_df is None:
            return {"error": {"code": "REF_NOT_FOUND",
                              "message": f"Exog ref not found: {exog_ref}"}}
        sarimax_exog = _sarimax_exog_for_dates(exog_df, sku_id, series_s.index)

    ranking = []

    # --- SARIMAX ---
    if "sarimax_fourier" in candidates:
        from ade.models.selection import backtest_sarimax
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sarimax_metrics = backtest_sarimax(
                series_s, exog=sarimax_exog, horizon=horizon, n_folds=folds,
                order=(1, 1, 1), n_harmonics=3,
                splits=common_splits,
            )
        row = _ranking_row("sarimax_fourier", sarimax_metrics)
        row["uses_exog"] = sarimax_exog is not None
        row["exog_columns"] = list(sarimax_exog.columns) if sarimax_exog is not None else []
        ranking.append(row)

    # --- LGBM ---
    if "lgbm" in candidates:
        from ade.models.selection import backtest_lgbm
        from ade.features.calendar import build_regressors
        from ade.models.lgbm import build_lgb_features
        from ade.models.cluster import cluster_labels_from_demand

        demand = store.load_parquet("demand_weekly")
        calendar = store.load_parquet("calendar_weekly")
        campaign = store.load_parquet("campaign_master")
        sku_master = store.load_parquet("sku_master")

        agg = (demand.groupby(["sku_id", "week_start", "iso_year", "iso_week"])
               ["units"].sum().reset_index().sort_values(["sku_id", "week_start"]))
        cal_reg = build_regressors(calendar, campaign, sku_master)
        cluster_labels = cluster_labels_from_demand(demand)
        df_feat = build_lgb_features(agg, calendar_regressors=cal_reg,
                                     cluster_labels=cluster_labels,
                                     sku_master=sku_master)
        lgbm_metrics = backtest_lgbm(
            df_feat, sku_id, horizon=horizon, n_folds=folds,
            splits=common_splits,
        )
        ranking.append(_ranking_row("lgbm", lgbm_metrics))

    # --- ETS ---
    if "ets" in candidates:
        from ade.models.selection import backtest_ets
        ets_metrics = backtest_ets(
            series_s, horizon=horizon, n_folds=folds,
            splits=common_splits,
        )
        ranking.append(_ranking_row("ets", ets_metrics))

    # Ordenar por MASE
    ranking.sort(key=lambda x: x["selection_score"] if x["selection_score"] is not None else float("inf"))

    from ade.models.selection import select_best_model
    m_s = next((r for r in ranking if r["model"] == "sarimax_fourier"), None)
    m_l = next((r for r in ranking if r["model"] == "lgbm"), None)
    m_e = next((r for r in ranking if r["model"] == "ets"), None)

    selection = select_best_model(
        m_s if m_s else {"mase": float("inf"), "eligible": False},
        m_l if m_l else {"mase": float("inf"), "eligible": False},
        m_e if m_e else None,
    )

    winner = selection["winner"]
    rationale = selection["reason"]

    summary = (
        f"Recommended: {winner}. Ranking: "
        + " vs ".join(_format_ranking_row(r) for r in ranking)
    )

    result = {
        "winner": winner,
        "ranking": ranking,
        "rationale": rationale,
        "backtest_policy": {
            "shared_splits": True,
            "horizon": horizon,
            "folds_requested": folds,
            "min_train": common_min_train,
            "splits": [
                {"train_end": int(train_end), "test_end": int(test_end)}
                for train_end, test_end in common_splits
            ],
        },
        "summary": summary,
    }

    store.trace(run_id, "forecast.select_model", params, result)
    return result
