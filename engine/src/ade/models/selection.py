"""Seleccion de modelo via backtest temporal — Agentic Demand Planner (capa 3b).

Expanding window, 4 folds, horizonte 13 semanas.
Metrica principal: MASE. Secundarias: sMAPE, bias, RMSE, cobertura.

ML_PIPELINE.md §3.3, §4.
"""

from __future__ import annotations

import warnings
from typing import Optional

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Metricas
# ---------------------------------------------------------------------------

def mase(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_train: np.ndarray,
    season: int = 52,
) -> float:
    """Mean Absolute Scaled Error.

    MASE < 1 => el modelo mejora al naive estacional.
    Robusto a ceros (clave para intermitentes).
    """
    if len(y_true) == 0:
        return np.nan
    error = np.mean(np.abs(y_true - y_pred))
    scale = mase_scale(y_train, season=season)["scale_value"]
    return float(error / scale)


def mase_scale(y_train: np.ndarray, season: int = 52) -> dict:
    """Escala usada por MASE, con trazabilidad del denominador.

    En series cortas cae a naive simple; en series planas o intermitentes
    deja una advertencia para no vender el MASE como comparable sin matices.
    """
    y_train = np.asarray(y_train, dtype=float)
    warnings_out = []

    # Naive estacional: |y_t - y_{t-s}|
    if len(y_train) <= season:
        # Si no hay suficiente historico, usar naive simple
        scale_name = "naive_1"
        raw_scale = np.mean(np.abs(np.diff(y_train))) if len(y_train) > 1 else 1.0
        warnings_out.append("historico_insuficiente_para_mase_estacional")
    else:
        scale_name = f"seasonal_naive_{season}"
        naive_errors = np.abs(y_train[season:] - y_train[:-season])
        raw_scale = np.mean(naive_errors) if len(naive_errors) > 0 else 1.0

    pct_zeros = float(np.mean(y_train == 0)) if len(y_train) else 0.0
    if pct_zeros > 0.2:
        warnings_out.append("demanda_intermitente_revisar_mase")
    if not np.isfinite(raw_scale) or raw_scale < 1e-10:
        warnings_out.append("escala_mase_casi_cero")
        raw_scale = 1e-10

    return {
        "mase_scale": scale_name,
        "scale_value": float(raw_scale),
        "scale_warning": "; ".join(dict.fromkeys(warnings_out)) or None,
    }


def smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Symmetric Mean Absolute Percentage Error."""
    denom = np.abs(y_true) + np.abs(y_pred)
    mask = denom > 0
    if mask.sum() == 0:
        return 0.0
    return float(200.0 * np.mean(np.abs(y_true[mask] - y_pred[mask]) / denom[mask]))


def bias(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Error (positivo = sobre-predice, negativo = infra-predice)."""
    return float(np.mean(y_pred - y_true))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root Mean Squared Error."""
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def coverage(y_true: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> float:
    """Fraccion de actuals dentro del intervalo [lo, hi]."""
    if len(y_true) == 0:
        return np.nan
    return float(np.mean((y_true >= lo) & (y_true <= hi)))


def _round_float(value):
    if isinstance(value, (float, np.floating)):
        return round(float(value), 4) if np.isfinite(value) else None
    return value


def _round_list(values: list[float]) -> list[float | None]:
    return [_round_float(float(value)) for value in values]


def _failed_fold_result(
    fold_idx: int,
    train_end: int,
    test_end: int,
    status: str,
    reason: str,
) -> dict:
    return {
        "fold": fold_idx,
        "train_end": int(train_end),
        "test_end": int(test_end),
        "status": status,
        "eligible": False,
        "reason": reason,
        "mase": np.nan,
        "smape": np.nan,
        "bias": np.nan,
        "rmse": np.nan,
        "coverage": np.nan,
        "residuals": [],
    }


def _successful_fold_result(
    fold_idx: int,
    train_end: int,
    test_end: int,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    y_train: np.ndarray,
) -> dict:
    scale_info = mase_scale(y_train)
    residuals = np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)
    raw_widths = np.asarray(hi, dtype=float) - np.asarray(lo, dtype=float)
    interval_hits = (np.asarray(y_true) >= np.asarray(lo)) & (np.asarray(y_true) <= np.asarray(hi))

    return {
        "fold": fold_idx,
        "train_end": int(train_end),
        "test_end": int(test_end),
        "status": "ok",
        "eligible": True,
        "mase": mase(y_true, y_pred, y_train),
        "smape": smape(y_true, y_pred),
        "bias": bias(y_true, y_pred),
        "rmse": rmse(y_true, y_pred),
        "coverage": coverage(y_true, lo, hi),
        "mase_scale": scale_info["mase_scale"],
        "scale_value": scale_info["scale_value"],
        "scale_warning": scale_info["scale_warning"],
        "residuals": _round_list(residuals.tolist()),
        "_abs_residuals": np.abs(residuals).tolist(),
        "_interval_hits": interval_hits.astype(bool).tolist(),
        "_raw_widths": raw_widths.tolist(),
    }


def _interval_calibration(
    ok_folds: list[dict],
    nominal_coverage: float = 0.8,
) -> dict:
    abs_residuals = [
        value
        for fold in ok_folds
        for value in fold.get("_abs_residuals", [])
        if np.isfinite(value)
    ]
    if not abs_residuals:
        return {
            "method": "absolute_residual_conformal",
            "nominal_coverage": nominal_coverage,
            "residual_count": 0,
            "summary": "sin residuos suficientes para calibrar intervalos",
        }

    q = float(np.quantile(abs_residuals, nominal_coverage))
    raw_hits = [
        bool(value)
        for fold in ok_folds
        for value in fold.get("_interval_hits", [])
    ]
    raw_widths = [
        value
        for fold in ok_folds
        for value in fold.get("_raw_widths", [])
        if np.isfinite(value)
    ]
    calibrated_hits = [value <= q for value in abs_residuals]

    raw_coverage = float(np.mean(raw_hits)) if raw_hits else np.nan
    calibrated_coverage = float(np.mean(calibrated_hits)) if calibrated_hits else np.nan
    mean_raw_width = float(np.mean(raw_widths)) if raw_widths else np.nan
    calibrated_width = 2 * q

    return {
        "method": "absolute_residual_conformal",
        "nominal_coverage": nominal_coverage,
        "residual_count": len(abs_residuals),
        "calibrated_half_width": round(q, 4),
        "coverage_empirical_raw": _round_float(raw_coverage),
        "coverage_empirical_calibrated": _round_float(calibrated_coverage),
        "mean_raw_width": _round_float(mean_raw_width),
        "mean_calibrated_width": round(float(calibrated_width), 4),
        "summary": (
            f"intervalo conformal central {nominal_coverage:.0%} "
            f"con half-width={q:.2f}"
        ),
    }


def calibrate_interval_frame(
    forecast_df: pd.DataFrame,
    calibration: dict,
    forecast_col: str = "forecast",
) -> pd.DataFrame:
    """Añade intervalos calibrados a un forecast usando residuos de backtest."""
    half_width = calibration.get("calibrated_half_width")
    if half_width is None or not np.isfinite(half_width) or forecast_col not in forecast_df.columns:
        return forecast_df

    out = forecast_df.copy()
    if "lo" in out.columns:
        out["lo_raw"] = out["lo"]
    if "hi" in out.columns:
        out["hi_raw"] = out["hi"]
    out["lo"] = np.maximum(out[forecast_col].astype(float) - float(half_width), 0.0)
    out["hi"] = out[forecast_col].astype(float) + float(half_width)
    out["interval_method"] = calibration.get("method", "absolute_residual_conformal")
    out["coverage_empirical"] = calibration.get("coverage_empirical_calibrated")
    return out


def _public_fold(fold: dict) -> dict:
    return {
        key: _round_float(value)
        for key, value in fold.items()
        if not key.startswith("_")
    }


def _summarize_fold_results(
    fold_results: list[dict],
    nominal_coverage: float = 0.8,
) -> dict:
    if not fold_results:
        return {"mase": np.nan, "smape": np.nan, "bias": np.nan,
                "rmse": np.nan, "coverage": np.nan, "n_folds": 0,
                "n_attempted": 0, "eligible": False, "status": "no_splits",
                "per_fold": [],
                "interval_calibration": _interval_calibration([], nominal_coverage)}

    ok_folds = [fold for fold in fold_results if fold.get("status") == "ok"]
    avg = {}
    for metric in ("mase", "smape", "bias", "rmse", "coverage"):
        vals = [f[metric] for f in ok_folds if not np.isnan(f.get(metric, np.nan))]
        avg[metric] = float(np.mean(vals)) if vals else np.nan

    warnings_out = [
        fold["scale_warning"]
        for fold in ok_folds
        if fold.get("scale_warning")
    ]
    scale_names = {fold.get("mase_scale") for fold in ok_folds if fold.get("mase_scale")}
    scale_values = [
        fold["scale_value"]
        for fold in ok_folds
        if np.isfinite(fold.get("scale_value", np.nan))
    ]

    avg["n_folds"] = len(ok_folds)
    avg["n_attempted"] = len(fold_results)
    avg["eligible"] = bool(ok_folds) and len(ok_folds) == len(fold_results)
    avg["status"] = "eligible" if avg["eligible"] else "not_eligible"
    avg["mase_scale"] = next(iter(scale_names)) if len(scale_names) == 1 else "mixed"
    avg["scale_value"] = float(np.mean(scale_values)) if scale_values else np.nan
    avg["scale_warning"] = "; ".join(dict.fromkeys(warnings_out)) or None
    avg["coverage_empirical"] = avg["coverage"]
    avg["interval_calibration"] = _interval_calibration(ok_folds, nominal_coverage)
    avg["per_fold"] = [_public_fold(fold) for fold in fold_results]
    return avg


# ---------------------------------------------------------------------------
# Backtest temporal
# ---------------------------------------------------------------------------

def expanding_window_splits(
    n_total: int,
    n_folds: int = 4,
    horizon: int = 13,
    min_train: int = 52,
) -> list[tuple[int, int]]:
    """Genera indices (train_end, test_end) para expanding window.

    Returns:
        Lista de (train_end, test_end) indices.
    """
    splits = []
    # El ultimo fold termina en n_total
    # Retrocedemos n_folds * horizon desde el final
    last_test_end = n_total
    for fold in range(n_folds):
        test_end = last_test_end - fold * horizon
        test_start = test_end - horizon
        if test_start < min_train:
            break
        splits.append((test_start, test_end))

    splits.reverse()
    return splits


def backtest_sarimax(
    y: pd.Series,
    exog: Optional[pd.DataFrame] = None,
    horizon: int = 13,
    n_folds: int = 4,
    order: tuple[int, int, int] = (1, 1, 1),
    n_harmonics: int = 3,
    splits: Optional[list[tuple[int, int]]] = None,
) -> dict:
    """Backtest temporal para SARIMAX-Fourier.

    Returns:
        dict con metrics por fold + promedios.
    """
    from ade.models.sarimax_fourier import fit_sarimax, predict_sarimax

    splits = splits or expanding_window_splits(len(y), n_folds=n_folds, horizon=horizon)
    fold_results = []

    for fold_idx, (train_end, test_end) in enumerate(splits, start=1):
        if train_end <= 0 or test_end > len(y) or train_end >= test_end:
            fold_results.append(_failed_fold_result(
                fold_idx, train_end, test_end, "not_eligible",
                "split fuera de rango para la serie",
            ))
            continue

        y_train = y.iloc[:train_end]
        y_test = y.iloc[train_end:test_end]

        exog_train = exog.iloc[:train_end] if exog is not None else None
        exog_test = (
            exog.iloc[train_end:test_end].reset_index(drop=True)
            if exog is not None else None
        )

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fit = fit_sarimax(
                    y_train, exog=exog_train,
                    order=order, n_harmonics=n_harmonics,
                )
                pred = predict_sarimax(fit, horizon=len(y_test),
                                       exog_future=exog_test)

            y_pred = pred["forecast"].values
            lo = pred["lo"].values
            hi = pred["hi"].values

            fold_results.append(_successful_fold_result(
                fold_idx, train_end, test_end,
                y_test.values, y_pred, lo, hi, y_train.values,
            ))
        except Exception as exc:
            fold_results.append(_failed_fold_result(
                fold_idx, train_end, test_end, "failed",
                f"{type(exc).__name__}: {exc}",
            ))

    return _summarize_fold_results(fold_results)


def backtest_lgbm(
    df_features: pd.DataFrame,
    sku_id: str,
    horizon: int = 13,
    n_folds: int = 4,
    splits: Optional[list[tuple[int, int]]] = None,
) -> dict:
    """Backtest temporal para LightGBM (una serie).

    Nota: LightGBM se re-entrena en cada fold con datos hasta train_end.

    Returns:
        dict con metrics por fold + promedios.
    """
    from ade.models.lgbm import (
        CALENDAR_FEATURE_COLS,
        predict_lgbm_recursive,
        train_lgbm,
        train_quantile_models,
    )

    sku_df = df_features[df_features["sku_id"] == sku_id].sort_values("week_start")
    n_total = len(sku_df)
    cluster_labels = None
    if "cluster_id" in df_features.columns:
        label_rows = (
            df_features[["sku_id", "cluster_id"]]
            .dropna()
            .drop_duplicates(subset=["sku_id"])
        )
        cluster_labels = {
            str(row["sku_id"]): int(row["cluster_id"])
            for _, row in label_rows.iterrows()
        }

    min_train = min(30, max(8, horizon // 2))
    splits = splits or expanding_window_splits(
        n_total, n_folds=n_folds, horizon=horizon, min_train=min_train,
    )
    fold_results = []

    for fold_idx, (train_end, test_end) in enumerate(splits, start=1):
        if train_end <= 1 or test_end > n_total or train_end >= test_end:
            fold_results.append(_failed_fold_result(
                fold_idx, train_end, test_end, "not_eligible",
                "split fuera de rango o historico insuficiente para LightGBM",
            ))
            continue

        target_train = sku_df.iloc[:train_end]
        test = sku_df.iloc[train_end:test_end]
        cutoff = target_train["week_start"].max()
        train = df_features[df_features["week_start"] <= cutoff].copy()

        # Features disponibles (sin la columna target)
        feature_cols = [c for c in train.columns
                        if c not in {"sku_id", "week_start", "units", "revenue_eur",
                                     "customer_id", "warehouse_id", "promo_flag",
                                     "campaign_id", "iso_year", "iso_week", "target"}]

        try:
            model_dict = train_lgbm(train, feature_cols=feature_cols,
                                    n_estimators=200)
            q_models = train_quantile_models(train, feature_cols=feature_cols,
                                              n_estimators=200)

            history = target_train[["sku_id", "week_start", "iso_year", "iso_week", "units"]]
            id_cols = [c for c in ("sku_id", "line", "category", "price_eur")
                       if c in df_features.columns]
            sku_master = df_features[id_cols].drop_duplicates() if id_cols else None
            cal_cols = ["week_start", "sku_id", "iso_week"] + [
                c for c in CALENDAR_FEATURE_COLS if c in df_features.columns
            ]
            cal_reg = df_features[[c for c in cal_cols if c in df_features.columns]]
            pred = predict_lgbm_recursive(
                model_dict,
                history,
                horizon=len(test),
                calendar_regressors=cal_reg,
                cluster_labels=cluster_labels,
                sku_master=sku_master,
                quantile_models=q_models,
            )

            y_true = test["units"].values
            y_pred = pred["forecast"].values
            lo = pred["lo"].values
            hi = pred["hi"].values

            fold_results.append(_successful_fold_result(
                fold_idx, train_end, test_end,
                y_true, y_pred, lo, hi, target_train["units"].values,
            ))
        except Exception as exc:
            fold_results.append(_failed_fold_result(
                fold_idx, train_end, test_end, "failed",
                f"{type(exc).__name__}: {exc}",
            ))

    return _summarize_fold_results(fold_results)


def backtest_ets(
    y: pd.Series,
    horizon: int = 13,
    n_folds: int = 4,
    seasonal_periods: int = 52,
    splits: Optional[list[tuple[int, int]]] = None,
) -> dict:
    """Backtest temporal para ETS/Holt-Winters estacional."""
    from ade.models.ets import fit_ets, predict_ets

    splits = splits or expanding_window_splits(
        len(y),
        n_folds=n_folds,
        horizon=horizon,
        min_train=2 * seasonal_periods,
    )
    fold_results = []

    for fold_idx, (train_end, test_end) in enumerate(splits, start=1):
        if train_end < 2 * seasonal_periods:
            fold_results.append(_failed_fold_result(
                fold_idx, train_end, test_end, "not_eligible",
                f"ETS requiere al menos {2 * seasonal_periods} observaciones antes del test",
            ))
            continue
        if test_end > len(y) or train_end >= test_end:
            fold_results.append(_failed_fold_result(
                fold_idx, train_end, test_end, "not_eligible",
                "split fuera de rango para la serie",
            ))
            continue

        y_train = y.iloc[:train_end]
        y_test = y.iloc[train_end:test_end]

        try:
            fit = fit_ets(y_train, seasonal_periods=seasonal_periods)
            pred = predict_ets(fit, horizon=len(y_test))
            y_pred = pred["forecast"].values
            lo = pred["lo"].values
            hi = pred["hi"].values

            fold_results.append(_successful_fold_result(
                fold_idx, train_end, test_end,
                y_test.values, y_pred, lo, hi, y_train.values,
            ))
        except Exception as exc:
            fold_results.append(_failed_fold_result(
                fold_idx, train_end, test_end, "failed",
                f"{type(exc).__name__}: {exc}",
            ))

    return _summarize_fold_results(fold_results)


# ---------------------------------------------------------------------------
# Seleccion de modelo
# ---------------------------------------------------------------------------

def select_best_model(
    metrics_sarimax: dict,
    metrics_lgbm: dict,
    metrics_ets: dict | None = None,
) -> dict:
    """Selecciona el mejor modelo por MASE con desempate por estabilidad.

    Args:
        metrics_sarimax: metricas de SARIMAX.
        metrics_lgbm: metricas de LightGBM.

    Returns:
        dict con winner, mase_sarimax, mase_lgbm, reason.
    """
    candidates = [
        ("sarimax_fourier", metrics_sarimax),
        ("lgbm", metrics_lgbm),
    ]
    if metrics_ets is not None:
        candidates.append(("ets", metrics_ets))

    def candidate_mase(metrics: dict) -> float:
        value = metrics.get("mase", np.nan)
        eligible = metrics.get("eligible", np.isfinite(value))
        return float(value) if eligible and np.isfinite(value) else np.nan

    scored = [(name, candidate_mase(metrics)) for name, metrics in candidates]
    valid = [(name, value) for name, value in scored if np.isfinite(value)]
    if not valid:
        return {"winner": "none", "reason": "todos fallaron"}

    valid.sort(key=lambda item: item[1])
    winner, best_mase = valid[0]

    return {
        "winner": winner,
        "mase_sarimax": round(scored[0][1], 4) if np.isfinite(scored[0][1]) else np.nan,
        "mase_lgbm": round(scored[1][1], 4) if np.isfinite(scored[1][1]) else np.nan,
        "mase_ets": round(metrics_ets.get("mase", np.nan), 4)
        if metrics_ets is not None
        and metrics_ets.get("eligible", np.isfinite(metrics_ets.get("mase", np.nan)))
        and np.isfinite(metrics_ets.get("mase", np.nan)) else np.nan,
        "reason": f"menor MASE ({best_mase:.4f})",
    }
