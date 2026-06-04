"""LightGBM global multi-serie — Agentic Demand Planner (capa 3b).

Modelo unico para todas las series, habilitando cross-learning.
Para intermitentes (B), promo-driven (C) y cold-start (D).

Features: lags, rolling, calendario, identidad (cluster_id, category, line).
Objetivo Tweedie para intermitentes. Multi-horizonte recursivo.
Intervalos por cuantiles.

ML_PIPELINE.md §3.2.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
import lightgbm as lgb


# ---------------------------------------------------------------------------
# Features de entrada
# ---------------------------------------------------------------------------

LAG_COLS = [1, 2, 4, 52]
ROLLING_WINDOWS = [4, 13]

IDENTITY_COLS = ["cluster_id", "line", "category", "price_eur"]
CALENDAR_FEATURE_COLS = [
    "n_working_days", "is_bridge_week", "has_campaign",
    "uplift_factor", "week_sin", "week_cos",
]
FOURIER_COLS_TMPL = "fourier_{sin_cos}_{k}"


def build_lgb_features(
    demand: pd.DataFrame,
    calendar_regressors: Optional[pd.DataFrame] = None,
    cluster_labels: Optional[dict[str, int]] = None,
    sku_master: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Construye la matriz de features para LightGBM.

    Args:
        demand: demand_weekly con columnas sku_id, week_start, units, iso_week.
        calendar_regressors: output de calendar.build_regressors().
        cluster_labels: dict sku_id -> cluster_id.
        sku_master: para line, category, price_eur.

    Returns:
        DataFrame con target (units) + todas las features.
    """
    df = demand.sort_values(["sku_id", "week_start"]).copy()
    df["series_age"] = df.groupby("sku_id").cumcount() + 1
    df["is_cold_start"] = (df["series_age"] < 52).astype(int)

    # --- Lags ---
    for lag in LAG_COLS:
        df[f"lag_{lag}"] = df.groupby("sku_id")["units"].shift(lag)

    # --- Rolling ---
    for w in ROLLING_WINDOWS:
        grp = df.groupby("sku_id")["units"]
        df[f"rolling_mean_{w}"] = grp.transform(
            lambda s: s.shift(1).rolling(w, min_periods=1).mean()
        )
        df[f"rolling_std_{w}"] = grp.transform(
            lambda s: s.shift(1).rolling(w, min_periods=1).std()
        )

    # --- Fecha ---
    df["iso_week_sin"] = np.sin(2 * np.pi * df["iso_week"] / 52)
    df["iso_week_cos"] = np.cos(2 * np.pi * df["iso_week"] / 52)

    # --- Identidad ---
    if sku_master is not None:
        id_cols = sku_master[["sku_id", "line", "category", "price_eur"]].copy()
        df = df.merge(id_cols, on="sku_id", how="left")
        # Categoricas para LGBM nativo
        df["line"] = df["line"].astype("category")
        df["category"] = df["category"].astype("category")

    if cluster_labels is not None:
        df["cluster_id"] = df["sku_id"].map(cluster_labels).fillna(-1).astype(int)
        df["cluster_id"] = df["cluster_id"].astype("category")

    # --- Calendar regressors ---
    if calendar_regressors is not None:
        cal_cols = ["week_start", "sku_id"] + CALENDAR_FEATURE_COLS
        available = [c for c in cal_cols if c in calendar_regressors.columns]
        df = df.merge(
            calendar_regressors[available],
            on=["week_start", "sku_id"],
            how="left",
        )
        # Rellenar NaN de calendar
        for col in CALENDAR_FEATURE_COLS:
            if col in df.columns:
                if col in ("n_working_days",):
                    df[col] = df[col].fillna(5)
                elif col in ("is_bridge_week", "has_campaign"):
                    df[col] = df[col].fillna(0).astype(int)
                elif col == "uplift_factor":
                    df[col] = df[col].fillna(1.0)

    return df


def _calendar_defaults(iso_week: int) -> dict[str, float | int]:
    """Regresores de calendario sintético para una semana ISO."""
    n_working = 5
    bridge = 0
    if iso_week == 1:
        n_working = 4
    elif iso_week in (52, 53):
        n_working = 3
        bridge = 1
    elif iso_week in (13, 14, 15):
        n_working = 4

    return {
        "n_working_days": n_working,
        "is_bridge_week": bridge,
        "has_campaign": 0,
        "uplift_factor": 1.0,
        "week_sin": float(np.sin(2 * np.pi * iso_week / 52)),
        "week_cos": float(np.cos(2 * np.pi * iso_week / 52)),
    }


def _calendar_values(
    calendar_regressors: Optional[pd.DataFrame],
    sku_id: str,
    week_start: pd.Timestamp,
) -> dict[str, float | int]:
    iso_week = int(week_start.isocalendar().week)
    values = _calendar_defaults(iso_week)
    if calendar_regressors is None or calendar_regressors.empty:
        return values

    cal = calendar_regressors
    week_str = week_start.date().isoformat()
    match = cal[(cal["sku_id"] == sku_id) & (cal["week_start"] == week_str)]
    if match.empty and "iso_week" in cal.columns:
        match = cal[(cal["sku_id"] == sku_id) & (cal["iso_week"] == iso_week)]
    if match.empty:
        return values

    row = match.iloc[0]
    for col in CALENDAR_FEATURE_COLS:
        if col in row and pd.notna(row[col]):
            values[col] = int(row[col]) if col in ("is_bridge_week", "has_campaign") else float(row[col])
    return values


def _identity_values(
    sku_master: Optional[pd.DataFrame],
    sku_id: str,
) -> dict[str, object]:
    if sku_master is None or sku_master.empty:
        return {}
    match = sku_master[sku_master["sku_id"] == sku_id]
    if match.empty:
        return {}
    row = match.iloc[0]
    out = {}
    for col in ("line", "category", "price_eur"):
        if col in row and pd.notna(row[col]):
            out[col] = row[col]
    return out


def _future_feature_row(
    sku_id: str,
    next_date: pd.Timestamp,
    values: list[float],
    calendar_regressors: Optional[pd.DataFrame],
    cluster_labels: Optional[dict[str, int]],
    sku_master: Optional[pd.DataFrame],
) -> dict:
    iso = next_date.isocalendar()
    row = {
        "sku_id": sku_id,
        "week_start": next_date.date().isoformat(),
        "iso_year": int(iso.year),
        "iso_week": int(iso.week),
        "units": np.nan,
        "series_age": len(values) + 1,
        "is_cold_start": int(len(values) + 1 < 52),
        "iso_week_sin": float(np.sin(2 * np.pi * int(iso.week) / 52)),
        "iso_week_cos": float(np.cos(2 * np.pi * int(iso.week) / 52)),
    }

    for lag in LAG_COLS:
        row[f"lag_{lag}"] = values[-lag] if len(values) >= lag else np.nan

    for window in ROLLING_WINDOWS:
        tail = np.asarray(values[-window:], dtype=float)
        row[f"rolling_mean_{window}"] = float(np.mean(tail)) if len(tail) else np.nan
        row[f"rolling_std_{window}"] = float(np.std(tail, ddof=1)) if len(tail) > 1 else np.nan

    row.update(_identity_values(sku_master, sku_id))
    if cluster_labels is not None:
        row["cluster_id"] = int(cluster_labels.get(sku_id, -1))
    row.update(_calendar_values(calendar_regressors, sku_id, next_date))
    return row


def predict_lgbm_recursive(
    model_dict: dict,
    history: pd.DataFrame,
    horizon: int = 13,
    calendar_regressors: Optional[pd.DataFrame] = None,
    cluster_labels: Optional[dict[str, int]] = None,
    sku_master: Optional[pd.DataFrame] = None,
    quantile_models: Optional[dict] = None,
) -> pd.DataFrame:
    """Predicción multi-horizonte recursiva sin usar valores reales futuros."""
    if history.empty:
        raise ValueError("history must contain at least one observation")

    hist = history.sort_values("week_start").copy()
    sku_id = str(hist["sku_id"].iloc[0])
    values = hist["units"].astype(float).tolist()
    last_date = pd.Timestamp(hist["week_start"].iloc[-1])

    rows = []
    for _ in range(horizon):
        next_date = last_date + pd.Timedelta(weeks=1)
        feat_row = _future_feature_row(
            sku_id, next_date, values, calendar_regressors,
            cluster_labels, sku_master,
        )
        pred = predict_lgbm(
            model_dict, pd.DataFrame([feat_row]), quantile_models=quantile_models,
        )
        yhat = float(pred["forecast"].iloc[0])
        feat_row["forecast"] = yhat
        if "lo" in pred:
            feat_row["lo"] = float(pred["lo"].iloc[0])
            feat_row["hi"] = float(pred["hi"].iloc[0])
        rows.append(feat_row)
        values.append(yhat)
        last_date = next_date

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Modelo
# ---------------------------------------------------------------------------

LGBM_PARAMS = {
    "objective": "tweedie",
    "tweedie_variance_power": 1.5,
    "metric": "rmse",
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_child_samples": 10,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "verbose": -1,
    "seed": 42,
}

QUANTILE_PARAMS = {
    "objective": "quantile",
    "metric": "quantile",
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_child_samples": 10,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "verbose": -1,
    "seed": 42,
}


def _get_feature_cols(df: pd.DataFrame) -> list[str]:
    """Identifica las columnas de features (todo excepto target y metadata)."""
    exclude = {
        "sku_id", "week_start", "customer_id", "warehouse_id",
        "units", "revenue_eur", "promo_flag", "campaign_id",
        "iso_year", "iso_week", "target",
    }
    return [c for c in df.columns if c not in exclude]


def _categorical_levels(df: pd.DataFrame, feature_cols: list[str]) -> dict[str, list]:
    levels = {}
    for col in feature_cols:
        if col in df.columns and isinstance(df[col].dtype, pd.CategoricalDtype):
            levels[col] = list(df[col].cat.categories)
    return levels


def _coerce_prediction_frame(df: pd.DataFrame, model_dict: dict) -> pd.DataFrame:
    feature_cols = model_dict["feature_cols"]
    out = df.copy()
    for col in feature_cols:
        if col not in out.columns:
            out[col] = np.nan
    for col, levels in model_dict.get("categorical_levels", {}).items():
        if col in out.columns:
            out[col] = pd.Categorical(out[col], categories=levels)
    return out[feature_cols]


def train_lgbm(
    df: pd.DataFrame,
    feature_cols: Optional[list[str]] = None,
    params: Optional[dict] = None,
    n_estimators: int = 500,
) -> dict:
    """Entrena el modelo LightGBM global.

    Args:
        df: DataFrame con features + target (columna 'units').
        feature_cols: lista de features. Si None, se auto-detectan.
        params: hiperparametros. Si None, usa LGBM_PARAMS.
        n_estimators: numero de arboles.

    Returns:
        dict con model, feature_cols, params.
    """
    if feature_cols is None:
        feature_cols = _get_feature_cols(df)

    clean = df.dropna(subset=["units"])

    X = clean[feature_cols]
    y = clean["units"]

    p = {**(params or LGBM_PARAMS)}
    model = lgb.LGBMRegressor(n_estimators=n_estimators, **p)
    model.fit(X, y, categorical_feature="auto")

    return {
        "model": model,
        "feature_cols": feature_cols,
        "categorical_levels": _categorical_levels(clean, feature_cols),
        "params": p,
    }


def train_quantile_models(
    df: pd.DataFrame,
    quantiles: tuple[float, ...] = (0.1, 0.9),
    feature_cols: Optional[list[str]] = None,
    n_estimators: int = 500,
) -> dict[float, lgb.LGBMRegressor]:
    """Entrena modelos de cuantiles para intervalos de prediccion.

    Returns:
        dict quantile -> modelo entrenado.
    """
    if feature_cols is None:
        feature_cols = _get_feature_cols(df)

    clean = df.dropna(subset=["units"])
    X = clean[feature_cols]
    y = clean["units"]

    models = {}
    for q in quantiles:
        p = {**QUANTILE_PARAMS, "alpha": q}
        m = lgb.LGBMRegressor(n_estimators=n_estimators, **p)
        m.fit(X, y, categorical_feature="auto")
        models[q] = m

    return models


def predict_lgbm(
    model_dict: dict,
    df_future: pd.DataFrame,
    quantile_models: Optional[dict] = None,
) -> pd.DataFrame:
    """Genera predicciones puntuales + intervalos.

    Args:
        model_dict: output de train_lgbm().
        df_future: DataFrame con features (no necesita target).
        quantile_models: output de train_quantile_models().

    Returns:
        DataFrame con forecast, lo, hi.
    """
    feature_cols = model_dict["feature_cols"]
    X = _coerce_prediction_frame(df_future, model_dict)

    forecast = model_dict["model"].predict(X)

    result = pd.DataFrame({
        "forecast": np.maximum(forecast, 0),
    })

    if quantile_models is not None:
        lo_q = min(quantile_models.keys())
        hi_q = max(quantile_models.keys())
        lo = np.maximum(quantile_models[lo_q].predict(X), 0)
        hi = np.maximum(quantile_models[hi_q].predict(X), 0)
        result["lo"] = np.minimum(lo, hi)
        result["hi"] = np.maximum(lo, hi)

    return result
