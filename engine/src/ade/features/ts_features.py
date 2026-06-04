"""Features de serie temporal por SKU — Agentic Demand Planner (capa 2).

Vector de 7 features por SKU (agregado a nivel SKU sobre todos los clientes):
seasonal_strength, trend_strength, cv, pct_zeros, entropy, hist_len, acf1.

ML_PIPELINE.md §1.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import acf


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _aggregate_to_sku(demand: pd.DataFrame) -> pd.DataFrame:
    """Agrega demand_weekly a nivel SKU (suma de units por semana)."""
    return (
        demand
        .groupby(["sku_id", "week_start"])["units"]
        .sum()
        .reset_index()
        .sort_values(["sku_id", "week_start"])
    )


def _seasonal_strength(values: np.ndarray, period: int = 52) -> float:
    """1 - Var(resid) / Var(resid + seasonal) via STL.

    Requiere >= 2 * period observaciones. Devuelve NaN si la serie es corta.
    """
    if len(values) < 2 * period:
        return np.nan
    try:
        res = STL(values, period=period, robust=True).fit()
        var_resid = np.var(res.resid, ddof=1)
        var_comb = np.var(res.resid + res.seasonal, ddof=1)
        if var_comb < 1e-10:
            return 0.0
        return max(0.0, 1.0 - var_resid / var_comb)
    except Exception:
        return np.nan


def _trend_strength(values: np.ndarray, period: int = 52) -> float:
    """1 - Var(resid) / Var(resid + trend) via STL."""
    if len(values) < 2 * period:
        return np.nan
    try:
        res = STL(values, period=period, robust=True).fit()
        var_resid = np.var(res.resid, ddof=1)
        var_comb = np.var(res.resid + res.trend, ddof=1)
        if var_comb < 1e-10:
            return 0.0
        return max(0.0, 1.0 - var_resid / var_comb)
    except Exception:
        return np.nan


def _spectral_entropy(values: np.ndarray) -> float:
    """Entropia espectral normalizada de la serie (0 = regular, 1 = ruido puro)."""
    x = values - np.mean(values)
    if np.var(x) < 1e-10:
        return 0.0  # serie plana
    fft_vals = np.fft.rfft(x)
    power = np.abs(fft_vals) ** 2
    total = power.sum()
    if total < 1e-10:
        return 0.0
    ps = power / total
    ps = ps[ps > 0]
    entropy = -np.sum(ps * np.log2(ps))
    max_entropy = np.log2(len(ps))
    return entropy / max_entropy if max_entropy > 0 else 0.0


def _acf1(values: np.ndarray) -> float:
    """Autocorrelacion lag-1."""
    if len(values) < 3:
        return 0.0
    try:
        return float(acf(values, nlags=1, fft=True)[1])
    except Exception:
        return 0.0


# ---------------------------------------------------------------------------
# API publica
# ---------------------------------------------------------------------------

FEATURE_COLS = [
    "seasonal_strength", "trend_strength", "cv",
    "pct_zeros", "entropy", "hist_len", "acf1",
]


def compute_features(demand: pd.DataFrame) -> pd.DataFrame:
    """Computa el vector de 7 features por SKU.

    Args:
        demand: DataFrame demand_weekly (columnas: sku_id, week_start,
                customer_id, units, ...).

    Returns:
        DataFrame con 7 features + sku_id (una fila por SKU).
    """
    agg = _aggregate_to_sku(demand)
    skus = sorted(agg["sku_id"].unique())

    # pct_zeros: media de la fraccion de ceros en series individuales
    # (mejor seal para intermitencia que el agregado)
    tmp = demand[["sku_id", "customer_id", "units"]].copy()
    tmp["is_zero"] = (tmp["units"] == 0).astype(float)
    individual_zeros = (
        tmp
        .groupby(["sku_id", "customer_id"])["is_zero"].mean()
        .groupby(level="sku_id").mean()
    )

    records = []
    for sku in skus:
        s = agg.loc[agg["sku_id"] == sku, "units"].values.astype(float)
        n = len(s)
        mean = np.mean(s)
        std = np.std(s, ddof=1) if n > 1 else 0.0

        records.append({
            "sku_id": sku,
            "seasonal_strength": _seasonal_strength(s),
            "trend_strength": _trend_strength(s),
            "cv": std / mean if mean > 0 else 0.0,
            "pct_zeros": float(individual_zeros.get(sku, 0.0)),
            "entropy": _spectral_entropy(s),
            "hist_len": n,
            "acf1": _acf1(s),
        })

    df = pd.DataFrame.from_records(records)

    # Rellenar NaN de STL (series cortas tipo cold-start) con la mediana
    for col in ("seasonal_strength", "trend_strength"):
        if df[col].isna().any():
            median_val = df[col].median()
            df[col] = df[col].fillna(median_val if not pd.isna(median_val) else 0.0)

    return df
