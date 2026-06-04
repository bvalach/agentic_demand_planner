"""Regresores de calendario — Agentic Demand Planner (capa 2).

Produce features de calendario por (semana, sku_id):
- Fourier terms para estacionalidad anual
- Dias habiles, puentes
- Efectos de campana (uplift, flag)

Consumido por SARIMAX y LightGBM (Hito 3).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Fourier terms
# ---------------------------------------------------------------------------

def fourier_terms(
    iso_weeks: np.ndarray,
    period: int = 52,
    n_harmonics: int = 3,
) -> pd.DataFrame:
    """Genera pares seno/coseno para estacionalidad anual.

    Args:
        iso_weeks: array de numeros de semana ISO.
        period: periodo estacional (default 52 semanas).
        n_harmonics: numero de armonicos (pares sin/cos).

    Returns:
        DataFrame con columnas fourier_sin_1 .. fourier_cos_K.
    """
    cols = {}
    for k in range(1, n_harmonics + 1):
        angle = 2 * np.pi * k * iso_weeks / period
        cols[f"fourier_sin_{k}"] = np.sin(angle)
        cols[f"fourier_cos_{k}"] = np.cos(angle)
    return pd.DataFrame(cols)


# ---------------------------------------------------------------------------
# Efectos de campana
# ---------------------------------------------------------------------------

def _campaign_effects(campaign_df: pd.DataFrame) -> pd.DataFrame:
    """Expande campanas a (iso_week, category, uplift_factor).

    Si hay multiples campanas activas para la misma (iso_week, category),
    se queda con la de mayor uplift.
    """
    rows = []
    for _, camp in campaign_df.iterrows():
        cats = camp.get("categories", ())
        # Parquet puede serializar tuple como list, array o string
        if isinstance(cats, str):
            cats = (cats,)
        elif not isinstance(cats, (list, tuple)):
            cats = tuple(cats)

        for week in range(int(camp["week_start"]), int(camp["week_end"]) + 1):
            for cat in cats:
                rows.append({
                    "iso_week": week,
                    "category": cat,
                    "has_campaign": 1,
                    "uplift_factor": float(camp["uplift_factor"]),
                })

    if not rows:
        return pd.DataFrame(columns=["iso_week", "category",
                                      "has_campaign", "uplift_factor"])

    df = pd.DataFrame(rows)
    return (
        df
        .sort_values("uplift_factor", ascending=False)
        .drop_duplicates(subset=["iso_week", "category"])
    )


# ---------------------------------------------------------------------------
# API publica
# ---------------------------------------------------------------------------

def build_regressors(
    calendar_df: pd.DataFrame,
    campaign_df: pd.DataFrame,
    sku_master_df: pd.DataFrame,
    n_harmonics: int = 3,
) -> pd.DataFrame:
    """Construye regresores de calendario por (semana, sku_id).

    Args:
        calendar_df: calendar_weekly parquet.
        campaign_df: campaign_master parquet.
        sku_master_df: sku_master parquet (necesita sku_id, category).
        n_harmonics: pares Fourier para estacionalidad anual.

    Returns:
        DataFrame con week_start, sku_id + todas las features de calendario.
    """
    # --- Features semanales (Fourier + calendar) ---
    ft = fourier_terms(calendar_df["iso_week"].values, period=52,
                       n_harmonics=n_harmonics)
    week_feats = pd.concat([calendar_df.reset_index(drop=True), ft], axis=1)
    week_feats["week_sin"] = np.sin(2 * np.pi * week_feats["iso_week"] / 52)
    week_feats["week_cos"] = np.cos(2 * np.pi * week_feats["iso_week"] / 52)

    # --- Efectos de campana por (iso_week, category) ---
    camp_eff = _campaign_effects(campaign_df)

    # --- Cross-join: semanas x SKUs ---
    sku_cats = sku_master_df[["sku_id", "category"]].drop_duplicates()
    result = week_feats.merge(sku_cats, how="cross")

    # --- Join campanas ---
    result = result.merge(camp_eff, on=["iso_week", "category"], how="left")
    result["has_campaign"] = result["has_campaign"].fillna(0).astype(int)
    result["uplift_factor"] = result["uplift_factor"].fillna(1.0)

    return result
