"""SARIMAX con regresores de Fourier — Agentic Demand Planner (capa 3b).

Para series estacionales regulares (arquetipo A). Modela estacionalidad
anual con terminos de Fourier como exogenas + dinámica corta SARIMAX.

ML_PIPELINE.md §3.1, ADR-3.
"""

from __future__ import annotations

import warnings
from typing import Optional

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX


# ---------------------------------------------------------------------------
# Fourier exogenas
# ---------------------------------------------------------------------------

def make_fourier_exog(n_periods: int, period: int = 52,
                      n_harmonics: int = 3) -> pd.DataFrame:
    """Genera matriz de regresores de Fourier (seno/coseno).

    Args:
        n_periods: numero de periodos (semanas).
        period: periodo estacional (default 52).
        n_harmonics: numero de armonicos.

    Returns:
        DataFrame con columnas sin_1, cos_1, ..., sin_K, cos_K.
    """
    t = np.arange(n_periods, dtype=float)
    cols = {}
    for k in range(1, n_harmonics + 1):
        angle = 2 * np.pi * k * t / period
        cols[f"sin_{k}"] = np.sin(angle)
        cols[f"cos_{k}"] = np.cos(angle)
    return pd.DataFrame(cols)


def _prepare_numeric_exog(
    exog: Optional[pd.DataFrame],
    expected_columns: Optional[list[str]] = None,
    n_rows: Optional[int] = None,
) -> Optional[pd.DataFrame]:
    """Limpia exógenas adicionales para statsmodels.

    SARIMAX exige una matriz numérica y con las mismas columnas en fit y predict.
    """
    if exog is None:
        return None

    df = exog.reset_index(drop=True).copy()
    for col in df.columns:
        if pd.api.types.is_bool_dtype(df[col]):
            df[col] = df[col].astype(int)

    if expected_columns is None:
        numeric_cols = [
            col for col in df.columns
            if pd.api.types.is_numeric_dtype(df[col])
        ]
    else:
        missing = [col for col in expected_columns if col not in df.columns]
        if missing:
            raise ValueError(f"Missing future exog columns: {missing}")
        numeric_cols = expected_columns

    if n_rows is not None and len(df) != n_rows:
        raise ValueError(f"Expected {n_rows} exog rows, got {len(df)}")
    if not numeric_cols:
        return None
    return df[numeric_cols].astype(float)


# ---------------------------------------------------------------------------
# Ajuste y prediccion
# ---------------------------------------------------------------------------

def fit_sarimax(
    y: pd.Series,
    exog: Optional[pd.DataFrame] = None,
    order: tuple[int, int, int] = (1, 1, 1),
    n_harmonics: int = 3,
    period: int = 52,
) -> dict:
    """Ajusta SARIMAX con exogenas de Fourier + extras.

    Args:
        y: serie temporal (indice temporal, frecuencia semanal).
        exog: exogenas adicionales (calendario, etc.). Se concatenan
              con los terminos de Fourier.
        order: orden (p, d, q) no estacional.
        n_harmonics: armonicos de Fourier.
        period: periodo estacional.

    Returns:
        dict con model, aic, bic, n_params.
    """
    n = len(y)

    fourier = make_fourier_exog(n, period=period, n_harmonics=n_harmonics)
    fourier = fourier.reset_index(drop=True)
    extra_exog = _prepare_numeric_exog(exog, n_rows=n)

    if extra_exog is not None:
        exog_full = pd.concat([fourier, extra_exog], axis=1)
    else:
        exog_full = fourier
    exog_full.index = y.index

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = SARIMAX(
            y,
            exog=exog_full,
            order=order,
            seasonal_order=(0, 0, 0, 0),  # estacionalidad via Fourier
            enforce_stationarity=False,
            enforce_invertibility=False,
        )
        res = model.fit(disp=False, maxiter=100)

    return {
        "result": res,
        "aic": res.aic,
        "bic": res.bic,
        "n_params": len(res.params),
        "order": order,
        "n_harmonics": n_harmonics,
        "period": period,
        "extra_exog_columns": list(extra_exog.columns) if extra_exog is not None else [],
    }


def predict_sarimax(
    fit_result: dict,
    horizon: int = 13,
    exog_future: Optional[pd.DataFrame] = None,
    alpha: float = 0.2,
) -> pd.DataFrame:
    """Genera forecast puntual + intervalos desde un modelo ajustado.

    Args:
        fit_result: output de fit_sarimax().
        horizon: numero de semanas a predecir.
        exog_future: exogenas adicionales futuras.
        alpha: nivel de significacion (0.2 → 80% intervalo).

    Returns:
        DataFrame con columnas forecast, lo, hi.
    """
    res = fit_result["result"]
    n_harmonics = fit_result["n_harmonics"]
    period = fit_result.get("period", 52)
    extra_exog_columns = fit_result.get("extra_exog_columns", [])

    n_train = len(res.data.endog)
    t_future = np.arange(n_train, n_train + horizon, dtype=float)
    cols = {}
    for k in range(1, n_harmonics + 1):
        angle = 2 * np.pi * k * t_future / period
        cols[f"sin_{k}"] = np.sin(angle)
        cols[f"cos_{k}"] = np.cos(angle)
    fourier_future = pd.DataFrame(cols)

    if extra_exog_columns:
        extra_future = _prepare_numeric_exog(
            exog_future,
            expected_columns=extra_exog_columns,
            n_rows=horizon,
        )
        if extra_future is None:
            raise ValueError("Future exog is required because the model was fit with extra exog")
        exog_full = pd.concat([fourier_future, extra_future], axis=1)
    else:
        exog_full = fourier_future

    # Predecir
    fc = res.get_forecast(steps=horizon, exog=exog_full)
    pred = fc.predicted_mean
    ci = fc.conf_int(alpha=alpha)

    out = pd.DataFrame({
        "forecast": pred.values,
        "lo": ci.iloc[:, 0].values,
        "hi": ci.iloc[:, 1].values,
    })
    return out


# ---------------------------------------------------------------------------
# Seleccion de orden por AIC
# ---------------------------------------------------------------------------

def select_order(
    y: pd.Series,
    exog: Optional[pd.DataFrame] = None,
    orders: Optional[list[tuple[int, int, int]]] = None,
    harmonics_range: tuple[int, int] = (2, 4),
) -> dict:
    """Selecciona (order, n_harmonics) por AIC en grid pequeno.

    Args:
        y: serie temporal.
        exog: exogenas adicionales.
        orders: lista de ordenes (p,d,q) a probar.
        harmonics_range: rango (min, max+1) de armonicos a probar.

    Returns:
        mejor resultado de fit_sarimax().
    """
    if orders is None:
        orders = [(1, 1, 1), (1, 0, 1), (0, 1, 1), (2, 1, 1)]

    best_aic = np.inf
    best_result = None

    for order in orders:
        for k in range(harmonics_range[0], harmonics_range[1]):
            try:
                result = fit_sarimax(
                    y, exog=exog, order=order, n_harmonics=k,
                )
                if result["aic"] < best_aic:
                    best_aic = result["aic"]
                    best_result = result
            except Exception:
                continue

    if best_result is None:
        # Fallback: orden simple
        best_result = fit_sarimax(y, exog=exog, order=(1, 1, 1), n_harmonics=2)

    return best_result
