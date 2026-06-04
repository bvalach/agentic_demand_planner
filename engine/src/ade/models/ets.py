"""ETS/Holt-Winters estacional para series anuales regulares.

Modelo clásico aditivo con periodo 52. Es un candidato parsimonioso para SKUs
con estacionalidad fuerte: aprende nivel + patrón semanal anual sin depender de
features externas ni de un LLM.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing


def fit_ets(
    y: pd.Series,
    seasonal_periods: int = 52,
    trend: str | None = None,
    seasonal: str = "add",
) -> dict:
    """Ajusta Holt-Winters estacional.

    Requiere al menos dos ciclos completos para estimar una temporada anual.
    """
    if len(y) < 2 * seasonal_periods:
        raise ValueError("ETS requires at least two full seasonal cycles")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = ExponentialSmoothing(
            y,
            trend=trend,
            seasonal=seasonal,
            seasonal_periods=seasonal_periods,
            initialization_method="estimated",
        )
        result = model.fit(optimized=True)

    resid = np.asarray(result.resid, dtype=float)
    sigma = float(np.nanstd(resid, ddof=1)) if len(resid) > 1 else 0.0

    return {
        "result": result,
        "seasonal_periods": seasonal_periods,
        "trend": trend,
        "seasonal": seasonal,
        "sigma": sigma,
        "sse": float(result.sse),
    }


def predict_ets(
    fit_result: dict,
    horizon: int = 13,
    alpha: float = 0.2,
) -> pd.DataFrame:
    """Genera forecast puntual + intervalo normal aproximado."""
    result = fit_result["result"]
    forecast = np.maximum(np.asarray(result.forecast(horizon), dtype=float), 0.0)

    # z para intervalo central del 80% cuando alpha=0.2. Evitamos scipy aquí.
    z = 1.2815515655446004 if alpha == 0.2 else 1.2815515655446004
    sigma = float(fit_result.get("sigma", 0.0))
    steps = np.sqrt(np.arange(1, horizon + 1, dtype=float))
    half_width = z * sigma * steps

    return pd.DataFrame({
        "forecast": forecast,
        "lo": np.maximum(forecast - half_width, 0.0),
        "hi": forecast + half_width,
    })
