"""Servidor MCP — Agentic Demand Planner.

Expone 13 herramientas en 4 familias a través del protocolo MCP
usando FastMCP. Los datos son 100% sintéticos.

Arranque:
    python -m ade.mcp.server              # stdio (por defecto)
    python -m ade.mcp.server --transport sse  # HTTP/SSE
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from mcp.server.fastmcp import FastMCP

from ade.tools.store import RefStore

# ---------------------------------------------------------------------------
# Servidor
# ---------------------------------------------------------------------------

mcp = FastMCP(
    "ade",
    instructions="Agentic Demand Planner — MCP server with 13 tools for demand forecasting on synthetic data. All data is fictional.",
)

store = RefStore()


# ===================================================================
# data_tools
# ===================================================================

@mcp.tool(name="data.list_skus")
def list_skus(
    line: str | None = None,
    category: str | None = None,
    archetype: str | None = None,
) -> str:
    """List SKU catalog with optional filters."""
    from ade.tools import data_tools
    result = data_tools.list_skus(store, {
        "line": line, "category": category, "archetype": archetype,
    })
    return json.dumps(result, default=str)


@mcp.tool(name="data.load_series")
def load_series(
    sku_id: str,
    customer_id: str | None = None,
    warehouse_id: str | None = None,
    agg: str = "sku",
    date_from: str | None = None,
    date_to: str | None = None,
    run_id: str | None = None,
) -> str:
    """Load a demand time series and store as a reference handle."""
    from ade.tools import data_tools
    params = {
        "sku_id": sku_id, "customer_id": customer_id,
        "warehouse_id": warehouse_id, "agg": agg, "run_id": run_id,
    }
    if date_from or date_to:
        params["range"] = {}
        if date_from:
            params["range"]["from"] = date_from
        if date_to:
            params["range"]["to"] = date_to
    result = data_tools.load_series(store, params)
    return json.dumps(result, default=str)


@mcp.tool(name="data.describe_series")
def describe_series(series_ref: str) -> str:
    """Descriptive statistics of a loaded series."""
    from ade.tools import data_tools
    result = data_tools.describe_series(store, {"series_ref": series_ref})
    return json.dumps(result, default=str)


# ===================================================================
# stat_tools
# ===================================================================

@mcp.tool(name="stat.seasonality")
def seasonality(
    series_ref: str,
    period: int = 52,
) -> str:
    """Seasonality and stationarity diagnostics for a time series."""
    from ade.tools import stat_tools
    result = stat_tools.seasonality(store, {
        "series_ref": series_ref, "period": period,
    })
    return json.dumps(result, default=str)


@mcp.tool(name="stat.detect_outliers")
def detect_outliers(
    series_ref: str,
    method: str = "iqr",
) -> str:
    """Detect outliers in a time series (iqr, zscore, stl_resid)."""
    from ade.tools import stat_tools
    result = stat_tools.detect_outliers(store, {
        "series_ref": series_ref, "method": method,
    })
    return json.dumps(result, default=str)


@mcp.tool(name="stat.backtest")
def backtest(
    model_ref: str,
    folds: int = 4,
    horizon: int = 13,
) -> str:
    """Temporal backtest of a fitted model (expanding window)."""
    from ade.tools import stat_tools
    result = stat_tools.backtest(store, {
        "model_ref": model_ref, "folds": folds, "horizon": horizon,
    })
    return json.dumps(result, default=str)


@mcp.tool(name="stat.metrics")
def metrics(
    actual_ref: str,
    forecast_ref: str,
) -> str:
    """Compute error metrics between actual and forecast references."""
    from ade.tools import stat_tools
    result = stat_tools.metrics(store, {
        "actual_ref": actual_ref, "forecast_ref": forecast_ref,
    })
    return json.dumps(result, default=str)


# ===================================================================
# calendar_tools
# ===================================================================

@mcp.tool(name="calendar.festivos")
def festivos(
    date_from: str = "2023-01-01",
    date_to: str = "2025-12-31",
) -> str:
    """Weeks with reduced working days in a date range (synthetic calendar)."""
    from ade.tools import calendar_tools
    result = calendar_tools.festivos(store, {
        "from": date_from, "to": date_to,
    })
    return json.dumps(result, default=str)


@mcp.tool(name="calendar.campaigns")
def campaigns(
    date_from: str = "2023-01-01",
    date_to: str = "2025-12-31",
    category: str | None = None,
) -> str:
    """Commercial campaigns active in a date range."""
    from ade.tools import calendar_tools
    result = calendar_tools.campaigns(store, {
        "from": date_from, "to": date_to, "category": category,
    })
    return json.dumps(result, default=str)


@mcp.tool(name="calendar.efectos_calendario")
def efectos_calendario(
    date_from: str | None = None,
    date_to: str | None = None,
    run_id: str | None = None,
) -> str:
    """Build calendar regressor matrix (Fourier, working days, campaigns)."""
    from ade.tools import calendar_tools
    result = calendar_tools.efectos_calendario(store, {
        "from": date_from, "to": date_to, "run_id": run_id,
    })
    return json.dumps(result, default=str)


# ===================================================================
# forecast_tools
# ===================================================================

@mcp.tool(name="forecast.features")
def features(
    sku_ids: list[str] | None = None,
    run_id: str | None = None,
) -> str:
    """Compute time-series feature vector for clustering."""
    from ade.tools import forecast_tools
    result = forecast_tools.features(store, {
        "sku_ids": sku_ids, "run_id": run_id,
    })
    return json.dumps(result, default=str)


@mcp.tool(name="forecast.cluster")
def cluster(
    features_ref: str,
    eps: float | None = None,
    min_samples: int = 3,
    run_id: str | None = None,
) -> str:
    """DBSCAN clustering on feature vectors."""
    from ade.tools import forecast_tools
    result = forecast_tools.cluster(store, {
        "features_ref": features_ref, "eps": eps,
        "min_samples": min_samples, "run_id": run_id,
    })
    return json.dumps(result, default=str)


@mcp.tool(name="forecast.fit_predict")
def fit_predict(
    series_ref: str,
    model: str = "sarimax_fourier",
    horizon: int = 13,
    exog_ref: str | None = None,
    run_id: str | None = None,
) -> str:
    """Fit a model and predict the horizon. Returns forecast + model ref."""
    from ade.tools import forecast_tools
    result = forecast_tools.fit_predict(store, {
        "series_ref": series_ref, "model": model,
        "horizon": horizon, "exog_ref": exog_ref, "run_id": run_id,
    })
    return json.dumps(result, default=str)


@mcp.tool(name="forecast.select_model")
def select_model(
    series_ref: str,
    candidates: list[str] | None = None,
    horizon: int = 13,
    folds: int = 4,
    exog_ref: str | None = None,
    run_id: str | None = None,
) -> str:
    """Compare model candidates by backtest and return the winner."""
    from ade.tools import forecast_tools
    result = forecast_tools.select_model(store, {
        "series_ref": series_ref, "candidates": candidates,
        "horizon": horizon, "folds": folds,
        "exog_ref": exog_ref, "run_id": run_id,
    })
    return json.dumps(result, default=str)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="ADE MCP server")
    parser.add_argument("--transport", default="stdio",
                        choices=["stdio", "sse"],
                        help="Transport protocol")
    parser.add_argument("--port", type=int, default=8080,
                        help="Port for SSE transport")
    parser.add_argument("--data-dir",
                        help="Override synthetic data directory")
    args = parser.parse_args()

    if args.data_dir:
        global store
        store = RefStore(data_dir=args.data_dir)

    if args.transport == "sse":
        mcp.settings.host = "0.0.0.0"
        mcp.settings.port = args.port

    mcp.run(transport=args.transport)


if __name__ == "__main__":
    main()
