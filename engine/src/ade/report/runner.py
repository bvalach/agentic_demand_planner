"""Runner headless para demo end-to-end sin llamada al LLM.

Encadena las mismas tools MCP que usaria el agente y escribe artefactos en
artifacts/<run_id>/ para hacer evaluable el repositorio incluso sin ejecutar
OpenCode.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from ade.tools import calendar_tools, data_tools, forecast_tools, stat_tools
from ade.tools.store import RefStore


def _winner_to_model(winner: str) -> str:
    if winner in ("sarimax", "sarimax_fourier"):
        return "sarimax_fourier"
    if winner == "ets":
        return "ets"
    if winner == "lgbm":
        return "lgbm"
    return "sarimax_fourier"


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def _forecast_summary(forecast: list[dict]) -> dict:
    if not forecast:
        return {"horizon_rows": 0}
    yhat = [float(row["yhat"]) for row in forecast if row.get("yhat") is not None]
    lo = [float(row["lo"]) for row in forecast if row.get("lo") is not None]
    hi = [float(row["hi"]) for row in forecast if row.get("hi") is not None]
    return {
        "horizon_rows": len(forecast),
        "start": forecast[0].get("week_start"),
        "end": forecast[-1].get("week_start"),
        "total_yhat": round(sum(yhat), 2),
        "min_yhat": round(min(yhat), 2) if yhat else None,
        "max_yhat": round(max(yhat), 2) if yhat else None,
        "total_lo": round(sum(lo), 2) if lo else None,
        "total_hi": round(sum(hi), 2) if hi else None,
    }


def _risk_notes(selection: dict, metrics: dict, clusters: dict, sku_id: str) -> list[str]:
    notes = []
    if not metrics.get("beats_seasonal_naive"):
        notes.append("El modelo seleccionado no bate al naive estacional; usar forecast como apoyo, no como automatismo.")
    if sku_id in clusters.get("outliers", []):
        notes.append("El SKU aparece como outlier de DBSCAN; revisar incertidumbre y posible tratamiento cold-start.")
    ranking = selection.get("ranking", [])
    if len(ranking) >= 2:
        gap = float(ranking[1]["mase"]) - float(ranking[0]["mase"])
        if gap < 0.05:
            notes.append("La diferencia de MASE entre los dos mejores modelos es estrecha; conviene revisar estabilidad por fold.")
    return notes or ["Sin riesgos críticos detectados en las métricas registradas."]


def _render_recommendation(
    sku_id: str,
    horizon: int,
    describe: dict,
    seasonality: dict,
    selection: dict,
    fit: dict,
    metrics: dict,
) -> str:
    forecast = fit.get("forecast", [])
    first = forecast[0] if forecast else {}
    last = forecast[-1] if forecast else {}
    model = fit.get("model", "unknown")
    mase = metrics.get("mase")
    reliability = "bate al naive estacional" if metrics.get("beats_seasonal_naive") else "no bate al naive estacional"

    return "\n".join([
        f"# Recomendacion de demanda - {sku_id}",
        "",
        "## Diagnostico",
        describe.get("summary", "Serie cargada."),
        seasonality.get("summary", "Sin diagnostico de estacionalidad."),
        "",
        "## Modelo elegido",
        f"Modelo: `{model}`.",
        f"Seleccion: {selection.get('summary', 'sin ranking disponible')}.",
        f"Backtest: MASE={mase} ({reliability}).",
        "",
        "## Forecast",
        f"Horizonte: {horizon} semanas.",
        f"Primera semana: {first.get('week_start', 'n/d')} -> {first.get('yhat', 'n/d')} unidades.",
        f"Ultima semana: {last.get('week_start', 'n/d')} -> {last.get('yhat', 'n/d')} unidades.",
        "",
        "## Accion recomendada",
        "Usar el intervalo de prediccion como banda de planificacion: preparar capacidad para el punto medio y revisar compras si la banda superior tensiona stock o curacion.",
        "",
        "## Nota",
        "Dataset 100% sintetico, catalogo ficticio con homenaje a Sailor Moon. No contiene datos reales ni informacion comercial.",
        "",
    ])


def run_demo(
    sku_id: str = "SKU-JAM-SATURN",
    horizon: int = 13,
    run_id: str = "demo-local",
    data_dir: str | Path | None = None,
    output_dir: str | Path = "artifacts",
    candidates: list[str] | None = None,
) -> dict:
    """Ejecuta un flujo completo y escribe artefactos auditables."""
    store = RefStore(data_dir=data_dir)
    output_root = Path(output_dir)
    run_dir = output_root / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    load = data_tools.load_series(store, {"sku_id": sku_id, "run_id": run_id})
    if "error" in load:
        raise RuntimeError(load["error"]["message"])

    describe = data_tools.describe_series(store, {"series_ref": load["series_ref"]})
    seasonality = stat_tools.seasonality(store, {"series_ref": load["series_ref"]})
    exog = calendar_tools.efectos_calendario(store, {"run_id": run_id})
    features = forecast_tools.features(store, {"run_id": run_id})
    clusters = forecast_tools.cluster(store, {
        "features_ref": features["features_ref"],
        "run_id": run_id,
    })
    selection = forecast_tools.select_model(store, {
        "series_ref": load["series_ref"],
        "candidates": candidates or ["sarimax_fourier", "ets", "lgbm"],
        "horizon": horizon,
        "folds": 2,
        "exog_ref": exog.get("exog_ref"),
        "run_id": run_id,
    })

    model = _winner_to_model(selection.get("winner", "sarimax_fourier"))
    fit = forecast_tools.fit_predict(store, {
        "series_ref": load["series_ref"],
        "model": model,
        "horizon": horizon,
        "exog_ref": exog.get("exog_ref") if model == "sarimax_fourier" else None,
        "run_id": run_id,
    })
    if "error" in fit:
        raise RuntimeError(fit["error"]["message"])

    metrics = stat_tools.backtest(store, {
        "model_ref": fit["model_ref"],
        "folds": 2,
        "horizon": min(horizon, 13),
    })
    forecast_df = store.get(fit["forecast_ref"])
    if forecast_df is None:
        raise RuntimeError("Forecast ref expired before artifact write")
    from ade.models.selection import calibrate_interval_frame
    forecast_df = calibrate_interval_frame(
        forecast_df,
        metrics.get("interval_calibration", {}),
    )
    for idx, row in forecast_df.reset_index(drop=True).iterrows():
        if idx >= len(fit.get("forecast", [])):
            break
        if "lo" in row and pd.notna(row["lo"]):
            fit["forecast"][idx]["lo"] = round(float(row["lo"]), 2)
        if "hi" in row and pd.notna(row["hi"]):
            fit["forecast"][idx]["hi"] = round(float(row["hi"]), 2)

    forecast_summary = _forecast_summary(fit.get("forecast", []))
    risk_notes = _risk_notes(selection, metrics, clusters, sku_id)

    forecast_df.to_parquet(run_dir / "forecast.parquet", index=False)

    metrics_payload = {
        "sku_id": sku_id,
        "run_id": run_id,
        "agent_mode": "headless_runner",
        "selected_model": model,
        "selection_rationale": selection.get("rationale"),
        "ranking": selection.get("ranking", []),
        "diagnostics": {
            "describe": describe,
            "seasonality": seasonality,
        },
        "fit_summary": fit.get("fit_summary", {}),
        "forecast_summary": forecast_summary,
        "metrics": metrics,
        "audit": {
            "tool_sequence": [
                "data.load_series",
                "data.describe_series",
                "stat.seasonality",
                "calendar.efectos_calendario",
                "forecast.features",
                "forecast.cluster",
                "forecast.select_model",
                "forecast.fit_predict",
                "stat.backtest",
            ],
            "override": None,
            "risk_notes": risk_notes,
        },
    }
    _write_json(run_dir / "metrics.json", metrics_payload)
    _write_json(run_dir / "clusters.json", clusters)

    recommendation = _render_recommendation(
        sku_id, horizon, describe, seasonality, selection, fit, metrics,
    )
    (run_dir / "recommendation.md").write_text(recommendation, encoding="utf-8")
    store.trace(run_id, "agent.decision", {
        "sku_id": sku_id,
        "horizon": horizon,
        "agent_mode": "headless_runner",
    }, {
        "selected_model": model,
        "ranking": selection.get("ranking", []),
        "metrics": metrics,
        "forecast_summary": forecast_summary,
        "override": None,
        "risk_notes": risk_notes,
        "summary": f"{model} seleccionado por {selection.get('rationale', 'ranking metrico')}",
    })
    trace_path = store.save_trace(run_id, output_root)

    return {
        "run_id": run_id,
        "run_dir": str(run_dir),
        "forecast": str(run_dir / "forecast.parquet"),
        "metrics": str(run_dir / "metrics.json"),
        "clusters": str(run_dir / "clusters.json"),
        "recommendation": str(run_dir / "recommendation.md"),
        "decision_trace": str(trace_path),
        "selected_model": model,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Ejecuta demo headless ADE")
    parser.add_argument("--sku", default="SKU-JAM-SATURN")
    parser.add_argument("--horizon", type=int, default=13)
    parser.add_argument("--run-id", default="demo-local")
    parser.add_argument("--data-dir", default="../data/synthetic")
    parser.add_argument("--output-dir", default="../artifacts")
    args = parser.parse_args()

    result = run_demo(
        sku_id=args.sku,
        horizon=args.horizon,
        run_id=args.run_id,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
