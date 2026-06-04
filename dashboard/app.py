"""Dashboard Streamlit para artefactos de Agentic Demand Planner.

La app no recalcula modelos: lee forecast, metricas, clusters, traza y
recomendacion desde artifacts/<run_id>/.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARTIFACTS_DIR = ROOT / os.getenv("ADE_ARTIFACTS_DIR", "artifacts")


def _read_json(path: Path) -> dict[str, Any] | list[Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _run_dirs(artifacts_dir: Path) -> list[Path]:
    if not artifacts_dir.exists():
        return []
    required = {"forecast.parquet", "metrics.json", "recommendation.md"}
    runs = []
    for path in artifacts_dir.iterdir():
        if path.is_dir() and required.issubset({p.name for p in path.iterdir()}):
            runs.append(path)
    return sorted(runs, key=lambda p: p.stat().st_mtime, reverse=True)


@st.cache_data(show_spinner=False)
def load_run(run_dir: str) -> dict[str, Any]:
    path = Path(run_dir)
    data: dict[str, Any] = {
        "forecast": pd.read_parquet(path / "forecast.parquet"),
        "metrics": _read_json(path / "metrics.json"),
        "recommendation": (path / "recommendation.md").read_text(encoding="utf-8"),
    }

    clusters_path = path / "clusters.json"
    trace_path = path / "decision_trace.json"
    data["clusters"] = _read_json(clusters_path) if clusters_path.exists() else {}
    data["trace"] = _read_json(trace_path) if trace_path.exists() else []
    return data


def _forecast_frame(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["week_start"] = pd.to_datetime(out["week_start"])
    value_col = "forecast" if "forecast" in out.columns else "yhat"
    rename = {value_col: "forecast"}
    if "lo" in out.columns:
        rename["lo"] = "lower"
    if "hi" in out.columns:
        rename["hi"] = "upper"
    out = out.rename(columns=rename)
    keep = ["week_start", "forecast"]
    keep += [col for col in ("lower", "upper") if col in out.columns]
    return out[keep].sort_values("week_start")


def _cluster_profile_frame(clusters: dict[str, Any]) -> pd.DataFrame:
    rows = []
    for item in clusters.get("cluster_profiles", []):
        feature = item.get("feature")
        for cluster_id, value in item.get("values", {}).items():
            rows.append({
                "cluster": str(cluster_id),
                "feature": feature,
                "value": value,
            })
    if not rows:
        return pd.DataFrame(columns=["cluster", "feature", "value"])
    return pd.DataFrame(rows)


def _labels_frame(clusters: dict[str, Any]) -> pd.DataFrame:
    labels = clusters.get("labels", {})
    if not labels:
        return pd.DataFrame(columns=["sku_id", "cluster"])
    rows = [{"sku_id": sku_id, "cluster": str(cluster)} for sku_id, cluster in labels.items()]
    return pd.DataFrame(rows).sort_values(["cluster", "sku_id"])


def _metric_value(metrics: dict[str, Any], key: str) -> Any:
    nested = metrics.get("metrics", {})
    return nested.get(key, metrics.get(key))


def _format_float(value: Any, digits: int = 3) -> str:
    if value is None:
        return "n/d"
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def _render_overview(metrics: dict[str, Any], forecast: pd.DataFrame, clusters: dict[str, Any]) -> None:
    selected_model = metrics.get("selected_model", "n/d")
    mase = _metric_value(metrics, "mase")
    smape = _metric_value(metrics, "smape")
    beats_naive = _metric_value(metrics, "beats_seasonal_naive")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Modelo", str(selected_model))
    c2.metric("MASE", _format_float(mase))
    c3.metric("sMAPE", _format_float(smape))
    c4.metric("Clusters", str(clusters.get("n_clusters", "n/d")))

    if beats_naive is False:
        st.warning("El modelo seleccionado no bate al naive estacional en el backtest registrado.")
    elif beats_naive is True:
        st.success("El modelo seleccionado bate al naive estacional en el backtest registrado.")

    st.subheader("Forecast")
    chart_df = forecast.set_index("week_start")
    st.line_chart(chart_df, height=320)

    with st.expander("Datos del forecast", expanded=False):
        st.dataframe(forecast, width="stretch", hide_index=True)


def _render_model_tab(metrics: dict[str, Any]) -> None:
    ranking = pd.DataFrame(metrics.get("ranking", []))
    if ranking.empty:
        st.info("No hay ranking de modelos en metrics.json.")
        return

    st.subheader("Ranking de modelos")
    st.dataframe(ranking, width="stretch", hide_index=True)

    chart_cols = [col for col in ("mase", "smape") if col in ranking.columns]
    if chart_cols:
        chart = ranking.set_index("model")[chart_cols]
        st.bar_chart(chart, height=280)


def _render_clusters_tab(clusters: dict[str, Any]) -> None:
    labels = _labels_frame(clusters)
    profiles = _cluster_profile_frame(clusters)

    st.subheader("Segmentacion DBSCAN")
    st.write(clusters.get("summary", "Sin resumen de clustering."))

    c1, c2 = st.columns([1, 2])
    with c1:
        st.metric("Clusters", str(clusters.get("n_clusters", "n/d")))
        st.metric("Outliers", str(len(clusters.get("outliers", []))))
        if clusters.get("outliers"):
            st.write(", ".join(clusters["outliers"]))
    with c2:
        if not labels.empty:
            counts = labels["cluster"].value_counts().sort_index().rename("sku_count")
            st.bar_chart(counts, height=220)

    if not profiles.empty:
        st.subheader("Perfil de clusters")
        pivot = profiles.pivot(index="feature", columns="cluster", values="value")
        st.dataframe(pivot, width="stretch")

    if not labels.empty:
        with st.expander("Asignacion SKU -> cluster", expanded=False):
            st.dataframe(labels, width="stretch", hide_index=True)


def _render_trace_tab(trace: list[Any]) -> None:
    if not trace:
        st.info("No hay decision_trace.json para este run.")
        return

    st.subheader("Tool calls")
    trace_df = pd.DataFrame(trace)
    if "timestamp" in trace_df.columns:
        trace_df["timestamp"] = pd.to_datetime(trace_df["timestamp"], unit="s")
    visible_cols = [col for col in ("timestamp", "tool") if col in trace_df.columns]
    st.dataframe(trace_df[visible_cols], width="stretch", hide_index=True)

    with st.expander("Traza completa", expanded=False):
        st.json(trace)


def main() -> None:
    st.set_page_config(
        page_title="Agentic Demand Planner",
        page_icon=None,
        layout="wide",
    )

    st.title("Agentic Demand Planner")
    st.caption("Dashboard de artefactos: forecast, metricas, clusters, traza y recomendacion.")

    artifacts_dir = Path(os.getenv("ADE_ARTIFACTS_DIR", DEFAULT_ARTIFACTS_DIR)).expanduser()
    if not artifacts_dir.is_absolute():
        artifacts_dir = ROOT / artifacts_dir

    runs = _run_dirs(artifacts_dir)
    if not runs:
        st.error(f"No hay runs completos en {artifacts_dir}. Ejecuta `make demo-agent` primero.")
        st.stop()

    run = st.sidebar.selectbox("Run", runs, format_func=lambda p: p.name)
    st.sidebar.caption(str(run))

    data = load_run(str(run))
    forecast = _forecast_frame(data["forecast"])
    metrics = data["metrics"]
    clusters = data["clusters"]

    st.sidebar.markdown("### Run")
    st.sidebar.write(f"SKU: `{metrics.get('sku_id', 'n/d')}`")
    st.sidebar.write(f"Run ID: `{metrics.get('run_id', run.name)}`")
    st.sidebar.write(f"Horizonte: `{len(forecast)}` semanas")

    tab_overview, tab_model, tab_clusters, tab_recommendation, tab_trace = st.tabs([
        "Forecast",
        "Modelo",
        "Clusters",
        "Recomendacion",
        "Traza",
    ])

    with tab_overview:
        _render_overview(metrics, forecast, clusters)

    with tab_model:
        _render_model_tab(metrics)

    with tab_clusters:
        _render_clusters_tab(clusters)

    with tab_recommendation:
        st.markdown(data["recommendation"])

    with tab_trace:
        _render_trace_tab(data["trace"])


if __name__ == "__main__":
    main()
