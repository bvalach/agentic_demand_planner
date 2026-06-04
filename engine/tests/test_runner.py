"""Tests del runner headless de artefactos."""

from pathlib import Path

import json
import pandas as pd

from ade.report.runner import run_demo

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "synthetic"


def test_run_demo_writes_artifacts(tmp_path):
    result = run_demo(
        sku_id="SKU-SAL-VENUS",
        horizon=4,
        run_id="test-run",
        data_dir=DATA_DIR,
        output_dir=tmp_path,
        candidates=["sarimax_fourier"],
    )

    run_dir = tmp_path / "test-run"
    assert Path(result["forecast"]).exists()
    assert Path(result["metrics"]).exists()
    assert Path(result["recommendation"]).exists()
    assert Path(result["decision_trace"]).exists()

    forecast = pd.read_parquet(run_dir / "forecast.parquet")
    metrics = json.loads((run_dir / "metrics.json").read_text())
    recommendation = (run_dir / "recommendation.md").read_text()
    trace = json.loads((run_dir / "decision_trace.json").read_text())

    assert len(forecast) == 4
    assert metrics["selected_model"] == "sarimax_fourier"
    assert metrics["agent_mode"] == "headless_runner"
    assert "rmse" in metrics["metrics"]
    assert "coverage" in metrics["metrics"]
    assert "coverage_empirical" in metrics["metrics"]
    assert "interval_calibration" in metrics["metrics"]
    assert "mase_scale" in metrics["metrics"]
    assert "per_fold" in metrics["metrics"]
    assert "fit_summary" in metrics
    assert "forecast_summary" in metrics
    assert metrics["audit"]["override"] is None
    assert metrics["audit"]["risk_notes"]
    assert {"lo_raw", "hi_raw", "coverage_empirical"}.issubset(forecast.columns)
    assert "Recomendacion de demanda" in recommendation
    assert len(trace) >= 6
    assert trace[-1]["tool"] == "agent.decision"
