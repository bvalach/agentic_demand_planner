# Contrato del servidor MCP — Agentic Demand Planner

El motor ML (Python) se expone como **servidor MCP**. El agente Python lo consume y luego llama a
OpenCode con un modelo remoto o local compatible para redactar la recomendación. Este documento fija el contrato:
nombre, propósito, input y output de cada herramienta. Las firmas son el **límite estable** entre
agente y motor — cambiarlas rompe a todos los clientes.

## Principios de diseño de las tools

1. **Deterministas por `run_id`.** Mismo input + mismo `run_id` + mismos artefactos → mismo output. Los handles (`series_ref`, `model_ref`, etc.) son estado explícito de ejecución, no estado oculto.
2. **JSON dentro / JSON fuera.** Tipos primitivos serializables; series pasan por referencia (`series_ref`), no inline, para no inflar el contexto del LLM.
3. **Resultado interpretable por un LLM.** Cada salida incluye campos numéricos *y* un breve `summary` textual que el agente puede citar.
4. **Granularidad media.** Ni una mega-tool "haz todo", ni 50 micro-tools. El contrato público expone 14 herramientas en 4 familias.
5. **Errores explícitos.** Campo `error` con código y mensaje; nunca excepción cruda al cliente.

> **`run_id`**: identificador de ejecución que agrupa handles, artefactos y trazas. Debe viajar en
> las llamadas que creen o consuman referencias.
>
> **`series_ref`**: identificador opaco (`{run_id, sku_id, customer_id?, warehouse_id?, range}`) que
> el motor resuelve contra `data/synthetic`. Evita mover miles de puntos por el canal MCP.

Convención común: toda herramienta que cree o consuma handles acepta `run_id?: str`. Si no se
recibe, el servidor crea uno y lo devuelve junto al primer handle.

## Familia `data_tools`

### `data.list_skus`
Lista el catálogo con filtros opcionales.
- **in:** `{ line?: str, category?: str, archetype?: str }`
- **out:** `{ skus: [{ sku_id, name, line, category, archetype }], count: int, summary: str }`

### `data.load_series`
Resuelve y materializa una serie (o agregado) como referencia + estadísticos de cabecera.
- **in:** `{ sku_id: str, customer_id?: str, warehouse_id?: str, agg?: "sku"|"sku_customer", date_from?: date, date_to?: date, run_id?: str }`
- **out:** `{ series_ref: str, n_obs: int, start: date, end: date, total_units: float, head: [...], summary: str }`

### `data.describe_series`
Estadística descriptiva de una serie ya cargada.
- **in:** `{ series_ref: str }`
- **out:** `{ mean, std, cv, pct_zeros, min, max, n_obs, summary }`

## Familia `stat_tools`

### `stat.seasonality`
Diagnóstico de estacionalidad y estacionariedad.
- **in:** `{ series_ref: str, period?: int (default 52) }`
- **out:**
  ```json
  {
    "seasonal_strength": 0.0,        // STL: 1 - Var(resid)/Var(resid+seasonal)
    "trend_strength": 0.0,
    "adf_pvalue": 0.0,               // estacionariedad
    "acf_significant_lags": [1, 52],
    "is_seasonal": true,
    "recommended_family": "sarimax", // pista, no decisión: "sarimax" | "lgbm"
    "summary": "Estacionalidad anual fuerte (0.71); ADF p=0.01; picos ACF en 1 y 52."
  }
  ```

### `stat.detect_outliers`
Outliers de la serie (no confundir con outliers de cluster).
- **in:** `{ series_ref: str, method?: "iqr"|"zscore"|"stl_resid" }`
- **out:** `{ outlier_weeks: [date...], n_outliers: int, summary }`

### `stat.backtest`
Validación temporal (rolling/expanding) de un modelo ya ajustado.
- **in:** `{ model_ref: str, folds?: int (default 4), horizon?: int (default 13) }`
- **out:**
  ```json
  {
    "mase": 0.0, "smape": 0.0, "mape": null, "bias": 0.0,
    "rmse": 0.0, "coverage": 0.8, "coverage_empirical": 0.8,
    "mase_scale": "seasonal_naive_52",
    "scale_value": 123.4,
    "scale_warning": null,
    "interval_calibration": {
      "method": "absolute_residual_conformal",
      "nominal_coverage": 0.8,
      "calibrated_half_width": 42.0,
      "coverage_empirical_calibrated": 0.81
    },
    "per_fold": [
      {
        "fold": 1, "status": "ok", "mase": 0.0,
        "rmse": 0.0, "coverage": 0.8, "residuals": [1.2, -0.4]
      }
    ],
    "eligible": true,
    "n_folds": 4,
    "n_attempted": 4,
    "beats_seasonal_naive": true,
    "summary": "MASE 0.62 (<1 ⇒ mejora sobre naïve estacional) en 4 folds."
  }
  ```

### `stat.metrics`
Métricas puntuales entre `actual` y `forecast` (utilidad genérica).
- **in:** `{ actual_ref: str, forecast_ref: str }`
- **out:** `{ smape, mape, bias, rmse, n_points, summary }`

## Familia `calendar_tools`

### `calendar.festivos`
Semanas sintéticas con reducción de días hábiles en un rango.
- **in:** `{ date_from?: date, date_to?: date }`
- **out:** `{ holidays: [{ date, name, type }], summary }`

### `calendar.campaigns`
Campañas comerciales activas (Festival de la Luna de Plata, etc.) en un rango.
- **in:** `{ date_from?: date, date_to?: date, category?: str }`
- **out:** `{ campaigns: [{ campaign_id, name, week_start, week_end, uplift_factor, categories }], summary }`

### `calendar.efectos_calendario`
Matriz de regresores de calendario por semana, lista para usar como exógenas.
- **in:** `{ date_from?: date, date_to?: date, run_id?: str }`
- **out:** `{ exog_ref: str, columns: [str...], n_rows: int, summary }`

## Familia `forecast_tools`

### `forecast.features`
Calcula el vector de features de serie temporal para clustering.
- **in:** `{ sku_ids?: [str...] (default: todos), run_id?: str }`
- **out:** `{ features_ref: str, columns: ["seasonal_strength","trend_strength","cv","pct_zeros","entropy","hist_len","acf1"], n_skus: int, summary }`

### `forecast.cluster`
DBSCAN sobre los features. Devuelve asignación y outliers.
- **in:** `{ features_ref: str, eps?: float, min_samples?: int (default 3), stability_bootstrap?: int (default 30), run_id?: str }`
- **out:**
  ```json
  {
    "labels": { "SKU-JAM-SATURN": 0, "SKU-FUE-CHIBIUSA": -1 },
    "n_clusters": 3,
    "outliers": ["SKU-FUE-CHIBIUSA"],
    "cluster_profiles": [
      {
        "feature": "seasonal_strength",
        "values": { "0": 0.68, "1": 0.22, "-1": 0.05 }
      }
    ],
    "stability": {
      "method": "feature_bootstrap_jaccard",
      "sku_stability": { "SKU-JAM-SATURN": 0.9 },
      "cluster_stability": [{ "cluster": 0, "mean_stability": 0.82, "status": "stable" }]
    },
    "summary": "3 clusters + 2 outliers. Cluster 0 = estacionales fuertes; outliers = cold-start."
  }
  ```

### `forecast.fit_predict`
Ajusta un modelo a una serie y predice el horizonte. ETS, SARIMAX-Fourier o LightGBM.
- **in:**
  ```json
  {
    "series_ref": "str",
    "model": "ets" | "sarimax_fourier" | "lgbm",
    "horizon": 13,
    "exog_ref": "str | null",
    "params": { "...": "opcional, override de hiperparámetros" }
  }
  ```
- **out:**
  ```json
  {
    "model_ref": "str",
    "forecast": [{ "week_start": "date", "yhat": 0.0, "lo": 0.0, "hi": 0.0 }],
    "model": "sarimax_fourier",
    "fit_summary": { "aic": 0.0, "n_fourier": 3, "order": "(1,1,1)" },
    "summary": "SARIMAX(1,1,1)+3 armónicos. Pico previsto sem 50 (Festival de la Luna de Plata)."
  }
  ```

### `forecast.select_model`
Compara modelos candidatos por backtest y devuelve el ganador (por serie o cluster).
- **in:** `{ series_ref: str, candidates?: ["ets","sarimax_fourier","lgbm"], horizon?: int, folds?: int, exog_ref?: str, run_id?: str }`
- **out:**
  ```json
  {
    "winner": "lgbm",
    "ranking": [
      {
        "model": "lgbm", "mase": 0.58, "eligible": true,
        "n_folds": 4, "n_attempted": 4,
        "mase_scale": "seasonal_naive_52",
        "interval_calibration": { "calibrated_half_width": 42.0 }
      },
      {
        "model": "ets", "mase": null, "eligible": false,
        "status": "not_eligible"
      }
    ],
    "backtest_policy": {
      "shared_splits": true,
      "horizon": 13,
      "splits": [{ "train_end": 104, "test_end": 117 }]
    },
    "rationale": "LightGBM gana por intermitencia alta y picos promo.",
    "summary": "Modelo recomendado: LightGBM (MASE 0.58 vs 0.74)."
  }
  ```

## Resumen del contrato (14 herramientas)

| Familia | Tools |
|---------|-------|
| `data_tools` | `list_skus` · `load_series` · `describe_series` |
| `stat_tools` | `seasonality` · `detect_outliers` · `backtest` · `metrics` |
| `calendar_tools` | `festivos` · `campaigns` · `efectos_calendario` |
| `forecast_tools` | `features` · `cluster` · `fit_predict` · `select_model` |

> Nota de implementación: los `*_ref` (`series_ref`, `exog_ref`, `features_ref`, `model_ref`) son
> handles de un store en memoria/disco del MCP server con TTL por `run_id`. Mantienen el contexto
> del LLM ligero y permiten encadenar tools sin reserializar datos. Cada ejecución debe escribir
> `decision_trace.json` con las tool calls, outputs clave, modelo elegido, métricas y cualquier
> override del agente.
