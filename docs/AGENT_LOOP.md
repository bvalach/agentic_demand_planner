# Agent runner y polivalencia multi-runtime

La demo actual vive en **Python + OpenCode** y puede usar modelos remotos `opencode-go/*` o modelos
locales compatibles. Su trabajo **no** es hacer estadística dentro del LLM: primero ejecuta un runner
Python determinista que encadena las mismas herramientas del motor y escribe artefactos auditables;
despues OpenCode redacta la recomendación final usando solo esos artefactos.

Esto es deliberadamente más simple que un loop MCP interactivo: reduce dependencias y hace que la
demo sea reproducible. La evolución natural del proyecto es sustituir el runner secuencial por un
cliente MCP donde el LLM decida las tool calls en tiempo real.

## 1. Anatomía implementada

```
RUNNER PYTHON (determinista)
        │
        ▼
data.load_series → stat.seasonality → calendar.efectos_calendario
        │
        ▼
forecast.features → forecast.cluster → forecast.select_model
        │
        ▼
forecast.fit_predict → stat.backtest
        │
        ▼
artifacts/<run_id>/forecast.parquet · metrics.json · decision_trace.json
        │
        ▼
OPENCODE RUN (redactor consultivo sobre artefactos, sin recalcular)
        │
        ▼
SÍNTESIS FINAL → recommendation.md + decision_trace.json
```

## 2. Secuencia ejecutada por el runner

| Paso | Tool | Papel en la ejecución |
|------|------|-------------------------|
| 1 | `data.load_series` | Carga la serie objetivo. |
| 2 | `data.describe_series` | Resume volumen, dispersión y ceros. |
| 3 | `stat.seasonality` | Diagnostica estacionalidad y familia recomendada. |
| 4 | `calendar.efectos_calendario` | Prepara exógenas de calendario y campañas. |
| 5 | `forecast.features` + `forecast.cluster` | Segmenta el catálogo, identifica outliers y estima estabilidad bootstrap. |
| 6 | `forecast.select_model` | Compara ETS, SARIMAX-Fourier y LightGBM por MASE con folds compartidos y exógenas consistentes. |
| 7 | `forecast.fit_predict` | Ajusta el ganador y predice el horizonte. |
| 8 | `stat.backtest` | Registra MASE, denominador usado, sMAPE, bias, RMSE, cobertura, residuos y calibración de intervalos. |
| 9 | `agent.decision` | Deja una decisión final auditable con ranking, riesgos y override si aplica. |

## 3. Qué decide hoy y qué queda para el loop interactivo

Hoy la decisión de modelo es métrica: gana el menor MASE entre candidatos válidos. El runner añade
notas de riesgo si el modelo no bate al naïve estacional, si el SKU es outlier de DBSCAN o si la
diferencia entre candidatos es estrecha. Si hay redacción OpenCode, el LLM no recalcula: interpreta
`metrics.json`, `clusters.json`, `decision_trace.json` y `recommendation.md`.

El loop MCP interactivo pendiente sí debería permitir ramas como:

- `seasonal_strength` bajo y `pct_zeros` alto → saltar SARIMAX e ir directo a LightGBM.
- SKU outlier (`-1`) → tratarlo como cold-start y advertir incertidumbre alta.
- `backtest.beats_seasonal_naive == false` → reintentar con otra exógena o más armónicos.
- Campaña activa en el horizonte (`calendar.campaigns`) → verificar `uplift_factor` y citarlo.
- Override del ganador métrico → registrar motivo, riesgo y métrica sacrificada.

## 4. El system prompt (esqueleto)

```
Eres un demand planner senior de una empresa cárnica (embutidos). Trabajas con un
catálogo de productos curados con estacionalidad fuerte (Navidad, Semana Santa, verano).

Tienes herramientas para: cargar series, diagnosticar estacionalidad, consultar el
calendario comercial, segmentar el catálogo (clustering) y ajustar modelos de forecast
(SARIMAX con Fourier, o LightGBM). NO calcules tú las predicciones: usa las herramientas.

Procedimiento:
  1. Entiende la serie (carga + descripción + estacionalidad).
  2. Decide la familia de modelo según los diagnósticos (heurísticas abajo).
  3. Selecciona y ajusta el modelo; valida con backtest (MASE < 1 es el listón).
  4. Redacta una recomendación de negocio: cifra de demanda prevista, ventana de pico,
     implicación logística (p. ej. adelanto de curación), riesgos e incertidumbre.

Heurísticas de modelo:
  - Estacionalidad fuerte y regular → SARIMAX-Fourier.
  - Muchos ceros / intermitente, o histórico corto (cold-start), o picos por promo → LightGBM.
  - Outlier de clustering → cold-start: avisa de incertidumbre alta.

Tono: profesional. Guiños temáticos ligeros permitidos (los nombres de productos y
campañas son de fantasía), pero el análisis es serio y las cifras mandan.
```

## 5. Provider de demo

La demo usa `opencode run` como provider externo:

```bash
python agent/opencode_plan.py \
  --provider opencode \
  --model opencode-go/deepseek-v4-flash
```

El mensaje tecnico se mantiene: la utilidad esta en las tools, la seleccion de modelos y la
trazabilidad; el modelo de lenguaje redacta e interpreta, pero no calcula el forecast. Al usar
OpenCode, la capa de redaccion puede cambiar entre modelos remotos `opencode-go/*` o modelos locales
compatibles sin tocar el motor estadistico.

## 6. Salida final

La síntesis produce `recommendation.md` y `decision_trace.json` (ver [DATA_MODEL.md](DATA_MODEL.md)
§5), que el **dashboard** muestra junto a los gráficos de forecast y clusters. La recomendación es
la capa consultiva; la traza es la capa auditable. Estructura sugerida de la recomendación:

1. **Titular**: demanda prevista del SKU/cluster para el horizonte, con rango.
2. **Estacionalidad y campaña**: ventana de pico y campaña responsable.
3. **Modelo y fiabilidad**: modelo elegido, MASE, ¿bate al naïve?
4. **Acción logística**: implicación operativa (p. ej. *"adelantar curación de Jamón Saturn 6
   semanas para cubrir el Festival de la Luna de Plata"*).
5. **Riesgos e incertidumbre**: cold-start, intervalos anchos, SKUs sin modelo fiable.

`decision_trace.json` recoge la secuencia de tool calls y una entrada final `agent.decision` con
`run_id`, `sku_id`, ranking de modelos, decisión final, métricas, override y riesgos.

## 7. Modo de ejecución

- **CLI:** `python agent/opencode_plan.py --sku SKU-SAL-MOON --horizon 13 --provider opencode`
  → corre el runner end-to-end, escribe artefactos y actualiza la recomendación con OpenCode.

- **Sin LLM:** `python agent/opencode_plan.py --sku SKU-SAL-MOON --horizon 13 --skip-llm`
  → genera los mismos artefactos estadísticos y una recomendación base reproducible.
