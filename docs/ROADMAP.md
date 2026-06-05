# Roadmap de implementación

Orden recomendado de construcción. Filosofía: **construir de abajo arriba** (datos → modelos →
tools → agente → presentación), de modo que cada capa sea testeable antes de montar la siguiente.
Cada hito entrega algo demostrable por sí solo.

## Estado actual

- **Hitos 0-4:** implementados y cubiertos por tests (`make test`).
- **Runner headless:** implementado en Python para producir `forecast.parquet`, `metrics.json`,
  `clusters.json`, `decision_trace.json` y `recommendation.md` sin llamada al LLM.
- **Hito 5:** implementado como runner auditable + redactor OpenCode con modelo configurable.
  El loop MCP interactivo donde el LLM decide cada tool call queda como evolución posterior.
- **Hito 6:** dashboard implementado.

## Hito 0 — Andamiaje

- Estructura de carpetas (`engine/`, `agent/`, `dashboard/`, `data/`, `tests/`).
- `engine/pyproject.toml` y `agent/`. Entornos en `~/.venvs/` o `/tmp/` (no en el repo).
- README raíz que apunte a `docs/`.

**Demostrable:** el esqueleto compila/importa en vacío.

**Criterios de aceptación:**
- `make test` existe y documenta qué falta si el engine/agente aún no están implementados.
- `README.md`, `.env.example`, `DEMO.md` y `docs/PROJECT_STORY.md` existen.
- La estructura pública del repo comunica que los datos son 100% sintéticos.

## Hito 1 — Datos sintéticos (capa 1)

- `engine/src/ade/data/schema.py` — esquema canónico (ver [DATA_MODEL.md](DATA_MODEL.md)).
- `engine/src/ade/data/generator.py` — generador Sailor Moon con verdad-terreno y 4 arquetipos.
- Maestros (SKU, cliente, almacén, campaña) + `calendar_weekly`.
- Salida a `data/synthetic/*.parquet` + `ground_truth.json`.

**Demostrable:** dataset reproducible (semilla fija) con clusters plantados; inspección visual de
las series por arquetipo. **Tests:** dimensiones, no-negatividad, % ceros por arquetipo, presencia
de picos de campaña.

**Criterios de aceptación:**
- `make demo-data` genera `data/synthetic/demand_weekly.parquet` y `data/synthetic/ground_truth.json`.
- `pytest engine/tests -k data` valida dimensiones, no-negatividad y señal plantada.
- El manifiesto declara explícitamente que el dataset es sintético y homenaje ficticio.

## Hito 2 — Features + clustering (capas 2-3a)

- `features/ts_features.py` (STL, cv, pct_zeros, entropía, hist_len…) + `features/calendar.py`.
- `models/cluster.py` — DBSCAN con calibración de `eps` (k-distance).

**Demostrable:** DBSCAN recupera la partición por arquetipo. **Test clave:** ARI/pureza vs.
etiquetas de `ground_truth.json`.

**Criterios de aceptación:**
- `pytest engine/tests -k cluster` calcula ARI/pureza contra `ground_truth.json`.
- El output incluye perfil por cluster y outliers interpretables.
- El pipeline conserva una baseline simple por reglas para comparar contra DBSCAN.

## Hito 3 — Forecasting + selección (capa 3b)

- `models/ets.py` — ETS/Holt-Winters estacional (s=52) para series anuales regulares.
- `models/sarimax_fourier.py` — SARIMAX con armónicos de Fourier (s=52) + exógenas.
- `models/lgbm.py` — LightGBM global (lags, calendario, identidad; Tweedie para intermitentes).
- `models/selection.py` — backtest temporal + elección por MASE.

**Demostrable:** forecast + intervalos por serie; tabla de métricas; A→ETS/SARIMAX y B/C/D→LGBM se
cumplen mayoritariamente. **Tests:** MASE < 1 en arquetipos modelables; cobertura de intervalos.

**Criterios de aceptación:**
- `pytest engine/tests -k forecast` ejecuta backtest temporal sin shuffle.
- `metrics.json` incluye MASE, sMAPE, bias, RMSE, cobertura e hiperparámetros.
- La selección de modelo se puede explicar con ranking métrico, no sólo con narrativa.

## Hito 4 — Servidor MCP (capa 4)

- `tools/` — envuelven las capas 1-3 con el contrato de [MCP_TOOLS.md](MCP_TOOLS.md).
- `mcp/server.py` — expone las tools MCP; store de `*_ref` con TTL por run.

**Demostrable:** llamar a las tools por MCP desde un cliente de prueba (sin LLM). **Tests:**
contrato de cada tool (in/out, manejo de errores, idempotencia).

**Criterios de aceptación:**
- Cada tool acepta o propaga `run_id` cuando crea/consume handles.
- Los `*_ref` son trazables dentro de una ejecución.
- Los tests de contrato verifican JSON válido, errores explícitos y estabilidad de output.

## Hito 5 — Agente OpenCode (capa 5)

- `agent/opencode_plan.py` — CLI de demo (`python agent/opencode_plan.py ...`).
- `agent/internal/prompts` — system prompt con heurísticas (ver [AGENT_LOOP.md](AGENT_LOOP.md)).

**Demostrable:** `make demo-agent` corre el runner end-to-end, llama a `opencode run` con un modelo
remoto o local compatible para redactar y escribe `recommendation.md`.

**Criterios de aceptación:**
- `make demo-agent` genera artefactos vía runner Python y redacción OpenCode.
- Si el agente contradice el ganador métrico, el override queda registrado con motivo y riesgo.
- El comando no requiere instalar Go/Golang ni un servidor MCP global.

## Hito 6 — Dashboard (capa 6)

- `dashboard/` (Streamlit) — lee artefactos: series, clusters, forecast+intervalos, métricas y la
  recomendación en markdown.

**Demostrable:** la cara visible para una revisión técnica; navegación por SKU/cluster y lectura de la
recomendación.

**Criterios de aceptación:**
- `make dashboard` arranca Streamlit sobre artefactos ya generados.
- La pantalla inicial muestra forecast, intervalos, métricas, cluster y recomendación.
- El dashboard no recalcula modelos: sólo lee artefactos.

## Hito 7 — Publicación y transferibilidad

- README raíz con narrativa, GIF/screenshots del dashboard y del CLI.
- Documentar la frontera MCP y la polivalencia (es el argumento diferenciador).
- (Opcional) demo del runtime alternativo o de un modelo local vía OpenCode.

**Criterios de aceptación:**
- `DEMO.md` permite evaluar el repo en 3 minutos.
- El README raíz explica el problema, la arquitectura y la utilidad transferible sin depender de leer todos los docs.
- Hay capturas/GIFs cuando exista interfaz funcional.

---

## Dependencias entre hitos

```
H0 ─► H1 ─► H2 ─► H3 ─► H4 ─► H5 ─► H6 ─► H7
                  └────────────┘
        (H4 necesita H1-H3; H5 necesita H4; H6 necesita H3/H5)
```

## Riesgos y mitigaciones

| Riesgo | Mitigación |
|--------|-----------|
| SARIMAX s=52 inestable | Fourier desde el inicio (ADR-3), no SARIMA estacional nativo. |
| DBSCAN no separa arquetipos | Calibrar `eps` con k-distance; si falla, revisar escalado de features. |
| Intermitentes rompen MAPE | Métrica principal = MASE; MAPE solo informativo. |
| Contexto del LLM se infla | `*_ref` por handle, nunca series inline; summaries cortos en cada tool. |
| Frontera agente↔motor frágil | MCP estándar y tests de contrato en H4. |
| Ambigüedad sobre datos reales | Aviso visible: dataset 100% sintético, ficticio y sin datos de clientes. |
| Sobre-tematizar Sailor Moon | Mantenerlo como homenaje en nombres/guiños; la decisión técnica y las métricas mandan. |
