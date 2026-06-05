# Arquitectura — Agentic Demand Planner

## 1. Visión

Proyecto de referencia que separa con nitidez **tres responsabilidades**:

1. **Estadística determinista** (Python): clustering y forecasting clásico, testeable y auditable, sin LLM.
2. **Orquestación consultiva** (Python + OpenCode): un runner auditable encadena herramientas deterministas y OpenCode redacta la recomendación sobre artefactos.
3. **Contrato entre ambos** (MCP): el motor Python se expone como **servidor MCP**; el agente lo consume como cliente.

La decisión clave es esa separación: la utilidad vive en las *tools*, el contrato y los artefactos,
no en estar atado a un SDK o a un proveedor de modelos concreto.

## 2. Capas

```
┌─────────────────────────────────────────────────────────────┐
│  CAPA 6 · PRESENTACIÓN   CLI Python + dashboard (Streamlit)   │
├─────────────────────────────────────────────────────────────┤
│  CAPA 5 · AGENTE   runner Python + OpenCode: narrativa        │
│           modelo configurable: remoto o local compatible       │
├─────────────────────────────────────────────────────────────┤
│            ⇅  protocolo MCP (stdio / HTTP)                    │
├─────────────────────────────────────────────────────────────┤
│  CAPA 4 · TOOLS (MCP server, Python)                         │
│           stat_tools · calendar_tools · data_tools ·         │
│           forecast_tools   (contrato JSON-schema estable)    │
├─────────────────────────────────────────────────────────────┤
│  CAPA 3 · MODELADO   DBSCAN → ETS + SARIMAX-Fourier + LightGBM│
├─────────────────────────────────────────────────────────────┤
│  CAPA 2 · FEATURES   ts-features · calendario / efectos      │
├─────────────────────────────────────────────────────────────┤
│  CAPA 1 · DATOS   generador sintético + esquema canónico     │
│           data/synthetic (parquet) + data/reference          │
└─────────────────────────────────────────────────────────────┘
```

**Principio rector:** las capas 1-3 no dependen del LLM en absoluto y deben poder ejecutarse y
testearse de forma aislada (`pytest`). La capa 4 las envuelve en herramientas con contrato
estable. El runner de demo (5) ejecuta una secuencia explícita y OpenCode redacta sobre los
artefactos; la presentación (6) muestra. Así el proyecto funciona y es reproducible aunque cambies
de modelo o de runtime, incluidos modelos locales compatibles con OpenCode.

## 3. Frontera agente ↔ motor Python

El agente de demo vive en Python y llama a OpenCode para la capa consultiva. El ecosistema de
forecasting también vive en Python, pero queda separado por herramientas MCP para mantener un
contrato limpio y portable.

```
┌───────────────────────────────────────────────┐
│  agente Python + OpenCode                        │
│  runner auditable · redacción consultiva         │
└───────────────┬───────────────────────────────┘
                │  MCP (stdio en local; HTTP opcional)
┌───────────────▼───────────────────────────────┐
│  MCP server (Python) — motor ML como tools      │
│   stat_tools · calendar_tools ·                 │
│   data_tools · forecast_tools                   │
│    └─ envuelve: DBSCAN · ETS · SARIMAX-Fourier · LGBM │
└───────────────┬───────────────────────────────┘
                │ lee/escribe
┌───────────────▼───────────────────────────────┐
│  data/synthetic (parquet)  +  artefactos (json) │
│  metrics.json · decision_trace.json · recomend.  │
└───────────────┬───────────────────────────────┘
                │
┌───────────────▼───────────────────────────────┐
│  mini-dashboard (Streamlit) — lee artefactos    │
└────────────────────────────────────────────────┘
```

Beneficios:
- **Simplicidad operativa**: no hace falta instalar Go/Golang para ejecutar la demo.
- **Polivalencia**: el *mismo* servidor MCP podría consumirlo otro runtime sin tocar las tools.
- **Testabilidad**: el MCP server se puede invocar desde tests sin agente.

## 4. Runner actual y loop futuro

El loop del brief (`fetch → estacionalidad → forecast → recomendación`) se materializa como una
secuencia de llamadas a tools ejecutada por el runner Python:

```
  fetch datos            → data_tools.load_series(sku, canal, rango)
  analiza estacionalidad → stat_tools.seasonality(serie)          [STL · ADF · ACF]
                            calendar_tools.efectos_calendario(region, rango)
  segmenta               → forecast_tools.cluster(features)        [DBSCAN]
  genera forecast        → forecast_tools.fit_predict(serie, modelo, exog)
                            [ETS/SARIMAX si estacional regular · LightGBM si no]
  evalúa                 → stat_tools.backtest(modelo)             [MASE · sMAPE]
  traza decisión         → agent.decision
  redacta                → OpenCode sobre artefactos (opcional)
```

La demo actual prioriza reproducibilidad: el ranking de modelos gana por MASE y cualquier override
debe quedar explícito. La versión futura de mayor ambición es un cliente MCP interactivo donde el
LLM decida ramas según los números. Detalle en [AGENT_LOOP.md](AGENT_LOOP.md).

## 5. Decisiones de arquitectura (ADR resumidas)

| # | Decisión | Motivo | Alternativa descartada |
|---|----------|--------|------------------------|
| ADR-1 | Demo = runner Python + OpenCode | Menos dependencias locales; permite alternar modelos remotos o locales compatibles con OpenCode | CLI en Go/Golang para esta demo |
| ADR-2 | Tools vía **MCP server** Python | Contrato limpio + polivalencia entre runtimes | Subprocesos CLI con JSON (frágil); FFI (acoplado) |
| ADR-3 | Estacionalidad anual con **Fourier en SARIMAX**, no SARIMA estacional s=52 | s=52 es numéricamente inestable y pesado en datos semanales | SARIMA(p,d,q)(P,D,Q)₅₂ nativo |
| ADR-4 | **LightGBM global** (un modelo multi-serie) | Cross-learning para intermitentes y cold-start | Un modelo por serie (sin transferencia) |
| ADR-5 | Datos sintéticos con **verdad-terreno plantada** | Permite validar que el pipeline recupera la señal conocida | Datos puramente aleatorios (no validables) |
| ADR-6 | Dashboard = **Streamlit** que lee artefactos | Reutiliza la capa ML; cero backend extra; foco en la lectura operativa | React+FastAPI (diluye foco, más trabajo) |
| ADR-7 | `decision_trace.json` por ejecución | Hace auditable el razonamiento del agente y evita "LLM mágico" | Recomendación en markdown sin trazabilidad |

## 6. Stack tecnológico

- **Engine (Python ≥3.11):** pandas/polars, numpy, statsmodels (ETS/SARIMAX), lightgbm, scikit-learn (DBSCAN, StandardScaler), `mcp` SDK Python.
- **Agente (Python):** ejecuta el runner, llama a `opencode run` con un modelo configurable y registra la traza.
- **Runner headless (Python):** demo determinista sin LLM que orquesta tools MCP y escribe artefactos.
- **Dashboard:** Streamlit.
- **Tests:** `pytest` (engine).

## 7. Estructura de directorios

```
agentic_demand_planner/
├── README.md · LICENSE
├── docs/                        # documentación de arquitectura y roadmap
├── data/{synthetic, reference}/
│
├── engine/                      # Python — motor ML + MCP server
│   ├── pyproject.toml
│   ├── src/ade/
│   │   ├── data/      generator.py (Sailor Moon) · schema.py
│   │   ├── features/  ts_features.py · calendar.py
│   │   ├── models/    cluster.py · ets.py · sarimax_fourier.py · lgbm.py · selection.py
│   │   ├── tools/     stat_tools · calendar_tools · data_tools · forecast_tools
│   │   ├── mcp/       server.py        # expone tools vía MCP
│   │   └── report/    runner.py        # demo headless y artefactos
│   └── tests/                    # pytest del motor
│
├── agent/                       # Python — OpenCode
│   ├── opencode_plan.py          # CLI del agente de demo
│   └── internal/  prompts
│
└── dashboard/                   # Streamlit (lee artefactos)
```
