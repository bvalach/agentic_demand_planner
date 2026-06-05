# Agentic Demand Planner

Planificador de demanda para el sector cárnico que combina forecasting estadístico auditable con un runner de herramientas, artefactos trazables y redacción consultiva con OpenCode.

El objetivo del repo es mostrar una arquitectura transferible: el modelo no vive dentro del LLM. El runner estadístico ejecuta herramientas deterministas, testeables y trazables; OpenCode usa los artefactos resultantes para redactar una recomendación de negocio y permite alternar modelos remotos o locales compatibles sin tocar el motor.

> **Dataset 100% sintético.** El catálogo ficticio es un homenaje con referencias a Sailor Moon; no contiene datos reales, datos de clientes ni información comercial de ninguna empresa.

## Estado del proyecto

**Implementado:** Hitos 0-6 completos (ver [ROADMAP.md](docs/ROADMAP.md))

- ✅ Motor Python con datos sintéticos, features, clustering y forecasting
- ✅ Servidor MCP con contrato estable de herramientas
- ✅ Runner headless determinista (sin LLM)
- ✅ Agente OpenCode con redacción consultiva
- ✅ Dashboard Streamlit
- ✅ Tests automatizados

**Pendiente:** Hito 7 (publicación con screenshots/GIFs)

## Prerequisites

- **Python 3.11+**
- **make** (para ejecutar los comandos del Makefile)
- **pip** (para instalar dependencias)

## Instalación

### 1. Crear entorno virtual

```bash
python3.11 -m venv ~/.venvs/ade
source ~/.venvs/ade/bin/activate
```

### 2. Instalar dependencias del motor

```bash
cd engine
pip install -e .
```

### 3. Instalar dependencias del dashboard (opcional)

```bash
cd engine
pip install -e '.[dashboard]'
```

### 4. Configurar variables de entorno

```bash
cp .env.example .env
```

El archivo `.env` ya tiene valores por defecto funcionales. Las variables principales son:

- `ADE_PROVIDER`: provider del agente (`opencode` por defecto)
- `ADE_OPENCODE_MODEL`: modelo a usar (`opencode-go/deepseek-v4-flash` por defecto)
- `ADE_SKU`: SKU de demo (`SKU-SAL-MOON` por defecto)
- `ADE_SKIP_LLM`: si está en `1`, omite la llamada al LLM

## Uso

### Generar datos sintéticos

```bash
make demo-data
```

**Qué hace:** Ejecuta el generador de datos sintéticos con 36 SKUs, 5 clientes y 2 almacenes.

**Qué genera:**
- `data/synthetic/demand_weekly.parquet` — tabla de hechos con demanda semanal
- `data/synthetic/ground_truth.json` — parámetros generativos plantados (verdad-terreno)
- `data/synthetic/*_master.parquet` — maestros de SKU, cliente, almacén y campaña

### Ejecutar el runner estadístico

```bash
make demo-agent
```

**Qué hace:** Ejecuta el runner Python que encadena herramientas MCP (carga de datos, diagnóstico de estacionalidad, clustering, selección de modelo, forecasting y backtest). Luego llama a OpenCode para redactar una recomendación consultiva.

**Qué genera en `artifacts/demo-local/`:**
- `forecast.parquet` — predicción con intervalos para el horizonte (13 semanas)
- `metrics.json` — MASE, sMAPE, bias, RMSE, cobertura e hiperparámetros
- `clusters.json` — asignación SKU→cluster con perfiles y estabilidad
- `decision_trace.json` — traza completa de tool calls, modelo ganador y justificación
- `recommendation.md` — recomendación de negocio redactada por OpenCode

**Para ejecutar sin LLM** (solo runner determinista):

```bash
ADE_SKIP_LLM=1 make demo-agent
```

### Ver el dashboard

```bash
make dashboard
```

**Qué hace:** Arranca Streamlit en `http://localhost:8501` para visualizar los artefactos generados.

**Qué muestra:**
- Series temporales por SKU/cluster
- Forecast con intervalos de confianza
- Métricas de backtest (MASE, sMAPE, bias, RMSE)
- Clusters y outliers detectados por DBSCAN
- Recomendación consultiva en markdown

### Ejecutar tests

```bash
make test
```

**Qué hace:** Ejecuta `pytest` sobre `engine/tests` para validar el motor Python.

**Tests incluidos:**
- Validación de dimensiones y no-negatividad de datos sintéticos
- Recuperación de arquetipos plantados (ARI/pureza vs. ground truth)
- Backtest temporal con MASE < 1 en arquetipos modelables
- Cobertura de intervalos de confianza
- Contrato de herramientas MCP (idempotencia, manejo de errores)

## Arquitectura

```text
CLI Python: runner auditable + OpenCode (modelo configurable)
        |
        | MCP tools
        v
Servidor MCP Python
        |
        +--> datos sintéticos + features
        +--> DBSCAN (clustering)
        +--> ETS / SARIMAX-Fourier / LightGBM
        +--> backtest + métricas
        |
        v
artifacts/<run_id>/
        +--> forecast.parquet
        +--> metrics.json
        +--> decision_trace.json
        +--> recommendation.md
        |
        v
Dashboard Streamlit
```

**Principio clave:** Las capas 1-3 (datos, features, modelado) no dependen del LLM y pueden ejecutarse de forma aislada. La capa 4 las envuelve en herramientas MCP con contrato estable. El runner (capa 5) ejecuta una secuencia explícita y OpenCode redacta sobre los artefactos. Así el proyecto funciona aunque cambies de modelo o runtime.

## Qué aporta

- **Forecasting serio:** DBSCAN para segmentación/outliers, ETS/Holt-Winters y SARIMAX con Fourier para estacionalidad, y LightGBM global para intermitentes, promociones y cold-start.
- **Arquitectura limpia para agentes:** Python ejecuta estadística; MCP separa el contrato entre motor y orquestadores; OpenCode redacta con modelos remotos o locales compatibles.
- **Trazabilidad:** cada ejecución produce `decision_trace.json` con tool calls, métricas, selección de modelo y decisiones del agente.
- **Comunicación operativa:** la salida final no es solo una predicción, sino una recomendación accionable con demanda prevista, intervalo, modelo ganador, fiabilidad y acción logística.

## Documentación

- [docs/README.md](docs/README.md) — mapa de documentación
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — capas, frontera MCP y decisiones ADR
- [docs/DATA_MODEL.md](docs/DATA_MODEL.md) — esquema, generador sintético y artefactos
- [docs/ML_PIPELINE.md](docs/ML_PIPELINE.md) — clustering, forecasting, backtesting y métricas
- [docs/MCP_TOOLS.md](docs/MCP_TOOLS.md) — contrato estable de herramientas MCP
- [docs/AGENT_LOOP.md](docs/AGENT_LOOP.md) — runner actual, prompts y OpenCode
- [docs/ROADMAP.md](docs/ROADMAP.md) — hitos y criterios de aceptación
- [docs/PROJECT_STORY.md](docs/PROJECT_STORY.md) — historia técnica y transferibilidad
- [DEMO.md](DEMO.md) — guía de evaluación rápida en 3 minutos

## Licencia

MIT. Ver [LICENSE](LICENSE).
