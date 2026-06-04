# Agentic Demand Planner

Planificador de demanda para el sector carnico que combina forecasting estadistico auditable con
un runner de herramientas, artefactos trazables y redaccion consultiva con OpenCode.

El objetivo del repo es mostrar una arquitectura transferible: el modelo no vive dentro del LLM.
El runner estadistico ejecuta herramientas deterministas, testeables y trazables; OpenCode usa los
artefactos resultantes para redactar una recomendacion de negocio y permite alternar modelos remotos
o locales compatibles sin tocar el motor.

> Dataset 100% sintetico. El catalogo ficticio es un homenaje con referencias a Sailor Moon; no
> contiene datos reales, datos de clientes ni informacion comercial de ninguna empresa.

## Que aporta

- Forecasting serio: DBSCAN para segmentacion/outliers, ETS/Holt-Winters y SARIMAX con Fourier
  para estacionalidad, y LightGBM global para intermitentes, promociones y cold-start.
- Arquitectura limpia para agentes: Python ejecuta estadistica; MCP separa el contrato entre motor
  y orquestadores; OpenCode redacta con modelos remotos o locales compatibles.
- Trazabilidad: cada ejecucion debe producir `decision_trace.json` con tool calls, metricas,
  seleccion de modelo y decisiones del agente.
- Comunicacion operativa: la salida final no es solo una prediccion, sino una recomendacion accionable.

## Arquitectura

```text
CLI Python: runner auditable + OpenCode (modelo configurable)
        |
        | MCP tools
        v
Servidor MCP Python
        |
        +--> datos sinteticos + features
        +--> DBSCAN
        +--> ETS / SARIMAX-Fourier / LightGBM
        +--> backtest + metricas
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

## Quickstart previsto

El motor Python, el servidor MCP, el runner/redactor OpenCode y el dashboard estan implementados.

```bash
cp .env.example .env
make demo-data
make demo-agent
make dashboard
```

Para probar solo la parte determinista sin llamada al LLM:

```bash
ADE_SKIP_LLM=1 make demo-agent
```

Comandos principales:

```bash
make test          # ejecuta tests Python
make demo-data     # genera datos sinteticos y ground_truth.json
make demo-agent    # ejecuta runner estadistico y redaccion OpenCode
ADE_SKIP_LLM=1 make demo-agent  # runner + recomendacion base, sin LLM
make dashboard     # abre el dashboard Streamlit sobre artefactos
```

## Demo actual

1. Generar un dataset semanal sintetico de 36 SKUs, 5 clientes y 2 almacenes.
2. Recuperar patrones plantados: estacionales, intermitentes, promo-driven y cold-start.
3. Seleccionar modelo por backtest temporal usando MASE como metrica principal.
4. Ejecutar el runner estadistico y, salvo `--skip-llm`, redactar con OpenCode para `SKU-SAL-MOON`.
5. Obtener una recomendacion con demanda prevista, intervalo, modelo ganador, fiabilidad y accion
   logistica.

Siguiente mejora natural: evolucionar el runner secuencial hacia un loop MCP interactivo donde el
LLM decida llamadas de herramientas en tiempo real.

## Documentacion

- [docs/README.md](docs/README.md): mapa de documentacion.
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): capas, frontera MCP y decisiones ADR.
- [docs/DATA_MODEL.md](docs/DATA_MODEL.md): esquema, generador sintetico y artefactos.
- [docs/ML_PIPELINE.md](docs/ML_PIPELINE.md): clustering, forecasting, backtesting y metricas.
- [docs/MCP_TOOLS.md](docs/MCP_TOOLS.md): contrato estable de herramientas MCP.
- [docs/AGENT_LOOP.md](docs/AGENT_LOOP.md): runner actual, prompts y OpenCode con modelos remotos/locales.
- [docs/ROADMAP.md](docs/ROADMAP.md): hitos y criterios de aceptacion.
- [docs/PROJECT_STORY.md](docs/PROJECT_STORY.md): historia tecnica, transferibilidad y utilidad del proyecto.
- [DEMO.md](DEMO.md): guia de evaluacion rapida.

## Licencia

MIT. Ver [LICENSE](LICENSE).
