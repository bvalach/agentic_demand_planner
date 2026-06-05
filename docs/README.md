# Documentación — Agentic Demand Planner

Documentación de **Agentic Demand Planner**: un planificador de demanda para el sector cárnico que
combina un runner Python, redacción OpenCode con modelos remotos o locales compatibles, y un motor
de forecasting clásico en Python (DBSCAN → SARIMAX + LightGBM), sobre datos **100% sintéticos**.
El dataset ficticio es un homenaje con referencias a *Sailor Moon*; no contiene datos reales,
datos de clientes ni información comercial de ninguna empresa.

> **Propósito del proyecto:** referencia ejecutable de planificación de demanda con herramientas
> estadísticas auditables, contrato MCP portable y orquestación OpenCode. El mismo patrón puede
> moverse entre runtimes y modelos, incluidos modelos locales compatibles.
> El LLM **no** hace el forecast: el runner ejecuta herramientas estadísticas deterministas y
> OpenCode traduce el resultado a una recomendación de negocio.

## Mapa de documentos

| Documento | Contenido |
|-----------|-----------|
| [ARCHITECTURE.md](ARCHITECTURE.md) | Visión de capas, frontera MCP, runner actual y decisiones de arquitectura (ADR). |
| [DATA_MODEL.md](DATA_MODEL.md) | Esquema canónico de datos, maestros Sailor Moon, los 4 arquetipos de serie y su verdad-terreno generativa. |
| [MCP_TOOLS.md](MCP_TOOLS.md) | Contrato del servidor MCP: las herramientas con sus firmas y JSON-schemas. |
| [ML_PIPELINE.md](ML_PIPELINE.md) | Pipeline *cluster-then-forecast* en detalle: features, DBSCAN, SARIMAX-Fourier, LightGBM, selección y backtest. |
| [AGENT_LOOP.md](AGENT_LOOP.md) | Runner actual, prompts y OpenCode con modelos remotos/locales. |
| [ROADMAP.md](ROADMAP.md) | Orden de implementación recomendado por hitos. |
| [PROJECT_STORY.md](PROJECT_STORY.md) | Historia del proyecto: problema, decisión técnica, transferibilidad, trade-offs y resultado esperado. |

## Decisiones fijadas (sesión de diseño)

- **Runtime principal de demo:** Python + OpenCode usando modelos remotos `opencode-go/*` o modelos locales compatibles.
- **Frontera agente↔motor:** servidor **MCP** en Python que expone el motor ML.
- **Datos:** semanal · 3 años (≈156 semanas) · 36 SKUs · 100% sintéticos.
- **Entrega:** runner headless determinista, redactor OpenCode y mini-dashboard web.
- **Temática Sailor Moon:** homenaje explícito en un dataset ficticio — nombres en el maestro de datos + guiños ligeros en la narrativa; análisis estadístico 100% serio.
- **Trazabilidad:** cada ejecución escribe artefactos y `decision_trace.json` para auditar tool calls, métricas, selección de modelo y recomendación.

## Estado

Motor Python, datos sintéticos, features, modelos, tools MCP, runner/redactor OpenCode y dashboard
implementados y testeados. Ver
[ROADMAP.md](ROADMAP.md) para el estado por hito.
