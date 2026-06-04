# Agent CLI

Estado: agente OpenCode implementado via Python.

Este directorio contiene la capa de orquestacion del agente. La demo usa
`opencode run` con modelos de la suscripcion `opencode-go/*` para redactar la
recomendacion consultiva a partir de artefactos estadisticos ya calculados por
el engine Python.

No usa Codex ni Claude Code como provider del producto.

## Objetivo

El agente no calcula forecasts. Su responsabilidad es:

1. Abrir una ejecucion con `run_id`.
2. Ejecutar el runner estadistico Python.
3. Producir artefactos: forecast, metricas, clusters, traza y recomendacion base.
4. Llamar a OpenCode con un modelo `opencode-go/*` de bajo coste.
5. Sustituir `recommendation.md` por una recomendacion consultiva mejor redactada.
6. Registrar la llamada `opencode.run` en `decision_trace.json`.

## CLI

```bash
python agent/opencode_plan.py \
  --sku SKU-JAM-SATURN \
  --horizon 13 \
  --provider opencode \
  --model opencode-go/deepseek-v4-flash \
  --run-id demo-local
```

Para probar solo la parte determinista sin gastar tokens:

```bash
python agent/opencode_plan.py --skip-llm
```

## Frontera tecnica

Python orquesta y calcula. OpenCode redacta la capa consultiva con la
suscripcion `opencode-go`. MCP sigue siendo el contrato natural para una
siguiente iteracion de tool-use nativo, pero no hace falta instalar ni registrar
ningun MCP global en este equipo para esta demo.
