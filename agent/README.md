# Agent CLI

Estado: agente OpenCode implementado vía Python.

Este directorio contiene la capa de orquestación del agente. La demo usa
`opencode run` con modelos de la suscripción `opencode-go/*` para redactar la
recomendación consultiva a partir de artefactos estadísticos ya calculados por
el engine Python.

No usa Codex ni Claude Code como provider del producto.

## Objetivo

El agente no calcula forecasts. Su responsabilidad es:

1. Abrir una ejecución con `run_id`.
2. Ejecutar el runner estadístico Python.
3. Producir artefactos: forecast, métricas, clusters, traza y recomendación base.
4. Llamar a OpenCode con un modelo `opencode-go/*` de bajo coste.
5. Sustituir `recommendation.md` por una recomendación consultiva mejor redactada.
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

## Frontera técnica

Python orquesta y calcula. OpenCode redacta la capa consultiva con la
suscripción `opencode-go`. MCP sigue siendo el contrato natural para una
siguiente iteración de tool-use nativo, pero no hace falta instalar ni registrar
ningún MCP global en este equipo para esta demo.
