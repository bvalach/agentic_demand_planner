# Demo en 3 minutos

Esta guía está pensada para una revisión técnica rápida: permite entender qué hace el repo y por qué
la arquitectura es útil sin leer toda la documentación.

## 1. Idea en una frase

El forecast no lo inventa el LLM: lo produce un runner estadístico auditable con herramientas
deterministas; OpenCode convierte esos artefactos en una recomendación de planificación de demanda.

## 2. Comandos previstos

```bash
cp .env.example .env
make demo-data
make demo-agent
make dashboard
```

`make test` valida el motor Python. `make demo-agent` ejecuta el runner Python, llama a OpenCode
con un modelo `opencode-go/*` para redactar y escribe artefactos reales en `artifacts/<run_id>/`.
La capa OpenCode puede sustituirse por otros modelos compatibles, incluidos modelos locales, sin
reescribir las herramientas estadísticas.
Para validar el flujo sin llamada al LLM: `ADE_SKIP_LLM=1 make demo-agent`.

## 3. Qué mirar

- `data/synthetic/ground_truth.json`: señal plantada y arquetipos conocidos.
- `artifacts/<run_id>/metrics.json`: MASE, sMAPE, bias, RMSE y cobertura.
- `artifacts/<run_id>/decision_trace.json`: tool calls, modelo ganador y justificación.
- `artifacts/<run_id>/recommendation.md`: recomendación de negocio final.

## 4. Resultado esperado

Para el SKU estacional por defecto `SKU-SAL-MOON`, la demo debería:

1. Detectar estacionalidad anual fuerte.
2. Incluir calendario/campañas como exógenas.
3. Comparar ETS, SARIMAX-Fourier y LightGBM.
4. Seleccionar el ganador por backtest temporal.
5. Redactar una acción logística concreta, con incertidumbre y riesgos.

## 5. Nota sobre los datos

El dataset es 100% sintético. El catálogo ficticio es un homenaje con referencias a Sailor Moon; no
incluye datos reales, datos de clientes ni información comercial de ninguna empresa.
