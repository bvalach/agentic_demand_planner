# Demo en 3 minutos

Esta guia esta pensada para una revision tecnica rapida: permite entender que hace el repo y por que
la arquitectura es util sin leer toda la documentacion.

## 1. Idea en una frase

El forecast no lo inventa el LLM: lo produce un runner estadistico auditable con herramientas
deterministas; OpenCode convierte esos artefactos en una recomendacion de planificacion de demanda.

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
reescribir las herramientas estadisticas.
Para validar el flujo sin llamada al LLM: `ADE_SKIP_LLM=1 make demo-agent`.

## 3. Que mirar

- `data/synthetic/ground_truth.json`: senal plantada y arquetipos conocidos.
- `artifacts/<run_id>/metrics.json`: MASE, sMAPE, bias, RMSE y cobertura.
- `artifacts/<run_id>/decision_trace.json`: tool calls, modelo ganador y justificacion.
- `artifacts/<run_id>/recommendation.md`: recomendacion de negocio final.

## 4. Resultado esperado

Para el SKU estacional por defecto `SKU-SAL-MOON`, la demo deberia:

1. Detectar estacionalidad anual fuerte.
2. Incluir calendario/campanas como exogenas.
3. Comparar ETS, SARIMAX-Fourier y LightGBM.
4. Seleccionar el ganador por backtest temporal.
5. Redactar una accion logistica concreta, con incertidumbre y riesgos.

## 5. Nota sobre los datos

El dataset es 100% sintetico. El catalogo ficticio es un homenaje con referencias a Sailor Moon; no
incluye datos reales, datos de clientes ni informacion comercial de ninguna empresa.
