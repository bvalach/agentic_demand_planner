# Historia del proyecto

## Problema

Muchas demos de agentes parecen impresionantes, pero esconden una debilidad: el LLM hace demasiado.
Si el modelo de lenguaje calcula, predice y recomienda sin controles, el resultado es difícil de
auditar y difícil de llevar a un entorno de negocio.

En planificación de demanda, eso es especialmente delicado. Una mala predicción no es solo un error
técnico: puede convertirse en roturas de stock, exceso de inventario, curación iniciada demasiado
tarde o decisiones comerciales sin base.

## Tesis del proyecto

La utilidad del proyecto no está en pedirle a un LLM que "haga forecast". Está en diseñar un
sistema transferible donde:

- las herramientas estadísticas son deterministas, testeables y auditables;
- el runner ejecuta una secuencia auditable de herramientas y deja preparada la frontera para tool-use interactivo;
- la recomendación final traduce métricas a acción operativa;
- cada decisión queda trazada en artefactos revisables.

## Decisión técnica

El repo separa tres responsabilidades:

1. **Engine Python**: datos sintéticos, features, clustering, forecasting, backtesting y métricas.
2. **Servidor MCP**: contrato estable de herramientas para que distintos runtimes consuman el motor.
3. **Runner Python + OpenCode**: orquestación determinista, traza auditable y redacción consultiva.

Esta frontera evita meter la estadística dentro del modelo de lenguaje. OpenCode redacta
la capa consultiva; las herramientas, la selección de modelo y la decisión operativa permanecen auditables.
Al apoyarse en OpenCode, la misma demo puede ejecutarse con modelos remotos `opencode-go/*` o con
modelos locales compatibles, sin cambiar el motor estadístico ni el contrato MCP.

## Trade-offs

- **Más arquitectura que un notebook**: compensa porque el objetivo es validar un flujo reutilizable,
  no solo un análisis exploratorio.
- **Datos sintéticos**: no prueban rendimiento real en una empresa, pero permiten validar contra
  verdad-terreno conocida y publicar el repo sin riesgo de confidencialidad.
- **DBSCAN con catálogo pequeño**: no se vende como algoritmo universal, sino como mecanismo claro
  para segmentar patrones y detectar outliers/cold-start en una demo controlada.
- **Sailor Moon como homenaje**: hace memorable el dataset, pero se mantiene separado de la seriedad
  estadística. Los datos son ficticios y el análisis manda.

## Resultado esperado

El proyecto debe poder leerse y ejecutarse como una referencia compacta de:

- modelado de demanda con backtesting y métricas trazables;
- arquitectura preparada para agentes con contrato MCP y tool-use portable;
- compatibilidad con OpenCode y runtimes/modelos intercambiables, incluidos modelos locales;
- comunicación operativa sobre artefactos auditables, no sobre una respuesta opaca del LLM.

El entregable final no es un forecast aislado. Es una recomendación de planificación respaldada por
métricas, artefactos y una traza de decisiones.
