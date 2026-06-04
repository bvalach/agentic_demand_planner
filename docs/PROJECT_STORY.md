# Historia del proyecto

## Problema

Muchas demos de agentes parecen impresionantes, pero esconden una debilidad: el LLM hace demasiado.
Si el modelo de lenguaje calcula, predice y recomienda sin controles, el resultado es dificil de
auditar y dificil de llevar a un entorno de negocio.

En planificacion de demanda, eso es especialmente delicado. Una mala prediccion no es solo un error
tecnico: puede convertirse en roturas de stock, exceso de inventario, curacion iniciada demasiado
tarde o decisiones comerciales sin base.

## Tesis del proyecto

La utilidad del proyecto no esta en pedirle a un LLM que "haga forecast". Esta en disenar un
sistema transferible donde:

- las herramientas estadisticas son deterministas, testeables y auditables;
- el runner ejecuta una secuencia auditable de herramientas y deja preparada la frontera para tool-use interactivo;
- la recomendacion final traduce metricas a accion operativa;
- cada decision queda trazada en artefactos revisables.

## Decision tecnica

El repo separa tres responsabilidades:

1. **Engine Python**: datos sinteticos, features, clustering, forecasting, backtesting y metricas.
2. **Servidor MCP**: contrato estable de herramientas para que distintos runtimes consuman el motor.
3. **Runner Python + OpenCode**: orquestacion determinista, traza auditable y redaccion consultiva.

Esta frontera evita meter la estadistica dentro del modelo de lenguaje. OpenCode redacta
la capa consultiva; las herramientas, la seleccion de modelo y la decision operativa permanecen auditables.
Al apoyarse en OpenCode, la misma demo puede ejecutarse con modelos remotos `opencode-go/*` o con
modelos locales compatibles, sin cambiar el motor estadistico ni el contrato MCP.

## Trade-offs

- **Mas arquitectura que un notebook**: compensa porque el objetivo es validar un flujo reutilizable,
  no solo un analisis exploratorio.
- **Datos sinteticos**: no prueban rendimiento real en una empresa, pero permiten validar contra
  verdad-terreno conocida y publicar el repo sin riesgo de confidencialidad.
- **DBSCAN con catalogo pequeno**: no se vende como algoritmo universal, sino como mecanismo claro
  para segmentar patrones y detectar outliers/cold-start en una demo controlada.
- **Sailor Moon como homenaje**: hace memorable el dataset, pero se mantiene separado de la seriedad
  estadistica. Los datos son ficticios y el analisis manda.

## Resultado esperado

El proyecto debe poder leerse y ejecutarse como una referencia compacta de:

- modelado de demanda con backtesting y metricas trazables;
- arquitectura preparada para agentes con contrato MCP y tool-use portable;
- compatibilidad con OpenCode y runtimes/modelos intercambiables, incluidos modelos locales;
- comunicacion operativa sobre artefactos auditables, no sobre una respuesta opaca del LLM.

El entregable final no es un forecast aislado. Es una recomendacion de planificacion respaldada por
metricas, artefactos y una traza de decisiones.
