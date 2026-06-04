# Pipeline ML — *cluster-then-forecast*

El motor estadístico es **determinista y testeable sin LLM**. El agente lo orquesta vía MCP, pero
todo lo de aquí debe poder ejecutarse y validarse con `pytest`. Granularidad: **semanal**, periodo
estacional anual **s ≈ 52**.

## 0. Resumen del flujo

```
features de serie  →  DBSCAN (cluster)  →  selección de modelo por cluster/serie
                                            ├─ ETS/Holt-Winters  (estacionales regulares simples)
                                            ├─ SARIMAX-Fourier   (estacionales + exógenas)
                                            └─ LightGBM global   (intermitentes / cold-start / promo)
                                          →  backtest temporal  →  forecast + intervalos
```

La hipótesis de diseño: SKUs con comportamiento parecido comparten el mejor enfoque de modelado.
Clusterizamos primero para (a) elegir familia de modelo por cluster y (b) habilitar *cross-learning*
en el modelo global. Ver arquetipos en [DATA_MODEL.md](DATA_MODEL.md) §4.

## 1. Features de serie temporal (capa 2)

Vector por SKU (agregado a nivel SKU sobre todos los clientes, salvo que se pida desagregado):

| Feature | Definición | Para qué |
|---------|-----------|----------|
| `seasonal_strength` | `1 − Var(resid)/Var(resid+seasonal)` (STL) | separa estacionales (arq. A) |
| `trend_strength` | análogo con la componente tendencia | crecimiento/declive |
| `cv` | `std/mean` | volatilidad relativa |
| `pct_zeros` | fracción de semanas con 0 unidades | aísla intermitentes (arq. B) |
| `entropy` | entropía espectral normalizada | regularidad vs. ruido |
| `hist_len` | nº de semanas con histórico | detecta cold-start (arq. D) |
| `acf1` | autocorrelación lag-1 | persistencia |

Estandarización (`StandardScaler`) **obligatoria** antes de DBSCAN: las features están en escalas
muy distintas y DBSCAN usa distancia euclídea.

## 2. Clustering — DBSCAN (capa 3)

**Por qué DBSCAN y no k-means:** (a) no exige fijar `k` a priori; (b) **detecta outliers** de
forma nativa (label `-1`), y los outliers aquí son señal de negocio (SKUs raros / cold-start que
merecen tratamiento dedicado); (c) encuentra clusters de forma arbitraria, no solo esféricos.

- **Input:** `features_ref` estandarizado.
- **Hiperparámetros:** `eps` (radio) y `min_samples` (default 3). `eps` se calibra con el método
  del *k-distance graph* (codo de la distancia al k-ésimo vecino).
- **Output:** `labels` por SKU, `n_clusters`, `outliers`, y un **perfil por cluster** (medias de
  features) que el agente usa para razonar qué familia de modelo asignar.
- **Estabilidad:** además del label DBSCAN se calcula un bootstrap de features. Cada SKU recibe el
  porcentaje de remuestreos en que conserva una vecindad de cluster equivalente; los clusters se
  marcan como `stable` o `exploratory`. Con catálogos pequeños, esto evita presentar una separación
  frágil como si fuese definitiva.

**Resultado esperado en la verdad-terreno:** clusters densos para estacionales A, intermitentes B
y promo-driven C, más señal separada para cold-start D (outliers o cluster propio). Esto es
comprobable contra `ground_truth.json`.

## 3. Forecasting (capa 3)

### 3.1 ETS / Holt-Winters — estacionales regulares simples (arq. A)

ETS aditivo con periodo 52 se incluye como candidato clásico y parsimonioso cuando la señal anual
es fuerte y hay al menos dos ciclos completos. En esas series, el modelo aprende nivel + patrón
semanal anual con pocos supuestos y puede batir al naïve estacional sin introducir exógenas ni
árboles.

### 3.2 SARIMAX con regresores de Fourier — estacionales regulares con exógenas (arq. A/C)

> **Decisión crítica (ADR-3):** con datos semanales, el SARIMA estacional nativo de periodo 52
> `(P,D,Q)₅₂` es numéricamente inestable y caro (estima ~52 lags estacionales). La forma correcta
> es modelar la estacionalidad anual con **términos de Fourier** como exógenas, y dejar a SARIMAX
> solo la dinámica de corto plazo.

- **Estacionalidad anual:** `K` pares seno/coseno de periodo 52 (`K=2..3`) añadidos a `exog`.
- **Dinámica corta:** orden no estacional `(p,d,q)`, típicamente bajo `(1,1,1)`.
- **Exógenas adicionales:** matriz de calendario (`calendar.efectos_calendario`) — festivos, días
  hábiles, puentes, flags de campaña.
- **Salida:** predicción puntual + intervalos (de la covarianza del modelo).
- **Selección de `(p,d,q)` y `K`:** por AIC en validación o grid pequeño.

### 3.3 LightGBM global — intermitentes / promo / cold-start (arq. B, C, D)

**Un único modelo multi-serie** (no uno por SKU) para habilitar *cross-learning*: SKUs con poco
histórico (cold-start) aprenden de SKUs similares del mismo cluster.

- **Features de entrada:**
  - *Lags*: `lag_1, lag_2, lag_4, lag_52`.
  - *Rolling*: medias/desv. móviles a 4, 13 semanas.
  - *Calendario*: festivos, días hábiles, puente, flags de campaña, `uplift_factor`.
  - *Identidad*: `cluster_id` (one-hot o categórica nativa LGBM), `line`, `category`, `price_eur`.
  - *Fecha*: `iso_week`, `month`, posición en el año (sin/cos).
- **Intermitencia (arq. B):** la implementación actual usa objetivo Tweedie
  (`objective="tweedie"`) como alternativa simple y robusta para ceros y demanda positiva.
- **Multi-horizonte:** estrategia recursiva: predecir 1 paso, realimentar ese forecast como lag y
  avanzar al siguiente horizonte. El backtest debe simular este proceso, no usar valores reales del
  tramo de test para construir lags.
- **Intervalos:** cuantiles (`objective="quantile"`, alpha 0.1 / 0.9) en modelos paralelos.

### 3.4 Selección de modelo (`models/selection.py`)

Por cluster o por serie, se comparan candidatos por **backtest** y gana el de menor **MASE**:

```
para cada serie/cluster:
    candidatos = [ets, sarimax_fourier, lgbm]     # filtrados por pista de seasonality
    splits = cortes temporales comunes
    para cada modelo: mase = backtest(modelo, splits=splits)
    winner = argmin(mase)  con desempate por estabilidad entre folds
```

La comparación usa exactamente los mismos cortes temporales, horizonte y ventana de entrenamiento
para todos los candidatos elegibles. Si un candidato no puede entrenar en algún fold (por ejemplo
ETS con menos de dos ciclos estacionales), queda marcado como `not_eligible` y no gana por haber sido
evaluado sobre un subconjunto más cómodo.

Cuando SARIMAX se ajusta finalmente con exógenas de calendario/campañas, el backtest de selección
usa esa misma matriz `exog_ref`; así no se compara un SARIMAX empobrecido contra LightGBM con más
información.

El agente puede *override* la selección si su razonamiento lo justifica (p. ej. preferir SARIMAX por
interpretabilidad si la diferencia de MASE es marginal) — pero la recomendación por defecto es
puramente métrica.

Todo override debe quedar registrado en `decision_trace.json` con ranking métrico, decisión final,
motivo y riesgo asumido. Si no hay override, la traza debe dejar claro que ganó el ranking por MASE.

## 4. Backtesting y métricas

- **Esquema:** validación temporal *expanding window* (o *rolling*), **nunca** shuffle aleatorio.
  Default: 4 folds, horizonte 13 semanas (un trimestre).
- **Métrica principal: MASE** (Mean Absolute Scaled Error). Escala el error sobre el del **naïve
  estacional** (predecir = valor de hace 52 semanas). **MASE < 1 ⇒ el modelo mejora al naïve.** Es
  robusta a ceros (clave para intermitentes) y comparable entre series de distinta escala.
- El artefacto registra el denominador real de MASE: `mase_scale` (`seasonal_naive_52` o `naive_1`),
  `scale_value` y `scale_warning` cuando el histórico es corto, intermitente o casi plano.
- **Secundarias:** sMAPE (interpretable %, robusta a escala), bias/ME (¿sobre o infra-predice?),
  RMSE. MAPE se reporta pero se desaconseja para series con ceros (explota).
- **Cobertura de intervalos:** % de actuals dentro de `[lo, hi]` (objetivo ≈ nivel nominal, p. ej. 80%).
- **Calibración de intervalos:** los residuos por fold se conservan y se calcula un half-width
  conformal simple (`absolute_residual_conformal`) para aproximar cobertura empírica del 80%. En los
  artefactos del runner se preservan `lo_raw/hi_raw` y se escriben `lo/hi` calibrados.

## 5. Validación contra la verdad-terreno

Como el dataset es sintético con parámetros conocidos (`ground_truth.json`), añadimos tests que el
forecasting real no permite:

- DBSCAN recupera la partición por arquetipo (ARI / pureza vs. etiquetas plantadas).
- El modelo ganador por arquetipo coincide con el esperado (A→ETS/SARIMAX, B/C/D→LGBM) en la mayoría de series.
- El forecast recupera la estacionalidad plantada (error de fase/amplitud acotado).

Esto convierte el proyecto en un **banco de pruebas auditable**, no en una caja negra: los cambios
de modelo, runtime o proveedor se pueden contrastar contra una señal conocida.

## 6. Reproducibilidad

- Semilla global fija en el generador y en los modelos.
- Hiperparámetros y semilla registrados en `metrics.json` y `ground_truth.json`.
- Artefactos versionados por `run_id` (ver [DATA_MODEL.md](DATA_MODEL.md) §5).
- Selección de modelo y decisiones del agente registradas en `decision_trace.json`.
