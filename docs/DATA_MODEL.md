# Modelo de datos — Agentic Demand Planner

Datos **100% sintéticos**, generados por nosotros con **verdad-terreno plantada**: conocemos la
señal de cada serie, lo que permite validar que el pipeline la recupera. El dataset ficticio es
un homenaje con referencias a *Sailor Moon*; no contiene datos reales, datos de clientes ni
información comercial de ninguna empresa. La estética vive en nombres y guiños narrativos; la
estadística sigue siendo 100% seria.

Granularidad fijada: **semanal · 3 años (≈156 semanas) · 36 SKUs** sobre 5 clientes y 2 almacenes.

## 1. Esquema canónico

### Tabla de hechos — `demand_weekly`

Una fila por semana × SKU × cliente × almacén.

| Campo | Tipo | Descripción |
|-------|------|-------------|
| `week_start` | date | Lunes ISO de la semana. |
| `iso_year` | int | Año ISO. |
| `iso_week` | int | Semana ISO (1-53). |
| `sku_id` | str | FK → `sku_master`. |
| `customer_id` | str | FK → `customer_master`. |
| `warehouse_id` | str | FK → `warehouse_master`. |
| `units` | float | Unidades vendidas (verdad-terreno + ruido). |
| `revenue_eur` | float | `units × price_eur` con descuento promo aplicado. |
| `promo_flag` | int | 1 si hay promo activa esa semana. |
| `campaign_id` | str \| null | FK → `campaign_master` si aplica. |

### Maestro de SKU — `sku_master`

| Campo | Tipo | Descripción |
|-------|------|-------------|
| `sku_id` | str | Identificador (p. ej. `SKU-JAM-SATURN`). |
| `name` | str | Nombre comercial (temático). |
| `line` | str | Línea: `Crystal` (premium) · `Scout` (estándar) · `Mars` (picante). |
| `category` | str | jamón · lomo · chorizo · salchichón · lacón · morcilla · cecina · sobrasada · fuet. |
| `price_eur` | float | Precio unitario base. |
| `shelf_life_days` | int | Vida útil. |
| `curing_weeks` | int | Semanas de curación (0 si fresco / cocido). |
| `archetype` | str | `A` · `B` · `C` · `D` (ver §4). |
| `launch_week` | date \| null | Para cold-start (arquetipo D). |

### Maestro de clientes — `customer_master`

| Campo | Tipo | Descripción |
|-------|------|-------------|
| `customer_id` | str | Identificador. |
| `name` | str | Nombre (temático). |
| `channel` | str | `HORECA` · `retail` · `mayorista`. |
| `region` | str | Asturias · Madrid · Levante… |
| `volatility` | float | Multiplicador de ruido del cliente (0.1 estable … 0.5 errático). |

### Maestro de almacenes — `warehouse_master`

| Campo | Tipo | Descripción |
|-------|------|-------------|
| `warehouse_id` | str | Identificador. |
| `name` | str | Nombre (temático). |
| `region` | str | Región servida. |

### Calendario / campañas — `calendar_weekly`, `campaign_master`

`calendar_weekly`: una fila por semana con festivos, nº de días hábiles, flag de puente, y
`campaign_id` activa. `campaign_master`: `campaign_id`, `name`, `week_start`, `week_end`,
`uplift_factor`, `categories_affected[]`. Detalle de efectos calendario en
[ML_PIPELINE.md](ML_PIPELINE.md) y [MCP_TOOLS.md](MCP_TOOLS.md).

## 2. Maestro Sailor Moon (catálogo propuesto)

### SKUs (~40; muestra representativa)

| `sku_id` | name | line | category | archetype | nota |
|----------|------|------|----------|-----------|------|
| `SKU-JAM-SATURN` | Jamón Saturn | Crystal | jamón | A | curación larga (40 sem), pico Navidad |
| `SKU-LOM-TUXEDO` | Lomo Tuxedo | Crystal | lomo | A | premium estable estacional |
| `SKU-SAL-VENUS` | Salchichón Venus | Scout | salchichón | A | estándar estacional |
| `SKU-LAC-JUPITER` | Lacón Júpiter | Scout | lacón | A | estacional Semana Santa |
| `SKU-CHO-MERCURY` | Chorizo Mercury | Mars | chorizo | C | picante, promo-driven verano |
| `SKU-CHO-CRYSTAL` | Chorizo Crystal | Scout | chorizo | C | BBQ verano, picos por campaña |
| `SKU-MOR-MARS` | Morcilla Mars | Mars | morcilla | B | nicho intermitente |
| `SKU-SOB-NEPTUNE` | Sobrasada Neptune | Mars | sobrasada | B | nicho intermitente |
| `SKU-CEC-PLUTO` | Cecina Pluto | Crystal | cecina | B | premium nicho |
| `SKU-FUE-CHIBIUSA` | Fuet Chibiusa | Scout | fuet | D | lanzamiento reciente (cold-start) |

> El resto hasta ~40 se generan como variantes (formatos, gramajes) repartidas entre los cuatro
> arquetipos para dar densidad a los clusters de DBSCAN.

### Clientes

| `customer_id` | name | channel | volatility | rol en la demo |
|---------------|------|---------|-----------|----------------|
| `CUST-MAKOTO` | Makoto Foods | HORECA | 0.35 | picos de fin de semana / eventos |
| `CUST-AMI` | Ami Retail | retail | 0.12 | demanda estable y predecible |
| `CUST-USAGI` | Usagi Hipermercados | retail | 0.45 | grande y errático |
| `CUST-MINAKO` | Minako Gourmet | retail | 0.20 | premium, sensible a campañas |
| `CUST-NEGAVERSO` | Negaverso Distribución | mayorista | 0.50 | difícil: pedidos a saltos |

### Almacenes

| `warehouse_id` | name | region |
|----------------|------|--------|
| `WH-LUNA` | CD Reino de la Luna | Asturias |
| `WH-CRISTAL` | CD Tokio de Cristal | Madrid |

### Campañas

| `campaign_id` | name | ventana | uplift | categorías |
|---------------|------|---------|--------|------------|
| `CAMP-PLATA` | Festival de la Luna de Plata | sem 48-52 | ×4.0 | jamón, lomo, cecina (premium) |
| `CAMP-LUNANUEVA` | Luna Nueva (Semana Santa) | sem 13-15 | ×1.8 | lacón, chorizo |
| `CAMP-VERANO` | Verano Sailor (BBQ) | sem 24-35 | ×2.2 | chorizo, picante |
| `CAMP-ECLIPSE` | Eclipse Lunar | puntual (1-2 sem) | ×1.6 | variable (promo táctica) |

## 3. Modelo generativo (verdad-terreno)

Cada serie semanal se compone de forma multiplicativa:

```
units(t) = base_level
         × trend(t)              # crecimiento/declive suave (lineal o logístico)
         × seasonal_annual(t)    # armónicos de Fourier, periodo 52
         × calendar_effect(t)    # festivos, días hábiles, puentes
         × promo(t)              # uplift de campaña si activa
         × noise(t)              # ruido multiplicativo ~ LogNormal, escalado por volatility
```

Para series **intermitentes** (arquetipo B) se aplica además un modelo *hurdle*:
`units(t) = mask(t) × size(t)`, con `mask(t) ~ Bernoulli(p)` (probabilidad de venta no nula) y
`size(t)` la magnitud condicional. Esto planta los ceros que DBSCAN debe detectar como un cluster
propio.

Parámetros (`base_level`, fuerza estacional, armónicos, pesos Fourier y `p` de intermitencia) se
muestrean **una sola vez por SKU** y se guardan en `data/synthetic/ground_truth.json` desde esos
mismos parámetros. El manifiesto no se regenera con una segunda simulación, porque entonces dejaría
de ser verdad-terreno auditable.

## 4. Los cuatro arquetipos de serie

Diseñados a propósito para que el pipeline tenga algo que descubrir y para tener un *banco de
pruebas honesto* (sabemos qué cluster debería salir y qué modelo debería ganar).

| Arq. | Nombre | Característica | DBSCAN debería… | Modelo esperado ganador |
|------|--------|----------------|-----------------|-------------------------|
| **A** | Estrella estable estacional | Estacionalidad anual fuerte y regular (Navidad) | agrupar en un cluster denso | **SARIMAX-Fourier** |
| **B** | Intermitente / nicho | Muchos ceros, baja frecuencia | aislar en cluster propio (alto % ceros) | **LightGBM** (hurdle) |
| **C** | Promo-driven | Picos asociados a campañas de calendario | cluster con alta varianza event-driven | **LightGBM** con exógenas calendario |
| **D** | Nuevo producto (cold-start) | Histórico corto, sin ciclo completo | quedar como outlier o cluster propio | **LightGBM global** (cross-learning) |

> Los **outliers de DBSCAN** (label `-1`) o clusters pequeños de histórico corto no son basura:
> son señal. Marcan SKUs que merecen modelo dedicado o tratamiento cold-start. El agente debe
> razonar sobre ellos explícitamente.

## 5. Artefactos de salida

El pipeline escribe en `data/synthetic/` y en un directorio de run (`artifacts/<run_id>/`):

| Artefacto | Formato | Contenido |
|-----------|---------|-----------|
| `demand_weekly.parquet` | parquet | tabla de hechos completa |
| `*_master.parquet` | parquet | maestros (sku/customer/warehouse/campaign) |
| `ground_truth.json` | json | parámetros generativos por serie (auditoría) |
| `clusters.json` | json | asignación SKU→cluster + features |
| `forecast.parquet` | parquet | predicción + intervalos por serie y horizonte |
| `metrics.json` | json | MASE/sMAPE/MAPE/bias por serie y modelo |
| `decision_trace.json` | json | tool calls, inputs resumidos, outputs clave, modelo elegido, métricas y overrides justificados |
| `recommendation.md` | markdown | narrativa de negocio generada por el agente |

El **dashboard** (Streamlit) y el **agente** consumen estos artefactos; ninguno recalcula.
