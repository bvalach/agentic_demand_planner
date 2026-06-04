"""Generador de datos sinteticos — Agentic Demand Planner.

Dataset 100% sintetico con verdad-terreno plantada. Catalogo ficticio con
referencias a Sailor Moon; no contiene datos reales ni informacion comercial.

Modelo multiplicativo por serie:
    units(t) = base_level * trend(t) * seasonal(t) * promo(t) * noise(t)

Arquetipo B (intermitente): modelo hurdle (Bernoulli * magnitud condicional).
Arquetipo D (cold-start): historico truncado desde launch_week.

Salida: data/synthetic/*.parquet + ground_truth.json
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from ade.data.schema import (
    CampaignMaster,
    CalendarWeekly,
    CustomerMaster,
    DemandWeekly,
    SKUMaster,
    SeriesGroundTruth,
    WarehouseMaster,
)

# ---------------------------------------------------------------------------
# Constantes
# ---------------------------------------------------------------------------

_SEED = 42
_N_WEEKS = 156  # ~3 anos
_START_DATE = date(2023, 1, 2)  # primer lunes ISO 2023

# ---------------------------------------------------------------------------
# Maestros
# ---------------------------------------------------------------------------

CAMPAIGNS = [
    CampaignMaster("CAMP-PLATA", "Festival de la Luna de Plata", 48, 52, 4.0,
                   ("jamon", "lomo", "cecina")),
    CampaignMaster("CAMP-LUNANUEVA", "Luna Nueva (Semana Santa)", 13, 15, 1.8,
                   ("lacon", "chorizo")),
    CampaignMaster("CAMP-VERANO", "Verano Sailor (BBQ)", 24, 35, 2.2,
                   ("chorizo", "salchichon", "morcilla")),
    CampaignMaster("CAMP-ECLIPSE", "Eclipse Lunar", 40, 41, 1.6,
                   ("jamon", "lomo", "chorizo", "salchichon", "lacon")),
]

CUSTOMERS = [
    CustomerMaster("CUST-MAKOTO", "Makoto Foods", "HORECA", "Asturias", 0.35),
    CustomerMaster("CUST-AMI", "Ami Retail", "retail", "Madrid", 0.12),
    CustomerMaster("CUST-USAGI", "Usagi Hipermercados", "retail", "Madrid", 0.45),
    CustomerMaster("CUST-MINAKO", "Minako Gourmet", "retail", "Levante", 0.20),
    CustomerMaster("CUST-NEGAVERSO", "Negaverso Distribucion", "mayorista", "Asturias", 0.50),
]

WAREHOUSES = [
    WarehouseMaster("WH-LUNA", "CD Reino de la Luna", "Asturias"),
    WarehouseMaster("WH-CRISTAL", "CD Tokio de Cristal", "Madrid"),
]

# 36 SKUs repartidos entre los 4 arquetipos.
# Formato: (sku_id, name, line, category, price, shelf_life_days, curing_weeks, archetype, launch_week)
_SKU_DEFS: list[tuple[str, str, str, str, float, int, int, str, Optional[str]]] = [
    # --- Arquetipo A: Estrella estable estacional (~14 SKUs) ---
    ("SKU-JAM-SATURN",   "Jamon Saturn",          "Crystal", "jamon",        18.90, 365, 40, "A", None),
    ("SKU-LOM-TUXEDO",   "Lomo Tuxedo",            "Crystal", "lomo",         16.50, 270, 24, "A", None),
    ("SKU-SAL-VENUS",    "Salchichon Venus",       "Scout",   "salchichon",    6.90, 120,  0, "A", None),
    ("SKU-LAC-JUPITER",  "Lacon Jupiter",          "Scout",   "lacon",        12.50, 180, 12, "A", None),
    ("SKU-JAM-SELENE",   "Jamon Selene",           "Crystal", "jamon",        22.00, 365, 48, "A", None),
    ("SKU-LOM-ENDYMION", "Lomo Endymion",          "Crystal", "lomo",         14.80, 240, 20, "A", None),
    ("SKU-SAL-ARTEMIS",  "Salchichon Artemis",     "Scout",   "salchichon",    7.20,  90,  0, "A", None),
    ("SKU-LAC-LUNA",     "Lacon Luna",             "Scout",   "lacon",        11.00, 150, 10, "A", None),
    ("SKU-JAM-SERENA",   "Jamon Serena",           "Scout",   "jamon",        15.50, 300, 32, "A", None),
    ("SKU-LOM-DARIEN",   "Lomo Darien",            "Scout",   "lomo",         12.00, 200, 16, "A", None),
    ("SKU-SAL-MOON",     "Salchichon Moon",        "Scout",   "salchichon",    5.90,  90,  0, "A", None),
    ("SKU-CEC-HARUKA",   "Cecina Haruka",          "Crystal", "cecina",       24.00, 365, 36, "A", None),
    ("SKU-LAC-REI",      "Lacon Rei",              "Scout",   "lacon",         9.80, 150,  8, "A", None),
    ("SKU-JAM-QUEEN",    "Jamon Queen Beryl",      "Crystal", "jamon",        28.00, 400, 52, "A", None),

    # --- Arquetipo B: Intermitente / nicho (~8 SKUs) ---
    ("SKU-MOR-MARS",     "Morcilla Mars",          "Mars",    "morcilla",      5.50,  60,  0, "B", None),
    ("SKU-SOB-NEPTUNE",  "Sobrasada Neptune",      "Mars",    "sobrasada",     8.90,  90,  0, "B", None),
    ("SKU-CEC-PLUTO",    "Cecina Pluto",           "Crystal", "cecina",       26.00, 365, 40, "B", None),
    ("SKU-MOR-URANUS",   "Morcilla Uranus",        "Mars",    "morcilla",      6.20,  60,  0, "B", None),
    ("SKU-SOB-MICHIRU",  "Sobrasada Michiru",      "Mars",    "sobrasada",     9.50,  90,  0, "B", None),
    ("SKU-CEC-SETSUNA",  "Cecina Setsuna",         "Crystal", "cecina",       30.00, 400, 48, "B", None),
    ("SKU-MOR-HOTARU",   "Morcilla Hotaru",        "Mars",    "morcilla",      4.80,  45,  0, "B", None),
    ("SKU-SOB-TOMOE",    "Sobrasada Tomoe",        "Mars",    "sobrasada",     7.80,  75,  0, "B", None),

    # --- Arquetipo C: Promo-driven (~8 SKUs) ---
    ("SKU-CHO-MERCURY",  "Chorizo Mercury",        "Mars",    "chorizo",       5.90,  90,  0, "C", None),
    ("SKU-CHO-CRYSTAL",  "Chorizo Crystal",        "Scout",   "chorizo",       4.50,  75,  0, "C", None),
    ("SKU-SAL-MARS",     "Salchichon Mars",        "Mars",    "salchichon",    7.50,  90,  0, "C", None),
    ("SKU-CHO-STAR",     "Chorizo Star Maker",     "Mars",    "chorizo",       6.20,  90,  0, "C", None),
    ("SKU-CHO-HEALER",   "Chorizo Star Healer",    "Mars",    "chorizo",       5.80,  75,  0, "C", None),
    ("SKU-SAL-FIGHTER",  "Salchichon Star Fighter","Mars",    "salchichon",    8.10,  90,  0, "C", None),
    ("SKU-CHO-FLOWER",   "Chorizo Flower",         "Scout",   "chorizo",       4.20,  60,  0, "C", None),
    ("SKU-SAL-TINKER",   "Salchichon Tinker",      "Scout",   "salchichon",    6.80,  75,  0, "C", None),

    # --- Arquetipo D: Cold-start / nuevo producto (~6 SKUs) ---
    ("SKU-FUE-CHIBIUSA", "Fuet Chibiusa",          "Scout",   "fuet",          3.90,  60,  0, "D", "2025-07-07"),
    ("SKU-FUE-RINI",     "Fuet Rini",              "Scout",   "fuet",          4.20,  60,  0, "D", "2025-09-01"),
    ("SKU-CHO-PALLAS",   "Chorizo Pallas",         "Mars",    "chorizo",       5.40,  75,  0, "D", "2025-10-06"),
    ("SKU-FUE-DIANA",    "Fuet Diana",             "Scout",   "fuet",          3.50,  45,  0, "D", "2025-11-03"),
    ("SKU-MOR-CERES",    "Morcilla Ceres",         "Mars",    "morcilla",      5.10,  45,  0, "D", "2025-08-04"),
    ("SKU-SOB-VESTA",    "Sobrasada Vesta",        "Mars",    "sobrasada",     7.20,  60,  0, "D", "2025-06-02"),
]


def _build_sku_master() -> list[SKUMaster]:
    return [
        SKUMaster(sku_id=d[0], name=d[1], line=d[2], category=d[3],
                  price_eur=d[4], shelf_life_days=d[5], curing_weeks=d[6],
                  archetype=d[7], launch_week=d[8])
        for d in _SKU_DEFS
    ]


# ---------------------------------------------------------------------------
# Generacion de series
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class _SeriesParams:
    """Parámetros generativos reales de un SKU."""

    base_level: float
    trend_slope: float
    seasonal_amplitude: float
    n_harmonics: int
    intermittency_p: float
    noise_scale: float
    promo_sensitive: bool
    seasonal_weights: tuple[float, ...]


def _monday_of_iso_week(iso_year: int, iso_week: int) -> date:
    """Devuelve el lunes de una semana ISO dada."""
    return date.fromisocalendar(iso_year, iso_week, 1)


def _generate_weeks(start: date, n: int) -> list[date]:
    return [start + timedelta(weeks=i) for i in range(n)]


def _fourier_terms(week_idx: np.ndarray, period: int, n_harmonics: int) -> np.ndarray:
    """Pares seno/coseno de periodo dado."""
    terms = []
    for k in range(1, n_harmonics + 1):
        angle = 2 * math.pi * k * week_idx / period
        terms.append(np.sin(angle))
        terms.append(np.cos(angle))
    return np.column_stack(terms) if terms else np.array([])


def _campaign_uplift(
    iso_week: int,
    category: str,
    campaigns: list[CampaignMaster],
) -> tuple[float, Optional[str]]:
    """Devuelve (uplift_factor, campaign_id) si hay campana activa."""
    for c in campaigns:
        if c.week_start <= iso_week <= c.week_end and category in c.categories:
            return c.uplift_factor, c.campaign_id
    return 1.0, None


def _sample_series_params(
    sku: SKUMaster,
    rng: np.random.Generator,
) -> _SeriesParams:
    """Muestrea una sola vez los parámetros reales de un SKU."""
    arch = sku.archetype
    if arch == "A":
        base_level = rng.uniform(40, 120)
        trend_slope = rng.uniform(-0.001, 0.002)
        seasonal_amplitude = rng.uniform(0.3, 0.6)
        n_harmonics = rng.integers(2, 4)
        intermittency_p = 1.0
        noise_scale = 0.12
        promo_sensitive = False
    elif arch == "B":
        base_level = rng.uniform(5, 25)
        trend_slope = rng.uniform(-0.001, 0.001)
        seasonal_amplitude = rng.uniform(0.1, 0.25)
        n_harmonics = 1
        intermittency_p = rng.uniform(0.3, 0.6)
        noise_scale = 0.20
        promo_sensitive = False
    elif arch == "C":
        base_level = rng.uniform(25, 70)
        trend_slope = rng.uniform(-0.0005, 0.001)
        seasonal_amplitude = rng.uniform(0.15, 0.3)
        n_harmonics = 2
        intermittency_p = 1.0
        noise_scale = 0.15
        promo_sensitive = True
    else:  # D: cold-start
        base_level = rng.uniform(10, 35)
        trend_slope = rng.uniform(0.002, 0.005)  # crecimiento inicial
        seasonal_amplitude = rng.uniform(0.1, 0.2)
        n_harmonics = 1
        intermittency_p = 1.0
        noise_scale = 0.18
        promo_sensitive = False

    weights = rng.uniform(0.5, 1.0, size=int(n_harmonics) * 2)
    weights = weights / weights.sum()

    return _SeriesParams(
        base_level=float(base_level),
        trend_slope=float(trend_slope),
        seasonal_amplitude=float(seasonal_amplitude),
        n_harmonics=int(n_harmonics),
        intermittency_p=float(intermittency_p),
        noise_scale=float(noise_scale),
        promo_sensitive=promo_sensitive,
        seasonal_weights=tuple(float(w) for w in weights),
    )


def _ground_truth_from_params(
    sku: SKUMaster,
    params: _SeriesParams,
) -> SeriesGroundTruth:
    """Construye ground truth desde los mismos parámetros usados al generar."""
    return SeriesGroundTruth(
        sku_id=sku.sku_id,
        archetype=sku.archetype,
        base_level=round(params.base_level, 4),
        trend_slope=round(params.trend_slope, 6),
        seasonal_amplitude=round(params.seasonal_amplitude, 4),
        seasonal_n_harmonics=params.n_harmonics,
        intermittency_p=round(params.intermittency_p, 4),
        noise_scale=round(params.noise_scale, 4),
        promo_sensitive=params.promo_sensitive,
        launch_week=sku.launch_week,
        seasonal_weights=tuple(round(w, 6) for w in params.seasonal_weights),
    )


def _generate_series(
    sku: SKUMaster,
    customer: CustomerMaster,
    warehouse: WarehouseMaster,
    weeks: list[date],
    campaigns: list[CampaignMaster],
    rng: np.random.Generator,
    params: _SeriesParams,
) -> list[DemandWeekly]:
    """Genera una serie semanal para un SKU/customer/warehouse."""

    # --- Determinar rango activo ---
    launch = date.fromisoformat(sku.launch_week) if sku.launch_week else weeks[0]

    rows: list[DemandWeekly] = []
    week_idx = np.arange(len(weeks), dtype=float)

    # Componente estacional (Fourier)
    fourier = _fourier_terms(week_idx, period=52, n_harmonics=params.n_harmonics)
    seasonal_component = np.ones(len(weeks))
    if fourier.ndim == 2:
        # Amplitud distribuida entre los armonicos
        weights = np.asarray(params.seasonal_weights, dtype=float)
        seasonal_component = 1.0 + params.seasonal_amplitude * (fourier @ weights)

    for i, w in enumerate(weeks):
        iso_year, iso_week, _ = w.isocalendar()

        # Cold-start: solo generar desde launch_week
        if w < launch:
            continue

        # Tendencia suave
        trend = 1.0 + params.trend_slope * i

        # Estacionalidad
        seasonal = seasonal_component[i]

        # Efecto de campana
        if params.promo_sensitive:
            uplift, camp_id = _campaign_uplift(iso_week, sku.category, campaigns)
        else:
            # Las campanas premium siempre afectan a Crystal
            if sku.line == "Crystal":
                uplift, camp_id = _campaign_uplift(iso_week, sku.category, campaigns)
            else:
                uplift, camp_id = 1.0, None

        # Ruido multiplicativo (LogNormal)
        sigma = params.noise_scale * (1.0 + customer.volatility)
        noise = rng.lognormal(mean=0.0, sigma=sigma)

        # Demanda base
        units = params.base_level * trend * seasonal * uplift * noise

        # Hurdle para intermitentes
        if params.intermittency_p < 1.0:
            if rng.random() > params.intermittency_p:
                units = 0.0

        units = max(0.0, round(units, 2))

        # Revenue
        promo_flag = 1 if uplift > 1.0 else 0
        effective_price = sku.price_eur * (0.85 if promo_flag else 1.0)
        revenue = round(units * effective_price, 2)

        rows.append(DemandWeekly(
            week_start=w.isoformat(),
            iso_year=iso_year,
            iso_week=iso_week,
            sku_id=sku.sku_id,
            customer_id=customer.customer_id,
            warehouse_id=warehouse.warehouse_id,
            units=units,
            revenue_eur=revenue,
            promo_flag=promo_flag,
            campaign_id=camp_id,
        ))

    return rows


# ---------------------------------------------------------------------------
# Calendario
# ---------------------------------------------------------------------------

def _generate_calendar(
    weeks: list[date],
    campaigns: list[CampaignMaster],
) -> list[CalendarWeekly]:
    """Genera calendar_weekly con campanas y festivos basicos."""
    rows = []
    for w in weeks:
        iso_year, iso_week, _ = w.isocalendar()

        # Festivos simples (Navidad, Reyes, etc.) → reducen dias habiles
        n_working = 5
        bridge = False
        if iso_week == 1:
            n_working = 4  # Reyes
        elif iso_week == 52 or iso_week == 53:
            n_working = 3  # Navidad + Santos Inocentes
            bridge = True
        elif iso_week in (13, 14, 15):
            n_working = 4  # Semana Santa variable

        # Campana activa
        active_campaign = None
        for c in campaigns:
            if c.week_start <= iso_week <= c.week_end:
                active_campaign = c.campaign_id
                break

        rows.append(CalendarWeekly(
            week_start=w.isoformat(),
            iso_year=iso_year,
            iso_week=iso_week,
            n_working_days=n_working,
            is_bridge_week=bridge,
            active_campaign_id=active_campaign,
        ))
    return rows


# ---------------------------------------------------------------------------
# Generacion principal
# ---------------------------------------------------------------------------

def generate(output_dir: str | Path, seed: int = _SEED) -> dict:
    """Genera el dataset sintetico completo.

    Returns dict with paths to generated files.
    """
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    weeks = _generate_weeks(_START_DATE, _N_WEEKS)
    skus = _build_sku_master()

    all_demand: list[DemandWeekly] = []
    all_gt: list[SeriesGroundTruth] = []

    # Generar series: cada SKU x customer (sampleo de warehouse)
    for sku in skus:
        params = _sample_series_params(sku, rng)
        all_gt.append(_ground_truth_from_params(sku, params))

        for cust in CUSTOMERS:
            # Asignar warehouse segun region del cliente
            wh = (WAREHOUSES[0] if cust.region == "Asturias"
                  else WAREHOUSES[1] if cust.region == "Madrid"
                  else rng.choice(WAREHOUSES))
            series_rows = _generate_series(
                sku, cust, wh, weeks, CAMPAIGNS, rng, params,
            )
            all_demand.extend(series_rows)

    # --- Guardar parquets ---
    # Demand weekly
    demand_df = pd.DataFrame([d.__dict__ for d in all_demand])
    demand_path = output / "demand_weekly.parquet"
    demand_df.to_parquet(demand_path, index=False)

    # Maestros
    sku_df = pd.DataFrame([s.__dict__ for s in skus])
    sku_df.to_parquet(output / "sku_master.parquet", index=False)

    cust_df = pd.DataFrame([c.__dict__ for c in CUSTOMERS])
    cust_df.to_parquet(output / "customer_master.parquet", index=False)

    wh_df = pd.DataFrame([w.__dict__ for w in WAREHOUSES])
    wh_df.to_parquet(output / "warehouse_master.parquet", index=False)

    camp_df = pd.DataFrame([c.__dict__ for c in CAMPAIGNS])
    camp_df.to_parquet(output / "campaign_master.parquet", index=False)

    # Calendario
    cal_rows = _generate_calendar(weeks, CAMPAIGNS)
    cal_df = pd.DataFrame([c.__dict__ for c in cal_rows])
    cal_df.to_parquet(output / "calendar_weekly.parquet", index=False)

    # Ground truth
    gt_df = pd.DataFrame([g.__dict__ for g in all_gt])
    gt_path = output / "ground_truth.json"
    gt_df.to_json(gt_path, orient="records", indent=2)

    return {
        "demand_weekly": str(demand_path),
        "sku_master": str(output / "sku_master.parquet"),
        "customer_master": str(output / "customer_master.parquet"),
        "warehouse_master": str(output / "warehouse_master.parquet"),
        "campaign_master": str(output / "campaign_master.parquet"),
        "calendar_weekly": str(output / "calendar_weekly.parquet"),
        "ground_truth": str(gt_path),
        "n_rows_demand": len(all_demand),
        "n_skus": len(skus),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Genera datos sinteticos Sailor Moon")
    parser.add_argument("--output", default="data/synthetic",
                        help="Directorio de salida")
    parser.add_argument("--seed", type=int, default=_SEED,
                        help="Semilla aleatoria (reproducibilidad)")
    args = parser.parse_args()

    result = generate(args.output, seed=args.seed)
    print(f"Generados {result['n_rows_demand']:,} registros para {result['n_skus']} SKUs")
    for key, val in result.items():
        if key.startswith("n_"):
            continue
        print(f"  {key}: {val}")


if __name__ == "__main__":
    main()
