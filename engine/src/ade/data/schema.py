"""Esquema canonico de datos — Agentic Demand Planner.

Todas las tablas del dataset sintetico. DATA_MODEL.md §1.
Datos 100% sinteticos; catalogo ficticio con referencias a Sailor Moon.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


# ---------------------------------------------------------------------------
# Maestros
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SKUMaster:
    sku_id: str
    name: str
    line: str          # Crystal | Scout | Mars
    category: str      # jamon | lomo | chorizo | salchichon | lacon | morcilla | cecina | sobrasada | fuet
    price_eur: float
    shelf_life_days: int
    curing_weeks: int
    archetype: str     # A | B | C | D
    launch_week: Optional[str] = None  # ISO date, solo para cold-start (arq. D)


@dataclass(frozen=True)
class CustomerMaster:
    customer_id: str
    name: str
    channel: str       # HORECA | retail | mayorista
    region: str
    volatility: float  # 0.1 estable ... 0.5 erratico


@dataclass(frozen=True)
class WarehouseMaster:
    warehouse_id: str
    name: str
    region: str


@dataclass(frozen=True)
class CampaignMaster:
    campaign_id: str
    name: str
    week_start: int    # ISO week
    week_end: int      # ISO week
    uplift_factor: float
    categories: tuple[str, ...] = field(default_factory=tuple)


# ---------------------------------------------------------------------------
# Tabla de hechos
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DemandWeekly:
    week_start: str    # ISO date (lunes)
    iso_year: int
    iso_week: int
    sku_id: str
    customer_id: str
    warehouse_id: str
    units: float
    revenue_eur: float
    promo_flag: int    # 0 | 1
    campaign_id: Optional[str] = None


# ---------------------------------------------------------------------------
# Calendario
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CalendarWeekly:
    week_start: str    # ISO date (lunes)
    iso_year: int
    iso_week: int
    n_working_days: int
    is_bridge_week: bool
    active_campaign_id: Optional[str] = None


# ---------------------------------------------------------------------------
# Verdad-terreno (ground truth) para auditoria
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SeriesGroundTruth:
    sku_id: str
    archetype: str
    base_level: float
    trend_slope: float
    seasonal_amplitude: float
    seasonal_n_harmonics: int
    intermittency_p: float       # Prob. de venta no nula (1.0 salvo arq. B)
    noise_scale: float           # Escala del ruido multiplicativo
    promo_sensitive: bool
    launch_week: Optional[str] = None
    seasonal_weights: tuple[float, ...] = field(default_factory=tuple)
