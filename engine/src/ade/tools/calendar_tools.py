"""calendar_tools — festivos, campañas, efectos_calendario.

Herramientas de calendario y campañas comerciales.
Datos 100% sintéticos — sin datos reales de festivos.
Contrato en docs/MCP_TOOLS.md §calendar_tools.
"""

from __future__ import annotations

from typing import Any

from ade.tools.store import RefStore


def festivos(store: RefStore, params: dict) -> dict:
    """Semanas con días hábiles reducidos en un rango.

    El dataset sintético modela reducciones de días hábiles en semanas
    clave (inicio de año, periodo primaveral, final de año).
    No contiene datos de festivos reales.
    """
    from_date = params.get("from", "2023-01-01")
    to_date = params.get("to", "2025-12-31")

    cal = store.load_parquet("calendar_weekly")
    mask = (cal["week_start"] >= from_date) & (cal["week_start"] <= to_date)
    cal_range = cal[mask]

    holidays = []
    for _, row in cal_range.iterrows():
        if row["n_working_days"] < 5 or row.get("is_bridge_week", False):
            iso_w = int(row["iso_week"])
            # Descripción genérica sin referencias culturales
            if iso_w == 1:
                name = "Start-of-year reduced days"
                htype = "seasonal"
            elif iso_w in (13, 14, 15):
                name = "Spring reduced days"
                htype = "seasonal"
            elif iso_w >= 52:
                name = "Year-end reduced days"
                htype = "seasonal"
            else:
                name = "Reduced working days"
                htype = "other"

            holidays.append({
                "date": str(row["week_start"])[:10],
                "name": name,
                "type": htype,
                "n_working_days": int(row["n_working_days"]),
            })

    summary = f"{len(holidays)} week(s) with reduced working days in range"
    return {"holidays": holidays, "count": len(holidays), "summary": summary}


def campaigns(store: RefStore, params: dict) -> dict:
    """Campañas comerciales activas en un rango de fechas."""
    from_date = params.get("from", "2023-01-01")
    to_date = params.get("to", "2025-12-31")

    camp = store.load_parquet("campaign_master")

    # Filtrar por categoría si se solicita
    if params.get("category"):
        camp = camp[camp["categories"].apply(
            lambda cats: params["category"] in str(cats)
        )]

    campaigns_out = []
    for _, row in camp.iterrows():
        # Convertir iso_weeks a description
        ws = int(row["week_start"])
        we = int(row["week_end"])
        cats = row["categories"]
        if isinstance(cats, str):
            cats = [c.strip() for c in cats.strip("[]").split(",")]
        elif not isinstance(cats, list):
            cats = list(cats)

        campaigns_out.append({
            "campaign_id": row["campaign_id"],
            "name": row["name"],
            "week_start": ws,
            "week_end": we,
            "uplift_factor": float(row["uplift_factor"]),
            "categories": cats,
        })

    summary = f"{len(campaigns_out)} campaign(s) found"
    return {"campaigns": campaigns_out, "count": len(campaigns_out),
            "summary": summary}


def efectos_calendario(store: RefStore, params: dict) -> dict:
    """Matriz de regresores de calendario por (semana, SKU).

    Genera Fourier terms, días hábiles, puentes y efectos de campaña.
    Devuelve un exog_ref para uso en forecasting.
    """
    run_id, created = store.ensure_run_id(params.get("run_id"))

    calendar = store.load_parquet("calendar_weekly")
    campaign = store.load_parquet("campaign_master")
    sku_master = store.load_parquet("sku_master")

    from_date = params.get("from")
    to_date = params.get("to")
    if from_date:
        calendar = calendar[calendar["week_start"] >= from_date]
    if to_date:
        calendar = calendar[calendar["week_start"] <= to_date]

    from ade.features.calendar import build_regressors

    n_harmonics = 3
    regressors = build_regressors(calendar, campaign, sku_master,
                                  n_harmonics=n_harmonics)

    ref = store.put(run_id, "exog", "calendar", regressors)

    columns = sorted(regressors.columns.tolist())
    n_rows = len(regressors)

    summary = f"Calendar regressors: {n_rows} rows × {len(columns)} columns"

    result = {
        "exog_ref": ref,
        "run_id": run_id,
        "columns": columns,
        "n_rows": n_rows,
        "summary": summary,
    }
    if created:
        result["run_id_created"] = True

    store.trace(run_id, "calendar.efectos_calendario", params, result)
    return result
