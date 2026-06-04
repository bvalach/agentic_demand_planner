"""data_tools — list_skus, load_series, describe_series.

Capa 1: acceso al catálogo y las series sintéticas.
Contrato en docs/MCP_TOOLS.md §data_tools.
"""

from __future__ import annotations

import numpy as np

from ade.tools.store import RefStore


def list_skus(store: RefStore, params: dict) -> dict:
    """Lista el catálogo de SKUs con filtros opcionales."""
    df = store.load_parquet("sku_master")

    if params.get("line"):
        df = df[df["line"] == params["line"]]
    if params.get("category"):
        df = df[df["category"] == params["category"]]
    if params.get("archetype"):
        df = df[df["archetype"] == params["archetype"]]

    skus = df[["sku_id", "name", "line", "category", "archetype"]].to_dict("records")
    count = len(skus)

    parts = [f"{count} SKU(s)"]
    for k in ("line", "category", "archetype"):
        if params.get(k):
            parts.append(f"{k}={params[k]}")
    summary = ", ".join(parts)

    return {"skus": skus, "count": count, "summary": summary}


def load_series(store: RefStore, params: dict) -> dict:
    """Carga una serie temporal y la almacena como ref."""
    sku_id = params["sku_id"]
    run_id, created = store.ensure_run_id(params.get("run_id"))

    demand = store.load_parquet("demand_weekly")
    df = demand[demand["sku_id"] == sku_id].copy()

    if params.get("customer_id"):
        df = df[df["customer_id"] == params["customer_id"]]
    if params.get("warehouse_id"):
        df = df[df["warehouse_id"] == params["warehouse_id"]]
    if params.get("range"):
        r = params["range"]
        if r.get("from"):
            df = df[df["week_start"] >= r["from"]]
        if r.get("to"):
            df = df[df["week_start"] <= r["to"]]

    agg = params.get("agg", "sku")
    if agg == "sku":
        df = (df.groupby(["week_start", "iso_year", "iso_week"])["units"]
              .sum().reset_index())
    elif agg == "sku_customer":
        df = (df.groupby(["week_start", "iso_year", "iso_week", "customer_id"])
              ["units"].sum().reset_index())

    df = df.sort_values("week_start")

    if df.empty:
        err = {"error": {"code": "EMPTY", "message": f"No data for {sku_id}"},
               "run_id": run_id}
        store.trace(run_id, "data.load_series", params, err)
        return err

    key = sku_id
    if params.get("customer_id"):
        key += f"-{params['customer_id']}"
    ref = store.put(run_id, "series", key, df)

    n_obs = len(df)
    total = float(df["units"].sum())
    start = str(df["week_start"].min())[:10]
    end = str(df["week_start"].max())[:10]
    head = df.head(5)[["week_start", "units"]].to_dict("records")

    summary = (f"Loaded {n_obs} obs for {sku_id} "
               f"({start} to {end}), total {total:,.0f} units")

    result = {
        "series_ref": ref,
        "run_id": run_id,
        "n_obs": n_obs,
        "start": start,
        "end": end,
        "total_units": round(total, 2),
        "head": head,
        "summary": summary,
    }
    if created:
        result["run_id_created"] = True

    store.trace(run_id, "data.load_series", params, result)
    return result


def describe_series(store: RefStore, params: dict) -> dict:
    """Estadística descriptiva de una serie ya cargada."""
    ref = params["series_ref"]
    df = store.get(ref)

    if df is None:
        return {"error": {"code": "REF_NOT_FOUND",
                          "message": f"Ref not found or expired: {ref}"}}

    values = df["units"].values.astype(float)
    n = len(values)
    mean = float(np.mean(values))
    std = float(np.std(values, ddof=1)) if n > 1 else 0.0
    cv = std / mean if mean > 0 else 0.0
    pct_zeros = float((values == 0).mean())

    summary = (f"n={n}, mean={mean:.1f}, std={std:.1f}, cv={cv:.2f}, "
               f"zeros={pct_zeros:.0%}, range=[{values.min():.0f}, {values.max():.0f}]")

    result = {
        "mean": round(mean, 2),
        "std": round(std, 2),
        "cv": round(cv, 4),
        "pct_zeros": round(pct_zeros, 4),
        "min": round(float(values.min()), 2),
        "max": round(float(values.max()), 2),
        "n_obs": n,
        "summary": summary,
    }

    _, run_id, _ = RefStore.parse_ref(ref)
    store.trace(run_id, "data.describe_series", params, result)
    return result
