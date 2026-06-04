"""Clustering DBSCAN por SKU — Agentic Demand Planner (capa 3a).

DBSCAN con calibracion de eps via k-distance. Detecta outliers nativamente
(label -1), que en nuestro contexto son seal (cold-start / SKUs raros).

Resultado esperado contra verdad-terreno:
    clusters densos + senal separada para D (outliers o cluster propio).

ML_PIPELINE.md §2, ROADMAP Hito 2.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from ade.features.ts_features import FEATURE_COLS


# ---------------------------------------------------------------------------
# Calibracion de eps
# ---------------------------------------------------------------------------

def compute_k_distance(X: np.ndarray, k: int = 3) -> np.ndarray:
    """Distancia al k-esimo vecino mas cercano, ordenada ascendentemente.

    Usado para visualizar el codo y calibrar eps de DBSCAN.
    """
    nn = NearestNeighbors(n_neighbors=k + 1)  # +1 porque el primero es el propio punto
    nn.fit(X)
    distances, _ = nn.kneighbors(X)
    # distances[:, -1] = distancia al k-esimo vecino (el mas lejano de los k)
    k_dists = np.sort(distances[:, -1])
    return k_dists


def calibrate_eps(X: np.ndarray, k: int = 3) -> float:
    """Calibra eps para DBSCAN usando el codo de la curva k-distance.

    Metodo: punto de maxima curvatura (segundas diferencias).
    """
    k_dists = compute_k_distance(X, k)
    if len(k_dists) < 3:
        return float(np.median(k_dists))

    # Segundas diferencias → indice del codo
    d1 = np.diff(k_dists)
    d2 = np.diff(d1)
    knee_idx = int(np.argmax(d2)) + 1  # offset por diff
    return float(k_dists[knee_idx])


# ---------------------------------------------------------------------------
# Baseline por reglas (para comparar contra DBSCAN)
# ---------------------------------------------------------------------------

def rule_based_classify(features: pd.DataFrame) -> np.ndarray:
    """Clasificacion simple por reglas como baseline.

    Criterios:
        - pct_zeros > 0.15 → B (intermitente)
        - hist_len < 100   → D (cold-start)
        - seasonal_strength > mediana y cv < mediana → A (estacional)
        - resto             → C (promo-driven / mixto)

    Returns:
        Array de etiquetas: 'A', 'B', 'C', 'D' por SKU.
    """
    labels = []
    med_ss = features["seasonal_strength"].median()
    med_cv = features["cv"].median()

    for _, row in features.iterrows():
        if row["pct_zeros"] > 0.15:
            labels.append("B")
        elif row["hist_len"] < 100:
            labels.append("D")
        elif row["seasonal_strength"] > med_ss and row["cv"] < med_cv:
            labels.append("A")
        else:
            labels.append("C")

    return np.array(labels)


# ---------------------------------------------------------------------------
# DBSCAN
# ---------------------------------------------------------------------------

def cluster_skus(
    features: pd.DataFrame,
    eps: float | None = None,
    min_samples: int = 3,
) -> dict:
    """Ejecuta DBSCAN sobre el vector de features por SKU.

    Args:
        features: DataFrame con sku_id + FEATURE_COLS.
        eps: radio DBSCAN. Si None, se calibra via k-distance.
        min_samples: minimo de puntos para formar un cluster.

    Returns:
        dict con:
            labels: np.ndarray de etiquetas (-1 = outlier)
            eps: eps usado (calibrado o proporcionado)
            n_clusters: numero de clusters (sin outliers)
            outlier_skus: lista de sku_ids outliers
            profile: DataFrame con features medias por cluster
            scaler: StandardScaler ajustado
    """
    X = features[FEATURE_COLS].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    if eps is None:
        eps = calibrate_eps(X_scaled, k=min_samples)

    db = DBSCAN(eps=eps, min_samples=min_samples)
    labels = db.fit_predict(X_scaled)

    n_clusters = len(set(labels) - {-1})
    outlier_mask = labels == -1

    # Perfil por cluster (medias de features sin escalar)
    feat_copy = features.copy()
    feat_copy["cluster"] = labels
    profile = feat_copy.groupby("cluster")[FEATURE_COLS].mean()

    return {
        "labels": labels,
        "eps": eps,
        "min_samples": min_samples,
        "n_clusters": n_clusters,
        "outlier_skus": list(features.loc[outlier_mask, "sku_id"]),
        "profile": profile,
        "scaler": scaler,
    }


def _peer_jaccard(labels_a: np.ndarray, labels_b: np.ndarray, idx: int) -> float:
    peers_a = set(np.where(labels_a == labels_a[idx])[0])
    peers_b = set(np.where(labels_b == labels_b[idx])[0])
    union = peers_a | peers_b
    if not union:
        return 1.0
    return len(peers_a & peers_b) / len(union)


def cluster_stability(
    features: pd.DataFrame,
    labels: np.ndarray,
    eps: float,
    min_samples: int = 3,
    n_bootstrap: int = 30,
    random_state: int = 42,
    stable_threshold: float = 0.75,
) -> dict:
    """Estima estabilidad de DBSCAN mediante bootstrap de columnas de features.

    Para evitar comparar etiquetas numericas que pueden permutarse, cada SKU
    se considera conservado si mantiene una vecindad de cluster parecida
    (Jaccard >= 0.8) bajo el remuestreo de features.
    """
    sku_ids = [str(sku_id) for sku_id in features["sku_id"].values]
    labels = np.asarray(labels)
    if n_bootstrap <= 0 or len(features) == 0:
        return {
            "method": "feature_bootstrap_jaccard",
            "n_bootstrap": 0,
            "sku_stability": {sku_id: None for sku_id in sku_ids},
            "cluster_stability": [],
            "summary": "estabilidad no calculada",
        }

    rng = np.random.default_rng(random_state)
    X = features[FEATURE_COLS].astype(float).values
    retained = np.zeros(len(features), dtype=float)

    for _ in range(n_bootstrap):
        sampled_cols = rng.integers(0, len(FEATURE_COLS), size=len(FEATURE_COLS))
        X_boot = X[:, sampled_cols]
        X_boot = StandardScaler().fit_transform(X_boot)
        boot_labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(X_boot)
        for idx in range(len(features)):
            retained[idx] += float(_peer_jaccard(labels, boot_labels, idx) >= 0.8)

    rates = retained / n_bootstrap
    sku_stability = {
        sku_id: round(float(rate), 4)
        for sku_id, rate in zip(sku_ids, rates)
    }

    cluster_rows = []
    for label in sorted(set(labels)):
        mask = labels == label
        mean_stability = float(np.mean(rates[mask])) if mask.any() else 0.0
        status = "stable" if mean_stability >= stable_threshold else "exploratory"
        cluster_rows.append({
            "cluster": int(label),
            "size": int(mask.sum()),
            "mean_stability": round(mean_stability, 4),
            "status": status,
        })

    stable_count = sum(row["status"] == "stable" for row in cluster_rows)
    summary = (
        f"Stability: {stable_count}/{len(cluster_rows)} cluster group(s) stable "
        f"(threshold={stable_threshold:.2f})."
    )

    return {
        "method": "feature_bootstrap_jaccard",
        "n_bootstrap": n_bootstrap,
        "stable_threshold": stable_threshold,
        "sku_stability": sku_stability,
        "cluster_stability": cluster_rows,
        "summary": summary,
    }


def cluster_labels_from_demand(
    demand: pd.DataFrame,
    eps: float | None = None,
    min_samples: int = 3,
) -> dict[str, int]:
    """Calcula etiquetas DBSCAN por SKU para alimentar modelos aguas abajo."""
    from ade.features.ts_features import compute_features

    features = compute_features(demand)
    result = cluster_skus(features, eps=eps, min_samples=min_samples)
    return {
        str(sku_id): int(label)
        for sku_id, label in zip(features["sku_id"].values, result["labels"])
    }
