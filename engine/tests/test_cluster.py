"""Tests de clustering DBSCAN — Hito 2.

Valida: ARI/purity contra ground_truth.json, outliers = arquetipo D,
perfil por cluster interpretable.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import adjusted_rand_score

from ade.features.ts_features import compute_features
from ade.models.cluster import calibrate_eps, cluster_skus, rule_based_classify

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "synthetic"


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def demand():
    return pd.read_parquet(DATA_DIR / "demand_weekly.parquet")


@pytest.fixture(scope="module")
def sku_master():
    return pd.read_parquet(DATA_DIR / "sku_master.parquet")


@pytest.fixture(scope="module")
def ground_truth():
    with open(DATA_DIR / "ground_truth.json") as f:
        return pd.read_json(f)


@pytest.fixture(scope="module")
def features(demand):
    return compute_features(demand)


@pytest.fixture(scope="module")
def true_labels(sku_master):
    """Etiquetas verdaderas (archetype) ordenadas por sku_id."""
    return sku_master.sort_values("sku_id")["archetype"].values


# ---------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------

def _purity(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Pureza del clustering: fraccion de elementos correctamente asignados
    bajo la asignacion optima cluster→clase."""
    contingency = pd.crosstab(y_pred, y_true)
    return float(contingency.max(axis=1).sum() / len(y_true))


def _map_clusters_to_archetypes(
    labels: np.ndarray,
    true_labels: np.ndarray,
) -> dict:
    """Mapea cada cluster al arquetipo mayoritario."""
    mapping = {}
    for lab in sorted(set(labels)):
        if lab == -1:
            continue
        mask = labels == lab
        majority = pd.Series(true_labels[mask]).mode().iloc[0]
        mapping[lab] = majority
    return mapping


# ---------------------------------------------------------------------------
# Tests de clustering
# ---------------------------------------------------------------------------

class TestDBSCAN:
    """Tests contra verdad-terreno (ground_truth.json)."""

    @pytest.fixture(scope="class")
    def result(self, features):
        return cluster_skus(features)

    def test_produces_clusters(self, result):
        assert result["n_clusters"] >= 2, "DBSCAN no encontro clusters"
        assert result["n_clusters"] <= 6, "Demasiados clusters"

    def test_has_cold_start_signal(self, result):
        """Debe aparecer señal separada para SKUs raros/cold-start.

        DBSCAN puede expresarla como outliers o como cluster denso propio si
        hay varios cold-start similares.
        """
        assert result["n_clusters"] >= 3 or len(result["outlier_skus"]) > 0

    def test_d_is_separated(self, result, features, sku_master):
        """Arquetipo D debe estar separado de A, B, C (outlier o cluster puro).

        Con 6 SKUs D similares entre si, DBSCAN puede agruparlos en un cluster
        propio en vez de como outliers — ambos resultados son correctos.
        """
        merged = features.merge(sku_master[["sku_id", "archetype"]], on="sku_id")
        merged["cluster"] = result["labels"]

        d_clusters = set(merged.loc[merged["archetype"] == "D", "cluster"])
        for cl in d_clusters:
            if cl == -1:
                continue  # outlier, separado por definicion
            members = merged.loc[merged["cluster"] == cl, "archetype"]
            non_d_frac = (members != "D").sum() / len(members)
            assert non_d_frac <= 0.2, (
                f"Cluster {cl} mezcla D con otros arquetipos: "
                f"{members.value_counts().to_dict()}"
            )

    def test_b_is_separated(self, result, features, sku_master):
        """Arquetipo B debe estar en cluster propio o como outlier (no mezclado)."""
        merged = features.merge(sku_master[["sku_id", "archetype"]], on="sku_id")
        merged["cluster"] = result["labels"]

        b_clusters = set(merged.loc[merged["archetype"] == "B", "cluster"])
        for cl in b_clusters:
            if cl == -1:
                continue
            members = merged.loc[merged["cluster"] == cl, "archetype"]
            non_b_frac = (members != "B").sum() / len(members)
            assert non_b_frac <= 0.15, (
                f"Cluster {cl} mezcla B con otros arquetipos: "
                f"{members.value_counts().to_dict()}"
            )

    def test_ari(self, result, features, true_labels):
        """ARI >= 0.5 contra etiquetas plantadas.

        Nota: ARI compara particiones, no etiquetas nominales.
        DBSCAN produce labels numericos que pueden no coincidir con A/B/C/D.
        """
        labels = result["labels"]
        ari = adjusted_rand_score(true_labels, labels)
        assert ari >= 0.5, (
            f"ARI={ari:.3f} demasiado bajo (minimo 0.5)"
        )

    def test_purity(self, result, features, true_labels):
        """Pureza >= 0.7 (la mayoria de SKUs en cada cluster son del mismo arquetipo)."""
        purity = _purity(true_labels, result["labels"])
        assert purity >= 0.7, (
            f"Pureza={purity:.3f} demasiado baja (minimo 0.7)"
        )

    def test_cluster_profile_exists(self, result):
        """Cada cluster debe tener perfil de features."""
        profile = result["profile"]
        assert len(profile) >= 2  # al menos 2 clusters + posibles outliers
        assert not profile.isna().any().any(), "NaN en perfil de cluster"

    def test_cluster_stability_is_reported(self, result, features):
        from ade.models.cluster import cluster_stability

        stability = cluster_stability(
            features,
            result["labels"],
            eps=result["eps"],
            min_samples=result["min_samples"],
            n_bootstrap=5,
        )

        assert stability["n_bootstrap"] == 5
        assert set(stability["sku_stability"]) == set(features["sku_id"].astype(str))
        assert stability["cluster_stability"]
        assert all(
            row["status"] in ("stable", "exploratory")
            for row in stability["cluster_stability"]
        )


# ---------------------------------------------------------------------------
# Baseline por reglas
# ---------------------------------------------------------------------------

class TestRuleBaseline:
    """Baseline simple por reglas — sirve como comparacion con DBSCAN."""

    def test_rule_baseline_ari(self, features, true_labels):
        """La baseline por reglas debe dar ARI >= 0.6."""
        pred = rule_based_classify(features)
        # Mapear a numeros para ARI
        mapping = {"A": 0, "B": 1, "C": 2, "D": 3}
        pred_nums = np.array([mapping[p] for p in pred])
        ari = adjusted_rand_score(true_labels, pred_nums)
        assert ari >= 0.6, f"Baseline ARI={ari:.3f} demasiado bajo"


# ---------------------------------------------------------------------------
# Calibracion de eps
# ---------------------------------------------------------------------------

class TestCalibration:
    def test_calibrate_eps_returns_positive(self, features):
        from sklearn.preprocessing import StandardScaler
        X = features[["seasonal_strength", "trend_strength", "cv",
                       "pct_zeros", "entropy", "hist_len", "acf1"]].values
        X_scaled = StandardScaler().fit_transform(X)
        eps = calibrate_eps(X_scaled, k=3)
        assert eps > 0
