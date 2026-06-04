"""Almacén de referencias (*_ref) con TTL por run_id.

Los handles (series_ref, features_ref, etc.) son strings opacos que apuntan
a datos en memoria. Caducan por TTL. Agrupados por run_id para trazabilidad.

Cada ejecución registra llamadas a tools en una traza para decision_trace.json.
"""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any

import pandas as pd


class RefStore:
    """Almacén en memoria para handles MCP con TTL por run_id."""

    def __init__(
        self,
        data_dir: str | Path | None = None,
        ttl_seconds: int = 3600,
    ):
        self.data_dir = Path(data_dir) if data_dir else self._default_data_dir()
        self._ttl = ttl_seconds
        self._store: dict[str, Any] = {}
        self._run_refs: dict[str, set[str]] = {}
        self._timestamps: dict[str, float] = {}
        self._cache: dict[str, Any] = {}
        self._traces: dict[str, list[dict]] = {}

    @staticmethod
    def _default_data_dir() -> Path:
        return Path(__file__).resolve().parents[4] / "data" / "synthetic"

    # ------------------------------------------------------------------
    # Run ID
    # ------------------------------------------------------------------

    def ensure_run_id(self, run_id: str | None) -> tuple[str, bool]:
        """Devuelve (run_id, fue_creado). Genera uno si no se proporciona."""
        if run_id:
            return run_id, False
        rid = f"run-{uuid.uuid4().hex[:8]}"
        return rid, True

    @staticmethod
    def parse_ref(ref: str) -> tuple[str, str, str]:
        """Descompone un ref en (tipo, run_id, clave)."""
        parts = ref.split(":", 2)
        if len(parts) != 3:
            raise ValueError(f"Ref inválido: {ref}")
        return parts[0], parts[1], parts[2]

    # ------------------------------------------------------------------
    # Ref CRUD
    # ------------------------------------------------------------------

    def put(self, run_id: str, ref_type: str, key: str, data: Any) -> str:
        """Almacena datos y devuelve el ref opaco."""
        ref = f"{ref_type}:{run_id}:{key}"
        self._store[ref] = data
        self._run_refs.setdefault(run_id, set()).add(ref)
        self._timestamps[ref] = time.time()
        return ref

    def get(self, ref: str) -> Any | None:
        """Recupera datos por ref. None si expiró o no existe."""
        if ref not in self._store:
            return None
        ts = self._timestamps.get(ref, 0)
        if time.time() - ts > self._ttl:
            self._remove_ref(ref)
            return None
        return self._store[ref]

    def _remove_ref(self, ref: str) -> None:
        self._store.pop(ref, None)
        self._timestamps.pop(ref, None)
        for refs in self._run_refs.values():
            refs.discard(ref)

    def cleanup(self) -> int:
        """Elimina entradas expiradas. Devuelve el número eliminado."""
        now = time.time()
        expired = [r for r, ts in self._timestamps.items()
                   if now - ts > self._ttl]
        for r in expired:
            self._remove_ref(r)
        return len(expired)

    def refs_for_run(self, run_id: str) -> list[str]:
        """Lista todos los refs de un run_id."""
        return sorted(self._run_refs.get(run_id, set()))

    # ------------------------------------------------------------------
    # Traza de decisión
    # ------------------------------------------------------------------

    def trace(self, run_id: str, tool: str, params: dict,
              result: dict) -> None:
        entry = {
            "tool": tool,
            "timestamp": time.time(),
            "params_summary": _summarize(params),
            "result_summary": _summarize(result),
        }
        self._traces.setdefault(run_id, []).append(entry)

    def get_trace(self, run_id: str) -> list[dict]:
        return self._traces.get(run_id, [])

    def save_trace(self, run_id: str, output_dir: Path | None = None) -> Path:
        out = output_dir or self.data_dir.parent / "artifacts"
        path = out / run_id / "decision_trace.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.get_trace(run_id), f, indent=2, default=str)
        return path

    # ------------------------------------------------------------------
    # Carga de datos
    # ------------------------------------------------------------------

    def load_parquet(self, name: str) -> pd.DataFrame:
        if name not in self._cache:
            self._cache[name] = pd.read_parquet(self.data_dir / f"{name}.parquet")
        return self._cache[name]

    def load_json(self, name: str) -> Any:
        key = f"json:{name}"
        if key not in self._cache:
            with open(self.data_dir / name) as f:
                self._cache[key] = json.load(f)
        return self._cache[key]


def _summarize(d: dict, max_len: int = 200) -> dict:
    """Trunca valores largos para la traza."""
    out = {}
    for k, v in d.items():
        s = str(v)
        out[k] = (s[:max_len] + "...") if len(s) > max_len else v
    return out
