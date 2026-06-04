"""Orquestador local con OpenCode para Agentic Demand Planner.

No calcula modelos. Ejecuta el runner estadistico Python y usa `opencode run`
con modelos `opencode-go/*` para redactar la recomendacion final.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ENGINE_SRC = ROOT / "engine" / "src"


def engine_env() -> dict[str, str]:
    env = os.environ.copy()
    existing = env.get("PYTHONPATH")
    env["PYTHONPATH"] = (
        str(ENGINE_SRC) if not existing else f"{ENGINE_SRC}{os.pathsep}{existing}"
    )
    return env


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ADE plan via OpenCode")
    parser.add_argument("--sku", default=os.getenv("ADE_SKU", "SKU-SAL-MOON"))
    parser.add_argument("--horizon", type=int, default=int(os.getenv("ADE_HORIZON", "13")))
    parser.add_argument("--run-id", default=os.getenv("ADE_RUN_ID", "demo-local"))
    parser.add_argument("--provider", default=os.getenv("ADE_PROVIDER", "opencode"))
    parser.add_argument(
        "--model",
        default=os.getenv("ADE_OPENCODE_MODEL", "opencode-go/deepseek-v4-flash"),
    )
    parser.add_argument("--skip-llm", action="store_true")
    return parser.parse_args()


def run_python_runner(args: argparse.Namespace) -> Path:
    cmd = [
        sys.executable,
        "-m",
        "ade.report.runner",
        "--sku",
        args.sku,
        "--horizon",
        str(args.horizon),
        "--run-id",
        args.run_id,
        "--data-dir",
        "../data/synthetic",
        "--output-dir",
        "../artifacts",
    ]
    print("Ejecutando runner estadistico Python...")
    subprocess.run(cmd, cwd=ROOT / "engine", check=True, env=engine_env())
    return ROOT / "artifacts" / args.run_id


def build_prompt(args: argparse.Namespace) -> str:
    return f"""Actua como demand planner senior para una demo tecnica de planificacion de demanda.

Usa exclusivamente los artefactos adjuntos: metrics.json, clusters.json, decision_trace.json y la recomendacion base.
No inventes nuevos calculos ni nuevas metricas. Si el modelo no bate al naive estacional, dilo claramente y transforma la recomendacion en una decision prudente.

Redacta SOLO markdown en espanol. No anuncies que vas a escribir. No incluyas prefacios.
La primera linea debe ser exactamente:
# Recomendacion de demanda - {args.sku}

Estructura:
# Recomendacion de demanda - {args.sku}
## Diagnostico ejecutivo
## Modelo y fiabilidad
## Forecast operativo
## Accion recomendada
## Riesgos y cautelas

Contexto:
- SKU objetivo: {args.sku}
- Horizonte: {args.horizon} semanas
- Dataset sintetico, ficticio, sin datos reales."""


def parse_opencode_events(stdout: str) -> tuple[str, str]:
    chunks: list[str] = []
    session_id = ""
    for line in stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        session_id = session_id or event.get("sessionID", "")
        if event.get("type") == "text":
            text = event.get("part", {}).get("text", "")
            if text:
                chunks.append(text)
    return "".join(chunks).strip(), session_id


def run_opencode(args: argparse.Namespace, run_dir: Path) -> tuple[str, str]:
    if args.provider not in {"opencode", "opencode-go"}:
        raise SystemExit(f"Provider no soportado: {args.provider}. Usa opencode/opencode-go.")

    files = [
        run_dir / "metrics.json",
        run_dir / "clusters.json",
        run_dir / "decision_trace.json",
        run_dir / "recommendation.md",
    ]
    for path in files:
        if not path.exists():
            raise FileNotFoundError(path)

    cmd = [
        "opencode",
        "run",
        "--pure",
        "-m",
        args.model,
        "--format",
        "json",
        "--title",
        f"ade-{args.run_id}",
        "--dir",
        str(ROOT),
        build_prompt(args),
    ]
    for path in files:
        cmd.extend(["-f", str(path)])

    print(f"Redactando recomendacion con OpenCode: {args.model}")
    with isolated_opencode_data_home() as data_home:
        env = os.environ.copy()
        env["XDG_DATA_HOME"] = str(data_home)
        result = None
        for attempt in range(1, 4):
            result = subprocess.run(
                cmd,
                cwd=ROOT,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=env,
            )
            if result.returncode == 0:
                break
            transient_db_error = "PRAGMA wal_checkpoint" in result.stderr
            if not transient_db_error or attempt == 3:
                raise RuntimeError(
                    "opencode fallo con codigo "
                    f"{result.returncode}\nSTDERR:\n{result.stderr}\nSTDOUT:\n{result.stdout}"
                )
            print(f"OpenCode devolvio un error temporal de DB; reintento {attempt + 1}/3...")
            time.sleep(2 * attempt)

        assert result is not None
    markdown, session_id = parse_opencode_events(result.stdout)
    if not markdown:
        markdown = result.stdout.strip()
    if not is_valid_recommendation(markdown, args.sku):
        raise RuntimeError(
            "opencode no devolvio una recomendacion markdown valida. "
            f"Respuesta recibida:\n{markdown}"
        )
    return markdown, session_id


def is_valid_recommendation(markdown: str, sku: str) -> bool:
    text = markdown.strip()
    return (
        text.startswith(f"# Recomendacion de demanda - {sku}")
        and "## Modelo" in text
        and "## Riesgos" in text
        and len(text) >= 500
    )


def isolated_opencode_data_home():
    custom = os.getenv("ADE_OPENCODE_DATA_HOME")
    if custom:
        class _Existing:
            def __enter__(self):
                return Path(custom).expanduser()

            def __exit__(self, exc_type, exc, tb):
                return False

        return _Existing()

    class _TempCopy:
        def __enter__(self):
            self.tmp = tempfile.TemporaryDirectory(prefix="ade-opencode-")
            data_home = Path(self.tmp.name)
            target = data_home / "opencode"
            target.mkdir(parents=True, exist_ok=True)

            source = Path.home() / ".local" / "share" / "opencode"
            for name in ("auth.json", "opencode.db"):
                src = source / name
                if src.exists():
                    shutil.copy2(src, target / name)
            return data_home

        def __exit__(self, exc_type, exc, tb):
            self.tmp.cleanup()
            return False

    return _TempCopy()


def append_trace(run_dir: Path, args: argparse.Namespace, session_id: str, markdown: str) -> None:
    path = run_dir / "decision_trace.json"
    trace = json.loads(path.read_text(encoding="utf-8"))
    summary = markdown[:500] + ("..." if len(markdown) > 500 else "")
    trace.append({
        "tool": "opencode.run",
        "timestamp": int(time.time()),
        "params_summary": {
            "provider": args.provider,
            "model": args.model,
            "session_id": session_id,
            "sku_id": args.sku,
            "horizon": args.horizon,
        },
        "result_summary": {
            "recommendation_chars": len(markdown),
            "summary": summary,
        },
    })
    path.write_text(json.dumps(trace, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    run_dir = run_python_runner(args)

    if args.skip_llm:
        print(f"LLM omitido; recomendacion generada por runner Python: {run_dir / 'recommendation.md'}")
        return

    markdown, session_id = run_opencode(args, run_dir)
    (run_dir / "recommendation.md").write_text(markdown.strip() + "\n", encoding="utf-8")
    append_trace(run_dir, args, session_id, markdown)
    print(f"Recomendacion actualizada con OpenCode: {run_dir / 'recommendation.md'}")


if __name__ == "__main__":
    main()
