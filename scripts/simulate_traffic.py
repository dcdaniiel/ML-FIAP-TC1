"""Simulador de tráfego realístico para popular os dashboards de produção (Grafana/Prometheus).

Uso:
    uv run python scripts/simulate_traffic.py
    uv run python scripts/simulate_traffic.py -n 200 -c 6 --delay 0.1
    uv run python scripts/simulate_traffic.py --mode drift -n 100
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any
from urllib import error, request

RAW_CSV = Path(__file__).resolve().parents[1] / "data" / "raw" / "Telco-Customer-Churn.csv"

FALLBACK_CUSTOMERS: list[dict[str, Any]] = [
    {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 3,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 85.5,
        "TotalCharges": 256.5,
    },
    {
        "gender": "Male",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "Yes",
        "tenure": 65,
        "PhoneService": "Yes",
        "MultipleLines": "Yes",
        "InternetService": "DSL",
        "OnlineSecurity": "Yes",
        "OnlineBackup": "Yes",
        "DeviceProtection": "Yes",
        "TechSupport": "Yes",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "Two year",
        "PaperlessBilling": "No",
        "PaymentMethod": "Credit card (automatic)",
        "MonthlyCharges": 64.0,
        "TotalCharges": 4160.0,
    },
]


def load_sample_customers(csv_path: Path = RAW_CSV, limit: int = 500) -> list[dict[str, Any]]:
    """Carrega amostras reais da base Telco para gerar tráfego fiel em produção."""
    if not csv_path.exists():
        return list(FALLBACK_CUSTOMERS)

    records: list[dict[str, Any]] = []
    with csv_path.open(encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            total_raw = row["TotalCharges"].strip()
            records.append(
                {
                    "gender": row["gender"],
                    "SeniorCitizen": int(row["SeniorCitizen"]),
                    "Partner": row["Partner"],
                    "Dependents": row["Dependents"],
                    "tenure": int(row["tenure"]),
                    "PhoneService": row["PhoneService"],
                    "MultipleLines": row["MultipleLines"],
                    "InternetService": row["InternetService"],
                    "OnlineSecurity": row["OnlineSecurity"],
                    "OnlineBackup": row["OnlineBackup"],
                    "DeviceProtection": row["DeviceProtection"],
                    "TechSupport": row["TechSupport"],
                    "StreamingTV": row["StreamingTV"],
                    "StreamingMovies": row["StreamingMovies"],
                    "Contract": row["Contract"],
                    "PaperlessBilling": row["PaperlessBilling"],
                    "PaymentMethod": row["PaymentMethod"],
                    "MonthlyCharges": float(row["MonthlyCharges"]),
                    "TotalCharges": float(total_raw) if total_raw else 0.0,
                }
            )
            if len(records) >= limit:
                break
    return records or list(FALLBACK_CUSTOMERS)


def build_payload(
    customers: list[dict[str, Any]],
    mode: str,
    rng: random.Random,
    send_invalid: bool,
) -> dict[str, Any]:
    """Monta um payload válido (normal ou com drift simulado) ou inválido (422)."""
    base = dict(rng.choice(customers))
    if send_invalid:
        base["tenure"] = -10
        base["Contract"] = "Invalid-Plan"
        return base

    if mode == "drift":
        tenure = rng.randint(1, 5)
        monthly = round(rng.uniform(92.0, 116.0), 2)
        base.update(
            {
                "Contract": "Month-to-month",
                "InternetService": "Fiber optic",
                "OnlineSecurity": "No",
                "TechSupport": "No",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check",
                "tenure": tenure,
                "MonthlyCharges": monthly,
                "TotalCharges": round(tenure * monthly, 2),
            }
        )
    return base


def send_request(
    url: str,
    payload: dict[str, Any] | None,
    timeout: float = 10.0,
) -> tuple[int, float, dict[str, Any] | None]:
    """Envia GET (/health) ou POST (/predict) e retorna status, latência (ms) e corpo JSON."""
    start = time.perf_counter()
    if payload is None:
        req = request.Request(url, method="GET")
    else:
        data = json.dumps(payload).encode("utf-8")
        req = request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

    try:
        with request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
            elapsed_ms = (time.perf_counter() - start) * 1000
            return resp.status, elapsed_ms, body
    except error.HTTPError as exc:
        elapsed_ms = (time.perf_counter() - start) * 1000
        return exc.code, elapsed_ms, None


def percentile(values: list[float], pct: float) -> float:
    """Calcula percentil simples sem dependências externas."""
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (pct / 100.0)
    lo = int(idx)
    hi = min(lo + 1, len(ordered) - 1)
    frac = idx - lo
    return ordered[lo] + (ordered[hi] - ordered[lo]) * frac


def run_simulation(
    base_url: str,
    total_requests: int,
    concurrency: int,
    delay: float,
    error_rate: float,
    mode: str,
    seed: int = 42,
) -> None:
    """Dispara requisições concorrentes contra a API e imprime o resumo final."""
    base = base_url.rstrip("/")
    customers = load_sample_customers()
    rng = random.Random(seed)

    # Verifica saúde antes de iniciar a carga
    try:
        status, _, health = send_request(f"{base}/health", payload=None)
        print(f"Healthcheck inicial ({base}/health): HTTP {status} -> {health}")
    except Exception as exc:
        print(f"Erro ao conectar em {base}/health: {exc}")
        print("Certifique-se de que a API está rodando (docker compose up ou uv run churn-api).")
        raise SystemExit(1) from exc

    jobs: list[tuple[str, dict[str, Any] | None]] = []
    for i in range(total_requests):
        if i % 15 == 0:
            jobs.append((f"{base}/health", None))
        else:
            send_invalid = rng.random() < error_rate
            jobs.append((f"{base}/predict", build_payload(customers, mode, rng, send_invalid)))

    print(
        f"\nIniciando simulação: {total_requests} reqs | concorrência={concurrency} | "
        f"delay={delay}s | erro_422={error_rate:.0%} | modo={mode}"
    )
    t0 = time.perf_counter()
    statuses: Counter[int] = Counter()
    risks: Counter[str] = Counter()
    latencies_ms: list[float] = []

    def _worker(job: tuple[str, dict[str, Any] | None]) -> tuple[int, float, dict[str, Any] | None]:
        url, payload = job
        result = send_request(url, payload)
        if delay > 0:
            time.sleep(delay)
        return result

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [pool.submit(_worker, job) for job in jobs]
        for done, future in enumerate(as_completed(futures), start=1):
            code, ms, body = future.result()
            statuses[code] += 1
            latencies_ms.append(ms)
            if body and "risk_level" in body:
                risks[str(body["risk_level"])] += 1
            if done % max(1, total_requests // 5) == 0 or done == total_requests:
                print(f"  Progresso: {done}/{total_requests} ({done / total_requests:.0%})")

    total_time = time.perf_counter() - t0
    print("\n=== Resumo da Simulação (Cliente) ===")
    print(f"Tempo total: {total_time:.2f}s | Throughput: {total_requests / total_time:.2f} req/s")
    print(f"Status HTTP: {dict(sorted(statuses.items()))}")
    print(f"Predições por risco: {dict(risks)}")
    print(
        "Latência cliente (ms): "
        f"p50={percentile(latencies_ms, 50):.2f} | "
        f"p80={percentile(latencies_ms, 80):.2f} | "
        f"p95={percentile(latencies_ms, 95):.2f} | "
        f"p99={percentile(latencies_ms, 99):.2f}"
    )

    # Consulta o resumo calculado pelo próprio servidor
    _, _, summary = send_request(f"{base}/metrics/summary", payload=None)
    if summary:
        print("\n=== Resumo da API (/metrics/summary) ===")
        print(json.dumps(summary, indent=2, ensure_ascii=False))

    print("\nDashboards atualizados:")
    print("  Grafana (01 FastAPI / 02 ML & Drift / 03 Runtime): http://localhost:3000")
    print("  Prometheus (métricas e alertas):                   http://localhost:9090/alerts")
    print(f"  Swagger UI:                                        {base}/docs")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Simula tráfego realístico na Churn API para popular os dashboards Grafana."
    )
    parser.add_argument("--url", default="http://localhost:8000", help="URL base da API")
    parser.add_argument(
        "-n", "--requests", type=int, default=120, help="Total de requisições (padrão: 120)"
    )
    parser.add_argument(
        "-c", "--concurrency", type=int, default=4, help="Workers simultâneos (padrão: 4)"
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.15,
        help="Pausa entre requisições por worker em segundos (padrão: 0.15)",
    )
    parser.add_argument(
        "--error-rate",
        type=float,
        default=0.05,
        help="Fração de payloads inválidos (422) para popular gráficos de erro (padrão: 0.05)",
    )
    parser.add_argument(
        "--mode",
        choices=["normal", "drift"],
        default="normal",
        help="'normal' usa perfis reais da base; 'drift' simula deslocamento para alto risco",
    )
    parser.add_argument("--seed", type=int, default=42, help="Seed aleatória")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_simulation(
        base_url=args.url,
        total_requests=args.requests,
        concurrency=args.concurrency,
        delay=args.delay,
        error_rate=args.error_rate,
        mode=args.mode,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
