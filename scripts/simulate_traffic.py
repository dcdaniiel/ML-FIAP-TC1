"""Simulador de tráfego realístico e feedback para popular os dashboards de produção.

Uso:
    uv run python scripts/simulate_traffic.py
    uv run python scripts/simulate_traffic.py -n 150 --with-feedback
    uv run python scripts/simulate_traffic.py --mode drift -n 120 --with-feedback
    uv run python scripts/simulate_traffic.py --mode concept-drift -n 120 --with-feedback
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

FALLBACK_CUSTOMERS: list[tuple[dict[str, Any], bool]] = [
    (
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
        True,
    ),
    (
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
        False,
    ),
]


def load_sample_customers(
    csv_path: Path = RAW_CSV,
    limit: int = 500,
) -> list[tuple[dict[str, Any], bool]]:
    """Carrega amostras reais (features + Churn real) da base Telco."""
    if not csv_path.exists():
        return list(FALLBACK_CUSTOMERS)

    records: list[tuple[dict[str, Any], bool]] = []
    with csv_path.open(encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            total_raw = row["TotalCharges"].strip()
            features = {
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
            actual_churn = row["Churn"].strip() == "Yes"
            records.append((features, actual_churn))
            if len(records) >= limit:
                break
    return records or list(FALLBACK_CUSTOMERS)


def build_payload(
    customers: list[tuple[dict[str, Any], bool]],
    mode: str,
    rng: random.Random,
    send_invalid: bool,
) -> tuple[dict[str, Any], bool]:
    """Monta payload válido (normal, data/score drift ou concept drift) ou inválido (422)."""
    raw_features, actual_churn = rng.choice(customers)
    base = dict(raw_features)
    if send_invalid:
        base["tenure"] = -10
        base["Contract"] = "Invalid-Plan"
        return base, actual_churn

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
        return base, rng.random() < 0.75

    if mode == "concept-drift":
        # Inverte parte dos rótulos reais para simular queda de qualidade (Concept Drift)
        degraded_label = (not actual_churn) if rng.random() < 0.45 else actual_churn
        return base, degraded_label

    return base, actual_churn


def send_request(
    url: str,
    payload: dict[str, Any] | None,
    timeout: float = 10.0,
) -> tuple[int, float, dict[str, Any] | None]:
    """Envia GET ou POST JSON e retorna status HTTP, latência (ms) e corpo."""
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
    with_feedback: bool,
    seed: int = 42,
) -> None:
    """Dispara requisições concorrentes e, opcionalmente, envia feedback de ground truth."""
    base = base_url.rstrip("/")
    customers = load_sample_customers()
    rng = random.Random(seed)

    try:
        status, _, health = send_request(f"{base}/health", payload=None)
        print(f"Healthcheck inicial ({base}/health): HTTP {status} -> {health}")
    except Exception as exc:
        print(f"Erro ao conectar em {base}/health: {exc}")
        print("Certifique-se de que a API está rodando (docker compose up ou uv run churn-api).")
        raise SystemExit(1) from exc

    jobs: list[tuple[str, dict[str, Any] | None, bool | None]] = []
    for i in range(total_requests):
        if i % 15 == 0:
            jobs.append((f"{base}/health", None, None))
        else:
            send_invalid = rng.random() < error_rate
            payload, label = build_payload(customers, mode, rng, send_invalid)
            jobs.append((f"{base}/predict", payload, None if send_invalid else label))

    print(
        f"\nIniciando simulação: {total_requests} reqs | concorrência={concurrency} | "
        f"delay={delay}s | erro_422={error_rate:.0%} | modo={mode} | feedback={with_feedback}"
    )
    t0 = time.perf_counter()
    statuses: Counter[int] = Counter()
    risks: Counter[str] = Counter()
    latencies_ms: list[float] = []
    feedback_sent = 0

    def _worker(
        job: tuple[str, dict[str, Any] | None, bool | None],
    ) -> tuple[int, float, dict[str, Any] | None, bool]:
        url, payload, label = job
        code, ms, body = send_request(url, payload)
        fb_ok = False
        if with_feedback and code == 200 and body and "prediction_id" in body and label is not None:
            fb_code, _, _ = send_request(
                f"{base}/feedback",
                {
                    "prediction_id": body["prediction_id"],
                    "actual_churn": label,
                    "is_control": True,
                },
            )
            fb_ok = fb_code == 200
        if delay > 0:
            time.sleep(delay)
        return code, ms, body, fb_ok

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [pool.submit(_worker, job) for job in jobs]
        for done, future in enumerate(as_completed(futures), start=1):
            code, ms, body, fb_ok = future.result()
            statuses[code] += 1
            latencies_ms.append(ms)
            if fb_ok:
                feedback_sent += 1
            if body and "risk_level" in body:
                risks[str(body["risk_level"])] += 1
            if done % max(1, total_requests // 5) == 0 or done == total_requests:
                print(f"  Progresso: {done}/{total_requests} ({done / total_requests:.0%})")

    total_time = time.perf_counter() - t0
    print("\n=== Resumo da Simulação (Cliente) ===")
    print(f"Tempo total: {total_time:.2f}s | Throughput: {total_requests / total_time:.2f} req/s")
    print(f"Status HTTP: {dict(sorted(statuses.items()))} | Feedbacks enviados: {feedback_sent}")
    print(f"Predições por risco: {dict(risks)}")
    print(
        "Latência cliente (ms): "
        f"p50={percentile(latencies_ms, 50):.2f} | "
        f"p80={percentile(latencies_ms, 80):.2f} | "
        f"p95={percentile(latencies_ms, 95):.2f} | "
        f"p99={percentile(latencies_ms, 99):.2f}"
    )

    _, _, summary = send_request(f"{base}/metrics/summary", payload=None)
    if summary:
        print("\n=== Resumo da API (/metrics/summary) ===")
        print(json.dumps(summary, indent=2, ensure_ascii=False))

    _, _, drift = send_request(f"{base}/monitoring/drift", payload=None)
    if drift:
        print("\n=== Drift (PSI) e Qualidade Online (/monitoring/drift) ===")
        print(json.dumps(drift, indent=2, ensure_ascii=False))

    print("\nDashboards atualizados:")
    print("  Grafana (01 FastAPI / 02 ML & Drift / 03 Runtime): http://localhost:3000")
    print("  Prometheus (métricas e alertas):                   http://localhost:9090/alerts")
    print(f"  Swagger UI:                                        {base}/docs")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Simula tráfego, drift e feedback na Churn API para os dashboards Grafana."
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
        help="Fração de payloads inválidos (422) (padrão: 0.05)",
    )
    parser.add_argument(
        "--mode",
        choices=["normal", "drift", "concept-drift"],
        default="normal",
        help="'normal', 'drift' (data/score drift) ou 'concept-drift' (queda de ROC-AUC)",
    )
    parser.add_argument(
        "--with-feedback",
        action="store_true",
        help="Envia POST /feedback com o rótulo real para calcular ROC-AUC/Recall/F1 online",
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
        with_feedback=args.with_feedback,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
