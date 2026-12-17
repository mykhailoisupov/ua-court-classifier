"""Latency and throughput of the deployed services (design doc 6.3 and 7.3).

    make k8s-forward                                    # in another terminal
    uv run python scripts/benchmark.py --requests 300 --concurrency 1 4 8
    uv run python scripts/benchmark.py --rag 20         # rag-api: 20 questions (~$0.01)

category-api: held-out claims sent to /v1/suggest, timed on the client, so the numbers include
the port-forward; once one at a time, then with several requests in flight. The benchmark marks
its requests (request_id "bench-...") but they still enter the request log, so run it outside a
monitoring window you want to keep clean, or before the replay.
"""

import argparse
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from courtcls.monitoring.replay import heldout

QUESTIONS = [
    "Чи можна оскаржити відмову пенсійного фонду у перерахунку пенсії?",
    "Що вирішив суд щодо позову про стягнення податкового боргу?",
    "Чи задовольнив суд позов військовослужбовця про виплату грошового забезпечення?",
    "Які рішення ухвалювали щодо чорнобильських доплат до пенсії?",
    "Чи повертав суд позовну заяву через пропуск строку звернення?",
]


def post(url: str, body: dict) -> float:
    start = time.perf_counter()
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        resp.read()
    return time.perf_counter() - start


def run(url: str, bodies: list[dict], concurrency: int) -> dict:
    start = time.perf_counter()
    with ThreadPoolExecutor(concurrency) as pool:
        times = list(pool.map(lambda b: post(url, b), bodies))
    wall = time.perf_counter() - start
    return {"requests": len(times), "concurrency": concurrency,
            "p50_ms": 1000 * np.percentile(times, 50), "p95_ms": 1000 * np.percentile(times, 95),
            "max_ms": 1000 * max(times), "throughput_rps": len(times) / wall}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--api", default="http://localhost:8000")
    ap.add_argument("--rag-url", default="http://localhost:8001")
    ap.add_argument("--requests", type=int, default=300)
    ap.add_argument("--concurrency", type=int, nargs="+", default=[1, 4, 8])
    ap.add_argument("--rag", type=int, default=0, help="questions to send to rag-api")
    args = ap.parse_args()

    pool = heldout().sample(args.requests, random_state=1, replace=True)
    chars = pool.claim_text.str.len()
    print(f"category-api /v1/suggest, {args.requests} held-out claims "
          f"(median {chars.median():.0f} chars, p90 {chars.quantile(0.9):.0f})")
    bodies = [{"claim_text": t, "court_code": str(c), "request_id": f"bench-{i}"}
              for i, (t, c) in enumerate(zip(pool.claim_text, pool.court_code, strict=True))]
    post(f"{args.api}/v1/suggest", bodies[0])     # warm-up
    for c in args.concurrency:
        r = run(f"{args.api}/v1/suggest", bodies, c)
        print(f"  concurrency {c}: p50 {r['p50_ms']:.0f} ms, p95 {r['p95_ms']:.0f} ms, "
              f"max {r['max_ms']:.0f} ms, {r['throughput_rps']:.1f} requests/s")
    if args.rag:
        qs = [{"question": QUESTIONS[i % len(QUESTIONS)]} for i in range(args.rag)]
        r = run(f"{args.rag_url}/v1/ask", qs, 1)
        print(f"rag-api /v1/ask, {args.rag} questions one at a time: p50 {r['p50_ms']:.0f} ms, "
              f"p95 {r['p95_ms']:.0f} ms, max {r['max_ms']:.0f} ms")


if __name__ == "__main__":
    main()
