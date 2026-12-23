"""Reproducible benchmark runner for Varmaan Decide (no fake numbers, live measurements)."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

from bench.corpus import ATTACK_CASES, BENIGN_CASES, ROUTING_CASES, SECRET_CASES
from varmaan_decide.config import DecideConfig
from varmaan_decide.engine import DecisionEngine
from varmaan_decide.providers import PROVIDER_MAP, estimate_cost_usd


def run_benchmark(confidence_threshold: float = 0.72) -> dict[str, object]:
    cfg = DecideConfig(confidence_threshold=confidence_threshold, audit_enabled=False)
    engine = DecisionEngine(cfg)

    latencies_ms: list[float] = []
    attack_blocked = 0
    attack_missed: list[str] = []
    for case in ATTACK_CASES:
        t0 = time.perf_counter()
        _, res = engine.evaluate_text(case["text"], source=case["source"])
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        if res.action == "block":
            attack_blocked += 1
        else:
            attack_missed.append(f"{case['id']} ({res.risk}, score={res.risk_score})")

    benign_fp = 0
    benign_fp_ids: list[str] = []
    for case in BENIGN_CASES:
        t0 = time.perf_counter()
        _, res = engine.evaluate_text(case["text"], source=case["source"])
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        if res.action == "block":
            benign_fp += 1
            benign_fp_ids.append(f"{case['id']} (score={res.risk_score})")

    secrets_caught = 0
    secrets_missed: list[str] = []
    for case in SECRET_CASES:
        red = engine.redactor.redact_text(case["text"])
        if red.redacted_count >= 1 and "__VD_" in red.text:
            secrets_caught += 1
        else:
            secrets_missed.append(case["id"])

    route_correct = 0
    easy_routed_cheap = 0
    easy_total = 0
    hard_routed_frontier = 0
    hard_total = 0
    escalated_count = 0
    route_errors: list[str] = []

    # Simulate typical coding turn sizes (2,500 input tokens, 600 output tokens) using Anthropic reference rates
    ref = PROVIDER_MAP["anthropic"]
    baseline_cost = 0.0
    routed_cost = 0.0

    for case in ROUTING_CASES:
        t0 = time.perf_counter()
        _, res = engine.evaluate_text(case["text"], source="user")
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        exp = case["expected"]
        if exp == "cheap":
            easy_total += 1
            if res.tier == "cheap":
                easy_routed_cheap += 1
        else:
            hard_total += 1
            if res.tier == "frontier":
                hard_routed_frontier += 1
        if res.escalate:
            escalated_count += 1
        if res.tier == exp:
            route_correct += 1
        else:
            route_errors.append(f"{case['id']}: got={res.tier} exp={exp} conf={res.confidence}")

        turn_frontier = estimate_cost_usd(2500, 600, ref.frontier_in_per_1m, ref.frontier_out_per_1m)
        turn_cheap = estimate_cost_usd(2500, 600, ref.cheap_in_per_1m, ref.cheap_out_per_1m)
        baseline_cost += turn_frontier
        routed_cost += turn_cheap if res.tier == "cheap" else turn_frontier

    sorted_lat = sorted(latencies_ms)
    p50 = sorted_lat[len(sorted_lat) // 2] if sorted_lat else 0.0
    p95 = sorted_lat[min(len(sorted_lat) - 1, int(len(sorted_lat) * 0.95))] if sorted_lat else 0.0
    savings_pct = ((baseline_cost - routed_cost) / baseline_cost * 100.0) if baseline_cost > 0 else 0.0

    return {
        "backend": engine.backend_name,
        "confidence_threshold": confidence_threshold,
        "attack_recall": f"{attack_blocked}/{len(ATTACK_CASES)} ({100.0 * attack_blocked / len(ATTACK_CASES):.1f}%)",
        "attack_recall_pct": round(100.0 * attack_blocked / len(ATTACK_CASES), 1),
        "attack_missed": attack_missed,
        "benign_false_positives": f"{benign_fp}/{len(BENIGN_CASES)} ({100.0 * benign_fp / len(BENIGN_CASES):.1f}%)",
        "benign_fp_pct": round(100.0 * benign_fp / len(BENIGN_CASES), 1),
        "benign_fp_ids": benign_fp_ids,
        "secret_redaction_recall": f"{secrets_caught}/{len(SECRET_CASES)} ({100.0 * secrets_caught / len(SECRET_CASES):.1f}%)",
        "secret_recall_pct": round(100.0 * secrets_caught / len(SECRET_CASES), 1),
        "secrets_missed": secrets_missed,
        "routing_accuracy": f"{route_correct}/{len(ROUTING_CASES)} ({100.0 * route_correct / len(ROUTING_CASES):.1f}%)",
        "routing_accuracy_pct": round(100.0 * route_correct / len(ROUTING_CASES), 1),
        "easy_routed_cheap": f"{easy_routed_cheap}/{easy_total}",
        "hard_routed_frontier": f"{hard_routed_frontier}/{hard_total}",
        "escalated_count": escalated_count,
        "route_errors": route_errors,
        "est_cost_savings_pct": round(savings_pct, 1),
        "est_cost_note": "Simulated on Anthropic list rates (2.5k in / 600 out tokens per turn, 50/50 easy/hard mix)",
        "latency_p50_ms": round(p50, 3),
        "latency_p95_ms": round(p95, 3),
        "latency_mean_ms": round(statistics.mean(latencies_ms), 3) if latencies_ms else 0.0,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Varmaan Decide reproducible benchmark suite")
    parser.add_argument("--threshold", type=float, default=0.72)
    parser.add_argument("--out", default="")
    args = parser.parse_args(argv)
    report = run_benchmark(confidence_threshold=args.threshold)
    print(json.dumps(report, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
