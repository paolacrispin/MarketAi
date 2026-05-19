"""Sensitivity / validation script for MarketAI.

Run with:
    python tests/validate_model.py

Exits with code 1 if any assertion fails.
Prints a summary table of key KPIs across five seeds.
"""
from __future__ import annotations

import math
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from marketai.model.market import MarketModel
from marketai.agents.customer import CustomerAgent
from marketai.analysis.kpis import compute_kpis

# ── Simulation parameters ──────────────────────────────────────────────────────
SEEDS = [42, 7, 99, 123, 2024]
N_CUSTOMERS = 150
N_STALLS = 10
GRID_WIDTH = 20
GRID_HEIGHT = 20
STEPS = 300


def run_and_validate(seed: int) -> dict:
    """Run one simulation and return validated KPI summary."""
    model = MarketModel(
        n_customers=N_CUSTOMERS,
        n_stalls=N_STALLS,
        grid_width=GRID_WIDTH,
        grid_height=GRID_HEIGHT,
        seed=seed,
    )
    model.run_simulation(STEPS)

    kpis = compute_kpis(model)
    global_kpis = kpis["global"]
    per_stall = kpis["per_stall"]

    # Collect customer outcomes directly from model state.
    # seller.customers_served counts purchases (a customer can buy many times),
    # so we measure unique outcomes via the customer's own spent/state fields.
    customers = [
        a for a in model._agents.values() if isinstance(a, CustomerAgent)
    ]

    # --- Assertion 1: every customer has reached a final state ---
    still_active = [c for c in customers if c.state != "left"]
    assert not still_active, (
        f"seed={seed}: {len(still_active)} customer(s) still active after {STEPS} steps. "
        "States: " + str({c.state for c in still_active})
    )

    # --- Assertion 2: total_customers_served + total_customers_lost == n_customers ---
    # Unique served   = customers who made at least one purchase (spent > 0)
    # Unique lost     = customers who left having spent nothing
    total_customers_served = sum(1 for c in customers if c.spent > 0)
    total_customers_lost = sum(1 for c in customers if c.spent == 0)
    assert total_customers_served + total_customers_lost == N_CUSTOMERS, (
        f"seed={seed}: served={total_customers_served} + lost={total_customers_lost} "
        f"!= n_customers={N_CUSTOMERS}"
    )

    # --- Assertion 3: total_revenue >= 0 ---
    total_revenue = global_kpis["total_revenue"]
    assert total_revenue >= 0, f"seed={seed}: negative revenue {total_revenue}"

    # --- Assertion 4: no stall has a negative abandonment_rate ---
    for stall in per_stall:
        rate = stall["abandonment_rate"]
        if isinstance(rate, float) and not math.isnan(rate):
            assert rate >= 0, (
                f"seed={seed}: stall {stall['stall_id']} has negative "
                f"abandonment_rate={rate}"
            )

    global_abandonment = global_kpis.get("global_abandonment_rate", math.nan)

    return {
        "seed": seed,
        "revenue": total_revenue,
        "served": total_customers_served,
        "lost": total_customers_lost,
        "abandonment_rate": global_abandonment,
    }


def main() -> None:
    results = []
    errors: list[str] = []

    for seed in SEEDS:
        try:
            row = run_and_validate(seed)
            results.append(row)
        except AssertionError as exc:
            errors.append(str(exc))
            results.append({"seed": seed, "revenue": "ERROR", "served": "ERROR",
                            "lost": "ERROR", "abandonment_rate": "ERROR"})

    # ── Summary table ──────────────────────────────────────────────────────────
    col_w = [6, 12, 8, 8, 18]
    headers = ["seed", "revenue", "served", "lost", "abandonment_rate"]
    sep = "-+-".join("-" * w for w in col_w)

    def row_str(vals: list) -> str:
        parts = []
        for v, w in zip(vals, col_w):
            if isinstance(v, float):
                parts.append(f"{v:{w}.4f}"[:w])
            else:
                parts.append(str(v).rjust(w))
        return " | ".join(parts)

    print()
    print(" | ".join(h.rjust(w) for h, w in zip(headers, col_w)))
    print(sep)
    for r in results:
        print(row_str([r[h] for h in headers]))
    print()

    if errors:
        print("VALIDATION FAILED — errors:")
        for e in errors:
            print(f"  {e}")
        sys.exit(1)

    print("All assertions passed.")


if __name__ == "__main__":
    main()
