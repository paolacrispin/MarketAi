"""Edge-case tests for MarketAI.

Run with:
    pytest tests/test_edge_cases.py -v
"""
from __future__ import annotations

import math
import sys
import os

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from marketai.model.market import MarketModel
from marketai.agents.customer import CustomerAgent
from marketai.analysis.kpis import compute_kpis
from marketai.analysis.recommender import (
    generate_recommendations,
    recommendations_to_markdown,
)

# ── Helpers ────────────────────────────────────────────────────────────────────

def _run(n_customers: int, n_stalls: int, steps: int = 200, seed: int = 42,
         grid: int = 8) -> tuple[MarketModel, dict]:
    model = MarketModel(
        n_customers=n_customers,
        n_stalls=n_stalls,
        grid_width=grid,
        grid_height=grid,
        seed=seed,
    )
    model.run_simulation(steps)
    kpis = compute_kpis(model)
    return model, kpis


# ── Tests ──────────────────────────────────────────────────────────────────────

class TestSingleStallMarket:
    """n_stalls=1: the model must run without errors and produce valid KPIs."""

    def test_runs_without_error(self):
        _run(n_customers=20, n_stalls=1)

    def test_exactly_one_stall_in_kpis(self):
        _, kpis = _run(n_customers=20, n_stalls=1)
        assert len(kpis["per_stall"]) == 1

    def test_revenue_non_negative(self):
        _, kpis = _run(n_customers=20, n_stalls=1)
        assert kpis["global"]["total_revenue"] >= 0

    def test_all_customers_resolve(self):
        model, _ = _run(n_customers=20, n_stalls=1, steps=300)
        customers = [a for a in model._agents.values() if isinstance(a, CustomerAgent)]
        assert all(c.state == "left" for c in customers)


class TestSingleCustomer:
    """n_customers=1: the model must handle a lone customer without crashing."""

    def test_runs_without_error(self):
        _run(n_customers=1, n_stalls=3)

    def test_one_customer_in_model(self):
        model, _ = _run(n_customers=1, n_stalls=3)
        customers = [a for a in model._agents.values() if isinstance(a, CustomerAgent)]
        assert len(customers) == 1

    def test_revenue_non_negative(self):
        _, kpis = _run(n_customers=1, n_stalls=3)
        assert kpis["global"]["total_revenue"] >= 0

    def test_customer_resolves(self):
        model, _ = _run(n_customers=1, n_stalls=3, steps=200)
        customers = [a for a in model._agents.values() if isinstance(a, CustomerAgent)]
        assert customers[0].state == "left"


class TestAllStockZero:
    """All sellers start with stock=0: revenue must be 0 and abandonment 100%."""

    @pytest.fixture
    def model_and_kpis(self):
        model = MarketModel(
            n_customers=20, n_stalls=5,
            grid_width=8, grid_height=8, seed=7,
        )
        for seller in model._sellers.values():
            seller.stock = 0
        model.run_simulation(300)
        kpis = compute_kpis(model)
        return model, kpis

    def test_zero_revenue(self, model_and_kpis):
        _, kpis = model_and_kpis
        assert kpis["global"]["total_revenue"] == 0.0

    def test_full_abandonment_rate(self, model_and_kpis):
        _, kpis = model_and_kpis
        rate = kpis["global"]["global_abandonment_rate"]
        assert not math.isnan(rate), "abandonment rate should not be NaN"
        assert rate == pytest.approx(1.0), f"expected 100% abandonment, got {rate:.2%}"

    def test_no_customer_served(self, model_and_kpis):
        _, kpis = model_and_kpis
        assert kpis["global"]["total_customers_served"] == 0

    def test_all_customers_eventually_leave(self, model_and_kpis):
        model, _ = model_and_kpis
        customers = [a for a in model._agents.values() if isinstance(a, CustomerAgent)]
        assert all(c.state == "left" for c in customers)


class TestRecommenderCriticalAlert:
    """Recommender must flag a critical issue when global_abandonment_rate >= 0.35."""

    def test_critical_recommendation_on_high_abandonment(self):
        global_kpis = {
            "global_abandonment_rate": 0.5,
            "avg_wait_time": float("nan"),
        }
        recs = generate_recommendations(global_kpis, [])
        critical = [r for r in recs if r["severity"] == "critical"]
        assert len(critical) >= 1, (
            "Expected at least one critical recommendation when "
            "global_abandonment_rate=0.5, got none."
        )

    def test_critical_metric_triggered_is_abandonment(self):
        global_kpis = {"global_abandonment_rate": 0.5, "avg_wait_time": None}
        recs = generate_recommendations(global_kpis, [])
        critical = [r for r in recs if r["severity"] == "critical"]
        assert any(
            r["metric_triggered"] == "global_abandonment_rate" for r in critical
        )

    def test_no_critical_below_threshold(self):
        global_kpis = {"global_abandonment_rate": 0.20, "avg_wait_time": None}
        recs = generate_recommendations(global_kpis, [])
        global_critical = [
            r for r in recs
            if r["severity"] == "critical" and r["stall_id"] is None
        ]
        assert len(global_critical) == 0


class TestRecommendationsToMarkdown:
    """recommendations_to_markdown() must always return a non-empty string."""

    def test_non_empty_with_recommendations(self):
        global_kpis = {"global_abandonment_rate": 0.5, "avg_wait_time": None}
        recs = generate_recommendations(global_kpis, [])
        md = recommendations_to_markdown(recs)
        assert isinstance(md, str)
        assert len(md.strip()) > 0

    def test_non_empty_with_no_recommendations(self):
        md = recommendations_to_markdown([])
        assert isinstance(md, str)
        assert len(md.strip()) > 0

    def test_contains_markdown_heading(self):
        md = recommendations_to_markdown([])
        assert md.startswith("## Recommendations")

    def test_contains_severity_label_when_recs_present(self):
        global_kpis = {"global_abandonment_rate": 0.5, "avg_wait_time": None}
        recs = generate_recommendations(global_kpis, [])
        md = recommendations_to_markdown(recs)
        assert "[Critical]" in md
