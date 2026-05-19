"""KPI computation for a completed MarketModel simulation."""
from __future__ import annotations

import ast
import math
from typing import TYPE_CHECKING, Any

import pandas as pd

if TYPE_CHECKING:
    from ..model.market import MarketModel

_PER_STALL_FIELDS = [
    "stall_id",
    "total_revenue",
    "customers_served",
    "customers_lost",
    "abandonment_rate",
    "avg_queue_length",
    "promotion_effectiveness",
    "visibility_score",
]

_GLOBAL_FIELDS = [
    "total_revenue",
    "total_customers_served",
    "total_customers_lost",
    "global_abandonment_rate",
    "avg_wait_time",
    "best_performing_stall_id",
    "worst_performing_stall_id",
    "peak_congestion_location",
]


def compute_kpis(model: "MarketModel") -> dict[str, Any]:
    """Compute per-stall and global KPIs from a completed MarketModel.

    Args:
        model: A MarketModel instance after at least one step has been run.

    Returns:
        A dict with two keys:
          ``"per_stall"`` — list of dicts, one entry per stall.
          ``"global"``    — single dict of market-wide metrics.

    Notes:
        ``avg_queue_length`` per stall is approximated as each stall's
        proportional share of the global average queue (visitor-weighted),
        because per-step per-stall queue lengths are not captured by the
        current datacollector.

        ``promotion_effectiveness`` is the ratio ``effective_price / price``
        (i.e. the discount factor) for sellers whose promotion is still active
        at the end of the simulation.  Returns ``nan`` when the promotion was
        not active at end of run, because time-series promotion state is not
        tracked in the datacollector.
    """
    from ..agents.customer import CustomerAgent

    stalls = list(model._stalls.values())
    sellers = list(model._sellers.values())

    if not stalls:
        return {"per_stall": [], "global": _empty_global_kpis()}

    n_stalls = len(stalls)
    all_total_visitors = sum(s.total_visitors for s in stalls)

    model_df = model.datacollector.get_model_vars_dataframe()
    global_avg_queue = (
        float(model_df["avg_queue_length"].mean())
        if not model_df.empty
        else 0.0
    )

    # ------------------------------------------------------------------ #
    # Per-stall KPIs                                                       #
    # ------------------------------------------------------------------ #
    per_stall: list[dict[str, Any]] = []
    for stall in stalls:
        seller = model.get_seller(stall.seller_id)
        if seller is None:
            continue

        served: int = seller.customers_served
        lost: int = stall.total_abandoned
        total: int = served + lost

        abandonment_rate = (lost / total) if total > 0 else math.nan

        # Visitor-weighted share of the global average queue depth.
        if all_total_visitors > 0 and stall.total_visitors > 0:
            visitor_share = stall.total_visitors / all_total_visitors
            avg_queue_length: float = global_avg_queue * n_stalls * visitor_share
        else:
            avg_queue_length = math.nan

        # Discount factor: effective_price / price while promo was active.
        if seller.promotion_active and seller.price > 0:
            promo_effectiveness: float = seller.effective_price / seller.price
        else:
            promo_effectiveness = math.nan

        per_stall.append(
            {
                "stall_id": stall.unique_id,
                "total_revenue": round(seller.revenue, 6),
                "customers_served": served,
                "customers_lost": lost,
                "abandonment_rate": abandonment_rate,
                "avg_queue_length": avg_queue_length,
                "promotion_effectiveness": promo_effectiveness,
                "visibility_score": stall.visibility,
            }
        )

    # ------------------------------------------------------------------ #
    # Global KPIs                                                          #
    # ------------------------------------------------------------------ #
    total_revenue = sum(s.revenue for s in sellers)
    total_served = sum(s.customers_served for s in sellers)
    total_lost = sum(
        1
        for a in model._agents.values()
        if isinstance(a, CustomerAgent) and a.state == "left"
    )
    total_in_funnel = total_served + total_lost
    global_abandonment_rate = (
        total_lost / total_in_funnel if total_in_funnel > 0 else math.nan
    )

    avg_wait_time = _compute_avg_wait_time(model)
    best_stall_id = _best_stall_by_revenue(model, stalls)
    worst_stall_id = _worst_stall_by_abandonment(model, stalls, min_visitors=5)
    peak_location = _peak_congestion_location(stalls)

    global_kpis: dict[str, Any] = {
        "total_revenue": round(total_revenue, 6),
        "total_customers_served": total_served,
        "total_customers_lost": total_lost,
        "global_abandonment_rate": global_abandonment_rate,
        "avg_wait_time": avg_wait_time,
        "best_performing_stall_id": best_stall_id,
        "worst_performing_stall_id": worst_stall_id,
        "peak_congestion_location": peak_location,
    }

    return {"per_stall": per_stall, "global": global_kpis}


# ------------------------------------------------------------------ #
# Export / import                                                       #
# ------------------------------------------------------------------ #

def export_to_csv(kpis: dict[str, Any], path: str) -> None:
    """Save KPI dicts produced by ``compute_kpis`` to two CSV files.

    Args:
        kpis: Return value of :func:`compute_kpis`.
        path: Base path (no extension).  Two files are created:
              ``<path>_per_stall.csv`` and ``<path>_global.csv``.
    """
    per_stall: list[dict[str, Any]] = kpis.get("per_stall", [])
    global_kpis: dict[str, Any] = kpis.get("global", {})

    per_stall_path = f"{path}_per_stall.csv"
    global_path = f"{path}_global.csv"

    stall_df = pd.DataFrame(per_stall) if per_stall else pd.DataFrame(columns=_PER_STALL_FIELDS)
    stall_df.to_csv(per_stall_path, index=False)

    # Tuples are not CSV-native; stringify peak_congestion_location explicitly.
    serialisable = {
        k: (str(v) if isinstance(v, tuple) else v)
        for k, v in global_kpis.items()
    }
    pd.DataFrame([serialisable]).to_csv(global_path, index=False)


def load_from_csv(path: str) -> dict[str, Any]:
    """Reload KPIs previously saved with :func:`export_to_csv`.

    Args:
        path: Base path passed to :func:`export_to_csv` (no extension).

    Returns:
        Dict with ``"per_stall"`` and ``"global"`` keys, matching the
        structure returned by :func:`compute_kpis`.
    """
    per_stall_path = f"{path}_per_stall.csv"
    global_path = f"{path}_global.csv"

    stall_df = pd.read_csv(per_stall_path)
    global_df = pd.read_csv(global_path)

    per_stall: list[dict[str, Any]] = stall_df.to_dict(orient="records")

    global_kpis: dict[str, Any] = global_df.iloc[0].to_dict() if not global_df.empty else {}

    # Restore tuple that was serialised as "(x, y)".
    loc = global_kpis.get("peak_congestion_location")
    if isinstance(loc, str) and loc.startswith("("):
        global_kpis["peak_congestion_location"] = ast.literal_eval(loc)

    # Integer columns that pandas may load as float.
    for col in ("total_customers_served", "total_customers_lost",
                "best_performing_stall_id", "worst_performing_stall_id"):
        val = global_kpis.get(col)
        if val is not None and not (isinstance(val, float) and math.isnan(val)):
            global_kpis[col] = int(val)

    return {"per_stall": per_stall, "global": global_kpis}


# ------------------------------------------------------------------ #
# Private helpers                                                       #
# ------------------------------------------------------------------ #

def _compute_avg_wait_time(model: "MarketModel") -> float:
    """Return mean steps customers spent in the ``'queued'`` state.

    Uses the per-agent, per-step state data from the datacollector, which is
    the most accurate source available without modifying the agent classes.
    Returns 0.0 if no customer ever queued; ``nan`` if the data is unavailable.
    """
    try:
        agent_df = model.datacollector.get_agent_vars_dataframe()
    except Exception:
        return math.nan

    if agent_df.empty:
        return math.nan

    # CustomerAgent rows: state is a string ("wandering", "queued", …).
    # SellerAgent rows: state is NaN (no state attr). StallAgent: same.
    customer_mask = agent_df["state"].notna()
    customer_df = agent_df[customer_mask]

    if customer_df.empty:
        return math.nan

    queued_df = customer_df[customer_df["state"] == "queued"]
    if queued_df.empty:
        return 0.0

    # Index is (Step, AgentID); count queued steps per agent.
    wait_per_customer = queued_df.groupby(level="AgentID").size()
    return float(wait_per_customer.mean())


def _best_stall_by_revenue(
    model: "MarketModel",
    stalls: list[Any],
) -> int | None:
    """Return the stall_id whose seller earned the highest total revenue."""
    best_id: int | None = None
    best_rev = -1.0
    for stall in stalls:
        seller = model.get_seller(stall.seller_id)
        if seller is not None and seller.revenue > best_rev:
            best_rev = seller.revenue
            best_id = stall.unique_id
    return best_id


def _worst_stall_by_abandonment(
    model: "MarketModel",
    stalls: list[Any],
    min_visitors: int = 5,
) -> int | None:
    """Return the stall_id with the highest abandonment rate (≥ ``min_visitors`` total)."""
    worst_id: int | None = None
    worst_rate = -1.0
    for stall in stalls:
        seller = model.get_seller(stall.seller_id)
        if seller is None:
            continue
        total = seller.customers_served + stall.total_abandoned
        if total < min_visitors:
            continue
        rate = stall.total_abandoned / total
        if rate > worst_rate:
            worst_rate = rate
            worst_id = stall.unique_id
    return worst_id


def _peak_congestion_location(stalls: list[Any]) -> tuple[int, int] | None:
    """Return the grid cell (stall location) with the highest cumulative visitor count."""
    if not stalls:
        return None
    peak = max(stalls, key=lambda s: s.total_visitors)
    return peak.location


def _empty_global_kpis() -> dict[str, Any]:
    """Return a zeroed global KPI dict for models with no stalls."""
    return {
        "total_revenue": 0.0,
        "total_customers_served": 0,
        "total_customers_lost": 0,
        "global_abandonment_rate": math.nan,
        "avg_wait_time": math.nan,
        "best_performing_stall_id": None,
        "worst_performing_stall_id": None,
        "peak_congestion_location": None,
    }
