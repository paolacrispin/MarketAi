"""Rule-based recommendation engine for MarketAI simulation output."""
from __future__ import annotations

import math

_SEVERITY_ORDER: dict[str, int] = {"critical": 0, "warning": 1, "tip": 2}


def _nan(value: object) -> bool:
    """True if value is None or float NaN (kpis.py emits NaN for missing data)."""
    if value is None:
        return True
    if isinstance(value, float):
        return math.isnan(value)
    return False


def generate_recommendations(
    global_kpis: dict,
    stall_kpis: list[dict],
) -> list[dict]:
    """Apply rule-based logic to KPI data and return recommendation objects.

    Args:
        global_kpis: Market-wide dict from compute_kpis()["global"].
        stall_kpis:  Per-stall list from compute_kpis()["per_stall"].

    Returns:
        List of dicts, each with keys:
        ``stall_id``, ``severity``, ``issue``, ``recommendation``,
        ``metric_triggered``.
    """
    recs: list[dict] = []

    # ------------------------------------------------------------------ #
    # Global rules                                                          #
    # ------------------------------------------------------------------ #
    g_abandonment = global_kpis.get("global_abandonment_rate")
    avg_wait = global_kpis.get("avg_wait_time")

    if not _nan(g_abandonment) and g_abandonment > 0.35:
        recs.append({
            "stall_id": None,
            "severity": "critical",
            "issue": "High customer loss",
            "recommendation": (
                "Review pricing and queue management across all stalls — "
                "more than 35% of customers are leaving without buying."
            ),
            "metric_triggered": "global_abandonment_rate",
        })

    if not _nan(avg_wait) and avg_wait > 5:
        recs.append({
            "stall_id": None,
            "severity": "warning",
            "issue": "Long average wait",
            "recommendation": (
                "Increase service speed or open additional service points "
                "to reduce average customer wait time below 5 steps."
            ),
            "metric_triggered": "avg_wait_time",
        })

    # ------------------------------------------------------------------ #
    # Per-stall rules                                                       #
    # ------------------------------------------------------------------ #
    for stall in stall_kpis:
        sid = stall.get("stall_id")
        abandonment = stall.get("abandonment_rate")
        queue_len = stall.get("avg_queue_length")
        visibility = stall.get("visibility_score")
        served = stall.get("customers_served")
        promo_eff = stall.get("promotion_effectiveness")

        # Abandonment rules are mutually exclusive: bottleneck vs. price sensitivity.
        if (
            not _nan(abandonment) and abandonment > 0.40
            and not _nan(queue_len) and queue_len > 4
        ):
            recs.append({
                "stall_id": sid,
                "severity": "critical",
                "issue": "Queue bottleneck",
                "recommendation": (
                    "Hire additional staff or increase service speed — "
                    "high abandonment is compounded by a long queue."
                ),
                "metric_triggered": "abandonment_rate",
            })
        elif (
            not _nan(abandonment) and abandonment > 0.30
            and not _nan(queue_len) and queue_len <= 2
        ):
            recs.append({
                "stall_id": sid,
                "severity": "warning",
                "issue": "Price sensitivity",
                "recommendation": (
                    "Test a 10–15% price reduction or run a limited-time "
                    "promotion — customers are leaving despite short queues, "
                    "suggesting price is the deterrent."
                ),
                "metric_triggered": "abandonment_rate",
            })

        if (
            not _nan(visibility) and visibility < 0.3
            and not _nan(served) and served < 10
        ):
            recs.append({
                "stall_id": sid,
                "severity": "warning",
                "issue": "Low visibility",
                "recommendation": (
                    "Activate a promotion or improve stall signage — "
                    "low visibility is limiting foot traffic."
                ),
                "metric_triggered": "visibility_score",
            })

        # promo_eff is NaN when promotion was not active at end of run (see kpis.py).
        # A value < 0.8 means the discount exceeds 20% — potentially over-discounting.
        if not _nan(promo_eff) and promo_eff < 0.8:
            recs.append({
                "stall_id": sid,
                "severity": "tip",
                "issue": "Ineffective promotion",
                "recommendation": (
                    "Review discount timing or depth — the current promotion "
                    "offers more than 20% off but may not be converting customers effectively."
                ),
                "metric_triggered": "promotion_effectiveness",
            })

        if not _nan(served) and served == 0:
            recs.append({
                "stall_id": sid,
                "severity": "critical",
                "issue": "No sales",
                "recommendation": (
                    "Immediately review price, location, and stock — "
                    "this stall has not served a single customer."
                ),
                "metric_triggered": "customers_served",
            })

    return recs


def prioritize_recommendations(recs: list[dict]) -> list[dict]:
    """Sort recommendations: critical first, then warning, then tip.

    Within the same severity, global recommendations (stall_id=None) are
    listed before per-stall ones; stalls are ordered by ascending stall_id.

    Args:
        recs: List returned by generate_recommendations().

    Returns:
        New sorted list; the original is not mutated.
    """
    def _key(rec: dict) -> tuple:
        severity_rank = _SEVERITY_ORDER.get(rec.get("severity", "tip"), 2)
        sid = rec.get("stall_id")
        stall_rank = -1 if sid is None else int(sid)
        return (severity_rank, stall_rank)

    return sorted(recs, key=_key)


def recommendations_to_markdown(recs: list[dict]) -> str:
    """Format a recommendation list as a Markdown report.

    Args:
        recs: List of recommendation dicts (ideally already prioritized).

    Returns:
        Multi-line Markdown string. Returns a clean no-issues message when
        ``recs`` is empty.
    """
    if not recs:
        return (
            "## Recommendations\n\n"
            "_No issues detected — all KPIs within acceptable ranges._\n"
        )

    _LABEL = {"critical": "Critical", "warning": "Warning", "tip": "Tip"}

    counts = {s: sum(1 for r in recs if r.get("severity") == s) for s in _SEVERITY_ORDER}
    summary_parts = [
        f"{counts[s]} {_LABEL[s].lower()}"
        for s in ("critical", "warning", "tip")
        if counts[s] > 0
    ]

    lines: list[str] = [
        "## Recommendations",
        "",
        f"**{len(recs)} recommendation(s):** {', '.join(summary_parts)}.",
        "",
    ]

    for rec in recs:
        sid = rec.get("stall_id")
        scope = "Global" if sid is None else f"Stall {sid}"
        severity = rec.get("severity", "tip")
        label = _LABEL.get(severity, severity.capitalize())

        lines.append(f"### [{label}] {scope} — {rec.get('issue', '')}")
        lines.append("")
        lines.append(f"**Triggered by:** `{rec.get('metric_triggered', 'N/A')}`")
        lines.append("")
        lines.append(rec.get("recommendation", ""))
        lines.append("")
        lines.append("---")
        lines.append("")

    # Drop the trailing blank line after the final separator.
    while lines and lines[-1] == "":
        lines.pop()

    return "\n".join(lines) + "\n"
