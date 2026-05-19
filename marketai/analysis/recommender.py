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
            "issue": "Alta pérdida de clientes",
            "recommendation": (
                "Revisa los precios y la gestión de colas en todos los puestos — "
                "más del 35% de los clientes se van sin comprar."
            ),
            "metric_triggered": "global_abandonment_rate",
        })

    if not _nan(avg_wait) and avg_wait > 5:
        recs.append({
            "stall_id": None,
            "severity": "warning",
            "issue": "Tiempo de espera prolongado",
            "recommendation": (
                "Aumenta la velocidad de atención o habilita puntos de servicio adicionales "
                "para reducir el tiempo de espera promedio a menos de 5 pasos."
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
                "issue": "Cuello de botella en cola",
                "recommendation": (
                    "Contrata personal adicional o aumenta la velocidad de atención — "
                    "el alto abandono se agrava por una cola larga."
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
                "issue": "Sensibilidad al precio",
                "recommendation": (
                    "Prueba una reducción de precios del 10–15% o lanza una promoción por tiempo limitado — "
                    "los clientes se van a pesar de las colas cortas, lo que sugiere que el precio es el obstáculo."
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
                "issue": "Baja visibilidad",
                "recommendation": (
                    "Activa una promoción o mejora la señalización del puesto — "
                    "la baja visibilidad está limitando el flujo de clientes."
                ),
                "metric_triggered": "visibility_score",
            })

        # promo_eff is NaN when promotion was not active at end of run (see kpis.py).
        # A value < 0.8 means the discount exceeds 20% — potentially over-discounting.
        if not _nan(promo_eff) and promo_eff < 0.8:
            recs.append({
                "stall_id": sid,
                "severity": "tip",
                "issue": "Promoción poco efectiva",
                "recommendation": (
                    "Revisa el momento o la profundidad del descuento — la promoción actual "
                    "ofrece más del 20% de descuento pero puede no estar convirtiendo clientes de manera efectiva."
                ),
                "metric_triggered": "promotion_effectiveness",
            })

        if not _nan(served) and served == 0:
            recs.append({
                "stall_id": sid,
                "severity": "critical",
                "issue": "Sin ventas",
                "recommendation": (
                    "Revisa de inmediato el precio, la ubicación y el stock — "
                    "este puesto no ha atendido a ningún cliente."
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
            "## Recomendaciones\n\n"
            "_Sin problemas detectados — todos los KPIs están dentro de rangos aceptables._\n"
        )

    _LABEL = {"critical": "Crítico", "warning": "Advertencia", "tip": "Consejo"}

    counts = {s: sum(1 for r in recs if r.get("severity") == s) for s in _SEVERITY_ORDER}
    summary_parts = [
        f"{counts[s]} {_LABEL[s].lower()}"
        for s in ("critical", "warning", "tip")
        if counts[s] > 0
    ]

    lines: list[str] = [
        "## Recomendaciones",
        "",
        f"**{len(recs)} recomendación(es):** {', '.join(summary_parts)}.",
        "",
    ]

    for rec in recs:
        sid = rec.get("stall_id")
        scope = "Global" if sid is None else f"Puesto {sid}"
        severity = rec.get("severity", "tip")
        label = _LABEL.get(severity, severity.capitalize())

        lines.append(f"### [{label}] {scope} — {rec.get('issue', '')}")
        lines.append("")
        lines.append(f"**Activado por:** `{rec.get('metric_triggered', 'N/D')}`")
        lines.append("")
        lines.append(rec.get("recommendation", ""))
        lines.append("")
        lines.append("---")
        lines.append("")

    # Drop the trailing blank line after the final separator.
    while lines and lines[-1] == "":
        lines.pop()

    return "\n".join(lines) + "\n"
