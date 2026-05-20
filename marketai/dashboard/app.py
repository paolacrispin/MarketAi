"""Streamlit dashboard for the MarketAI simulation."""
from __future__ import annotations

import math
import sys
import os

# Support both `streamlit run marketai/dashboard/app.py` (no package install)
# and `python -m streamlit run ...` with an installed package.
try:
    from ..model.market import MarketModel
    from ..analysis.kpis import compute_kpis
    from ..analysis.recommender import generate_recommendations, prioritize_recommendations
except ImportError:
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
    from marketai.model.market import MarketModel
    from marketai.analysis.kpis import compute_kpis
    from marketai.analysis.recommender import (
        generate_recommendations,
        prioritize_recommendations,
    )

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D as _Line2D
import pandas as pd
import streamlit as st


# ── Constants ──────────────────────────────────────────────────────────────────

_BASELINE = dict(n_customers=150, n_stalls=10, grid_width=20, grid_height=20,
                 seed=0, steps=200)

_SEVERITY_ICON = {"critical": "🔴", "warning": "🟡", "tip": "💡"}
_SEVERITY_LABEL = {"critical": "CRÍTICO", "warning": "ADVERTENCIA", "tip": "CONSEJO"}


# ── Page config (must be first Streamlit call) ─────────────────────────────────

st.set_page_config(page_title="MarketAI Panel", page_icon="🏪", layout="wide")


# ── Simulation helpers ─────────────────────────────────────────────────────────

def _run_model_ext(
    n_customers: int,
    n_stalls: int,
    grid_width: int,
    grid_height: int,
    seed: int,
    steps: int,
    all_promos: bool = False,
    promo_discount_rate: float | None = None,
    price_reduction_pct: float = 0.0,
    extra_staff: bool = False,
    perception_radius: int = 7,
) -> tuple[pd.DataFrame, dict, list[dict], MarketModel]:
    """Build model with optional scenario modifiers, run, and return results + model."""
    model = MarketModel(
        n_customers=n_customers,
        n_stalls=n_stalls,
        grid_width=grid_width,
        grid_height=grid_height,
        seed=seed,
        perception_radius=perception_radius,
    )
    for seller in model._sellers.values():
        if price_reduction_pct > 0:
            seller.price *= 1.0 - price_reduction_pct / 100.0
        if all_promos:
            seller.promotion_active = True
            if promo_discount_rate is not None:
                seller.discount_rate = promo_discount_rate
        if extra_staff:
            seller.service_speed *= 1.5

    model_df = model.run_simulation(steps)
    kpis = compute_kpis(model)
    recs = prioritize_recommendations(
        generate_recommendations(kpis["global"], kpis["per_stall"])
    )
    return model_df, kpis, recs, model


def _run_model(
    n_customers: int,
    n_stalls: int,
    grid_width: int,
    grid_height: int,
    seed: int,
    steps: int,
    all_promos: bool = False,
    perception_radius: int = 7,
) -> tuple[pd.DataFrame, dict, list[dict]]:
    """Build model, optionally force all promotions on, run, and return results."""
    model_df, kpis, recs, _ = _run_model_ext(
        n_customers, n_stalls, grid_width, grid_height, seed, steps,
        all_promos=all_promos,
        perception_radius=perception_radius,
    )
    return model_df, kpis, recs


@st.cache_data(show_spinner=False)
def _cached_baseline_global_kpis() -> dict:
    """Run the fixed baseline once per process and cache the global KPIs."""
    b = _BASELINE
    _, kpis, _ = _run_model(
        b["n_customers"], b["n_stalls"], b["grid_width"],
        b["grid_height"], b["seed"], b["steps"],
    )
    return kpis["global"]


# ── Delta formatting ───────────────────────────────────────────────────────────

def _delta_str(current, baseline, key: str) -> str | None:
    """Return a sign-first delta string suitable for st.metric(), or None."""
    if current is None or baseline is None:
        return None
    if isinstance(current, float) and math.isnan(current):
        return None
    if isinstance(baseline, float) and math.isnan(baseline):
        return None
    diff = current - baseline
    if key == "total_revenue":
        sign = "+" if diff >= 0 else "-"
        return f"{sign}${abs(diff):,.2f}"
    if key == "global_abandonment_rate":
        return f"{diff:+.1%}"
    return f"{diff:+,.0f}"


# ── Section A: Global KPI cards ────────────────────────────────────────────────

def render_global_kpis(g: dict, baseline: dict) -> None:
    st.subheader("KPIs Globales")
    c1, c2, c3, c4 = st.columns(4)

    rate = g.get("global_abandonment_rate", float("nan"))
    rate_str = (
        "N/D" if (isinstance(rate, float) and math.isnan(rate)) else f"{rate:.1%}"
    )

    with c1:
        st.metric(
            "Ingresos Totales",
            f"${g.get('total_revenue', 0):,.2f}",
            delta=_delta_str(g.get("total_revenue"), baseline.get("total_revenue"), "total_revenue"),
        )
    with c2:
        st.metric(
            "Clientes Atendidos",
            f"{g.get('total_customers_served', 0):,}",
            delta=_delta_str(
                g.get("total_customers_served"),
                baseline.get("total_customers_served"),
                "total_customers_served",
            ),
        )
    with c3:
        st.metric(
            "Clientes Perdidos",
            f"{g.get('total_customers_lost', 0):,}",
            delta=_delta_str(
                g.get("total_customers_lost"),
                baseline.get("total_customers_lost"),
                "total_customers_lost",
            ),
            delta_color="inverse",
        )
    with c4:
        st.metric(
            "Tasa de Abandono",
            rate_str,
            delta=_delta_str(
                g.get("global_abandonment_rate"),
                baseline.get("global_abandonment_rate"),
                "global_abandonment_rate",
            ),
            delta_color="inverse",
        )


# ── Section B: Time-series chart ───────────────────────────────────────────────

def render_timeseries(model_df: pd.DataFrame) -> None:
    st.subheader("Serie de Tiempo de Simulación")
    if model_df.empty:
        st.info("Sin datos de serie de tiempo.")
        return
    chart_df = model_df[["total_sales", "total_customers_lost"]].rename(
        columns={"total_sales": "Ingresos Totales", "total_customers_lost": "Clientes Perdidos"}
    )
    st.line_chart(chart_df)


# ── Section C: Stall performance table ────────────────────────────────────────

def _style_abandonment(val: object) -> str:
    if not isinstance(val, float) or math.isnan(val):
        return ""
    if val > 0.3:
        return "background-color: #ffcccc"
    if val < 0.1:
        return "background-color: #ccffcc"
    return ""


_COL_ES = {
    "stall_id":               "ID Puesto",
    "total_revenue":          "Ingresos Totales",
    "customers_served":       "Clientes Atendidos",
    "customers_lost":         "Clientes Perdidos",
    "abandonment_rate":       "Tasa de Abandono",
    "avg_queue_length":       "Cola Promedio",
    "promotion_effectiveness": "Efectividad Promoción",
    "visibility_score":       "Visibilidad",
}


def render_stall_table(per_stall: list[dict]) -> None:
    st.subheader("Rendimiento por Puesto")
    if not per_stall:
        st.info("Sin datos de puestos.")
        return
    df = pd.DataFrame(per_stall).rename(columns=_COL_ES)
    styled = df.style.map(_style_abandonment, subset=["Tasa de Abandono"])
    st.dataframe(styled, use_container_width=True)

    csv_bytes = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Descargar KPIs por Puesto en CSV",
        data=csv_bytes,
        file_name="kpis_por_puesto.csv",
        mime="text/csv",
    )


# ── Section D: AI Recommendations ─────────────────────────────────────────────

def render_recommendations(recs: list[dict]) -> None:
    st.subheader("Recomendaciones de IA")
    if not recs:
        st.success("Sin problemas detectados — todos los KPIs están dentro de rangos aceptables.")
        return

    counts = {s: sum(1 for r in recs if r.get("severity") == s)
              for s in ("critical", "warning", "tip")}
    label_es = {"critical": "crítico", "warning": "advertencia", "tip": "consejo"}
    parts = [f"{counts[s]} {label_es[s]}" for s in ("critical", "warning", "tip") if counts[s]]
    st.caption(f"{len(recs)} recomendación(es): {', '.join(parts)}")

    for rec in recs:
        severity = rec.get("severity", "tip")
        icon = _SEVERITY_ICON.get(severity, "💡")
        label = _SEVERITY_LABEL.get(severity, severity.upper())
        sid = rec.get("stall_id")
        scope = "Global" if sid is None else f"Puesto {sid}"
        header = f"{icon} [{label}] {scope} — {rec.get('issue', '')}"
        with st.expander(header):
            st.write(f"**Métrica activada:** `{rec.get('metric_triggered', 'N/D')}`")
            st.write(rec.get("recommendation", ""))


# ── Section E: Scenario comparison ────────────────────────────────────────────

def render_scenario_comparison(g_base: dict, g_promo: dict) -> None:
    st.subheader("Comparación de Escenarios: Base vs. Promociones Activas")

    metrics = [
        ("Ingresos Totales",    "total_revenue",            lambda v: f"${v:,.2f}",  False),
        ("Clientes Atendidos",  "total_customers_served",   lambda v: f"{v:,}",       False),
        ("Clientes Perdidos",   "total_customers_lost",     lambda v: f"{v:,}",       True),
        ("Tasa de Abandono",    "global_abandonment_rate",
         lambda v: "N/D" if (isinstance(v, float) and math.isnan(v)) else f"{v:.1%}", True),
    ]

    col_base, col_promo = st.columns(2)

    with col_base:
        st.markdown("**Escenario Base**")
        for label, key, fmt, _ in metrics:
            st.metric(label, fmt(g_base.get(key, 0)))

    with col_promo:
        st.markdown("**Promociones Activas**")
        for label, key, fmt, inverse in metrics:
            base_val = g_base.get(key, 0)
            promo_val = g_promo.get(key, 0)
            st.metric(
                label,
                fmt(promo_val),
                delta=_delta_str(promo_val, base_val, key),
                delta_color="inverse" if inverse else "normal",
            )


# ── Section F: Scenario Analysis helpers ──────────────────────────────────────

def _pct_change(new_val: float, base_val: float) -> tuple[float, str]:
    """Return (abs_pct, direction_word) for a plain-language conclusion."""
    if not base_val:
        return 0.0, "unchanged"
    pct = (new_val - base_val) / abs(base_val) * 100.0
    return abs(pct), "increased" if pct >= 0 else "decreased"


def render_scenario_kpi_comparison(label: str, g_base: dict, g_sc: dict) -> None:
    metrics = [
        ("Ingresos",         "total_revenue",          lambda v: f"${v:,.2f}", False),
        ("Clientes Atendidos", "total_customers_served", lambda v: f"{v:,}",   False),
        ("Clientes Perdidos",  "total_customers_lost",   lambda v: f"{v:,}",   True),
        ("Tasa de Abandono", "global_abandonment_rate",
         lambda v: "N/D" if (isinstance(v, float) and math.isnan(v)) else f"{v:.1%}", True),
    ]
    col_base, col_sc = st.columns(2)
    with col_base:
        st.markdown("**Línea Base**")
        for lbl, key, fmt, _ in metrics:
            st.metric(lbl, fmt(g_base.get(key, 0)))
    with col_sc:
        st.markdown(f"**{label}**")
        for lbl, key, fmt, inverse in metrics:
            st.metric(
                lbl,
                fmt(g_sc.get(key, 0)),
                delta=_delta_str(g_sc.get(key, 0), g_base.get(key, 0), key),
                delta_color="inverse" if inverse else "normal",
            )


def render_location_heatmap(
    stall_data: list[dict], grid_width: int, grid_height: int
) -> None:
    # Build distance-weighted traffic grid using numpy broadcasting
    gx_idx = np.arange(grid_width)
    gy_idx = np.arange(grid_height)
    gx_grid, gy_grid = np.meshgrid(gx_idx, gy_idx)  # shape (H, W)

    traffic = np.zeros((grid_height, grid_width))
    stall_positions: set[tuple[int, int]] = set()

    for stall in stall_data:
        sx, sy = stall["location"]
        stall_positions.add((sx, sy))
        visitors = stall["total_visitors"]
        d = np.maximum(1, np.abs(gx_grid - sx) + np.abs(gy_grid - sy))
        traffic += visitors / d

    # Top-3 empty cells by weighted traffic
    candidates: list[tuple[float, int, int]] = [
        (float(traffic[gy, gx]), gx, gy)
        for gx in range(grid_width)
        for gy in range(grid_height)
        if (gx, gy) not in stall_positions
    ]
    candidates.sort(reverse=True)
    top3 = [(gx, gy) for _, gx, gy in candidates[:3]]

    fig, ax = plt.subplots(figsize=(10, 7))
    im = ax.imshow(
        traffic, origin="lower", cmap="YlOrRd", aspect="auto",
        extent=[-0.5, grid_width - 0.5, -0.5, grid_height - 0.5],
    )
    plt.colorbar(im, ax=ax, label="Tráfico de Clientes Ponderado")

    for stall in stall_data:
        sx, sy = stall["location"]
        ax.plot(sx, sy, "bs", markersize=10, markeredgecolor="navy", zorder=3)

    for i, (gx, gy) in enumerate(top3):
        ax.plot(gx, gy, "g*", markersize=18, zorder=4)
        ax.annotate(
            f"Ubicación recomendada {i + 1}",
            (gx, gy),
            textcoords="offset points",
            xytext=(8, 4),
            fontsize=9,
            fontweight="bold",
            color="darkgreen",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.7),
        )

    legend_handles = [
        _Line2D([0], [0], marker="s", color="w", markerfacecolor="royalblue",
                markersize=10, label="Puesto existente"),
        _Line2D([0], [0], marker="*", color="w", markerfacecolor="green",
                markersize=14, label="Ubicación recomendada"),
    ]
    ax.legend(handles=legend_handles, loc="upper right")
    ax.set_title("Mapa de Calor de Tráfico — Mejores Ubicaciones para un Nuevo Puesto", fontsize=12)
    ax.set_xlabel("Cuadrícula X")
    ax.set_ylabel("Cuadrícula Y")
    ax.set_xlim(-0.5, grid_width - 0.5)
    ax.set_ylim(-0.5, grid_height - 0.5)

    st.pyplot(fig)
    plt.close(fig)


# ── Sidebar ────────────────────────────────────────────────────────────────────

def sidebar_params() -> tuple[dict, bool, dict]:
    st.sidebar.title("Parámetros de Simulación")
    params = {
        "n_customers":        st.sidebar.slider("Clientes",                    50,  500, 150),
        "n_stalls":           st.sidebar.slider("Puestos",                      5,   30,  10),
        "steps":              st.sidebar.slider("Pasos de Simulación",         50,  500, 200),
        "grid_width":         st.sidebar.slider("Ancho de Cuadrícula",         10,   40,  20),
        "grid_height":        st.sidebar.slider("Alto de Cuadrícula",          10,   40,  20),
        "perception_radius":  st.sidebar.slider("Radio de Percepción (celdas)", 3,   20,   7),
        "seed":               st.sidebar.number_input("Semilla Aleatoria", value=42, step=1),
    }
    run = st.sidebar.button("Ejecutar Simulación", type="primary", use_container_width=True)

    # ── Scenario Analysis ──────────────────────────────────────────────────────
    st.sidebar.divider()
    st.sidebar.header("Análisis de Escenarios")

    scenarios: dict = {}

    # Escenario 1 — Reducción de precio
    sc1 = st.sidebar.checkbox("Probar reducción de precio")
    scenarios["price_reduction"] = sc1
    if sc1:
        scenarios["price_reduction_pct"] = st.sidebar.slider(
            "Reducción de precio (%)", 5, 30, 15, key="sc1_pct"
        )
    else:
        scenarios["price_reduction_pct"] = 15

    # Escenario 2 — Promociones
    sc2 = st.sidebar.checkbox("Activar promociones en todos los puestos")
    scenarios["promotions"] = sc2
    if sc2:
        scenarios["discount_rate"] = st.sidebar.slider(
            "Tasa de descuento (%)", 5, 40, 20, key="sc2_disc"
        )
    else:
        scenarios["discount_rate"] = 20

    # Escenario 3 — Personal adicional
    scenarios["extra_staff"] = st.sidebar.checkbox(
        "Contratar personal adicional (mayor velocidad de atención)"
    )

    # Escenario 4 — Mejor ubicación
    scenarios["best_location"] = st.sidebar.checkbox(
        "Encontrar mejor ubicación para nuevo puesto"
    )

    return params, run, scenarios


# ── Main ───────────────────────────────────────────────────────────────────────

def main() -> None:
    st.title("🏪 Panel de Simulación MarketAI")

    params, run_clicked, scenarios = sidebar_params()

    if run_clicked:
        with st.spinner("Ejecutando simulación…"):
            model_df, kpis, recs, base_model = _run_model_ext(
                n_customers=params["n_customers"],
                n_stalls=params["n_stalls"],
                grid_width=params["grid_width"],
                grid_height=params["grid_height"],
                seed=int(params["seed"]),
                steps=params["steps"],
                perception_radius=params["perception_radius"],
            )
        st.session_state["model_df"] = model_df
        st.session_state["kpis"] = kpis
        st.session_state["recs"] = recs
        st.session_state["params"] = params
        st.session_state["scenarios"] = scenarios
        st.session_state.pop("promo_kpis", None)

        # Snapshot stall visitor data for Scenario 4 heatmap
        st.session_state["sc4_stall_data"] = [
            {"location": stall.location, "total_visitors": stall.total_visitors}
            for stall in base_model._stalls.values()
        ]

        # Clear stale scenario results before (re-)running active ones
        for key in ("sc1_kpis", "sc2_kpis", "sc3_kpis"):
            st.session_state.pop(key, None)

        if scenarios.get("price_reduction"):
            with st.spinner("Ejecutando Escenario 1: reducción de precio…"):
                _, sc1_kpis, _, _ = _run_model_ext(
                    n_customers=params["n_customers"],
                    n_stalls=params["n_stalls"],
                    grid_width=params["grid_width"],
                    grid_height=params["grid_height"],
                    seed=int(params["seed"]),
                    steps=params["steps"],
                    price_reduction_pct=float(scenarios["price_reduction_pct"]),
                    perception_radius=params["perception_radius"],
                )
            st.session_state["sc1_kpis"] = sc1_kpis["global"]

        if scenarios.get("promotions"):
            with st.spinner("Ejecutando Escenario 2: promociones…"):
                _, sc2_kpis, _, _ = _run_model_ext(
                    n_customers=params["n_customers"],
                    n_stalls=params["n_stalls"],
                    grid_width=params["grid_width"],
                    grid_height=params["grid_height"],
                    seed=int(params["seed"]),
                    steps=params["steps"],
                    all_promos=True,
                    promo_discount_rate=scenarios["discount_rate"] / 100.0,
                    perception_radius=params["perception_radius"],
                )
            st.session_state["sc2_kpis"] = sc2_kpis["global"]

        if scenarios.get("extra_staff"):
            with st.spinner("Ejecutando Escenario 3: personal adicional…"):
                _, sc3_kpis, _, _ = _run_model_ext(
                    n_customers=params["n_customers"],
                    n_stalls=params["n_stalls"],
                    grid_width=params["grid_width"],
                    grid_height=params["grid_height"],
                    seed=int(params["seed"]),
                    steps=params["steps"],
                    extra_staff=True,
                    perception_radius=params["perception_radius"],
                )
            st.session_state["sc3_kpis"] = sc3_kpis["global"]

    if "kpis" not in st.session_state:
        st.info("Configure los parámetros en la barra lateral y haga clic en **Ejecutar Simulación**.")
        return

    model_df: pd.DataFrame = st.session_state["model_df"]
    kpis: dict = st.session_state["kpis"]
    recs: list[dict] = st.session_state["recs"]
    saved_params: dict = st.session_state["params"]

    with st.spinner("Cargando línea base…"):
        baseline = _cached_baseline_global_kpis()

    # A — KPIs Globales
    render_global_kpis(kpis["global"], baseline)

    st.divider()

    # B — Serie de tiempo
    render_timeseries(model_df)

    st.divider()

    # C — Tabla por puesto + descarga
    render_stall_table(kpis["per_stall"])

    st.divider()

    # D — Recomendaciones
    render_recommendations(recs)

    st.divider()

    # E — Comparación de escenarios (existing functionality preserved)
    st.subheader("Comparación de Escenarios")
    if st.button("Comparar con promociones activas"):
        with st.spinner("Ejecutando escenario de promociones…"):
            _, promo_kpis, _ = _run_model(
                n_customers=saved_params["n_customers"],
                n_stalls=saved_params["n_stalls"],
                grid_width=saved_params["grid_width"],
                grid_height=saved_params["grid_height"],
                seed=int(saved_params["seed"]),
                steps=saved_params["steps"],
                all_promos=True,
                perception_radius=saved_params["perception_radius"],
            )
        st.session_state["promo_kpis"] = promo_kpis["global"]

    if "promo_kpis" in st.session_state:
        render_scenario_comparison(kpis["global"], st.session_state["promo_kpis"])

    # F — Scenario Analysis
    saved_scenarios: dict = st.session_state.get("scenarios", {})
    has_active = any(
        saved_scenarios.get(k)
        for k in ("price_reduction", "promotions", "extra_staff", "best_location")
    )

    if has_active:
        st.divider()
        st.header("Análisis de Escenarios")
        base_g = kpis["global"]

        # Escenario 1 — Reducción de precio
        if "sc1_kpis" in st.session_state:
            pct = saved_scenarios.get("price_reduction_pct", 15)
            st.subheader(f"Escenario 1 — Reducción de Precio ({pct}%)")
            sc1_g = st.session_state["sc1_kpis"]
            render_scenario_kpi_comparison("Con Reducción de Precio", base_g, sc1_g)
            rev_abs, rev_dir = _pct_change(sc1_g.get("total_revenue", 0), base_g.get("total_revenue", 0))
            lost_abs, lost_dir = _pct_change(sc1_g.get("total_customers_lost", 0), base_g.get("total_customers_lost", 0))
            rev_word = "aumentó" if rev_dir == "increased" else "disminuyó"
            lost_word = "aumentó" if lost_dir == "increased" else "disminuyó"
            st.info(
                f"Reducir el precio un {pct}% {rev_word} los ingresos un {rev_abs:.1f}%"
                f" y {lost_word} la pérdida de clientes un {lost_abs:.1f}%."
            )

        # Escenario 2 — Promociones
        if "sc2_kpis" in st.session_state:
            disc = saved_scenarios.get("discount_rate", 20)
            st.subheader(f"Escenario 2 — Promociones ({disc}% de descuento en todos los puestos)")
            sc2_g = st.session_state["sc2_kpis"]
            render_scenario_kpi_comparison("Con Promociones", base_g, sc2_g)
            rev_abs, rev_dir = _pct_change(sc2_g.get("total_revenue", 0), base_g.get("total_revenue", 0))
            served_abs, served_dir = _pct_change(
                sc2_g.get("total_customers_served", 0),
                base_g.get("total_customers_served", 0),
            )
            rev_word = "aumentó" if rev_dir == "increased" else "disminuyó"
            served_word = "aumentó" if served_dir == "increased" else "disminuyó"
            st.info(
                f"Activar promociones con un {disc}% de descuento {rev_word} los ingresos un {rev_abs:.1f}%"
                f" y {served_word} los clientes atendidos un {served_abs:.1f}%."
            )

        # Escenario 3 — Personal adicional
        if "sc3_kpis" in st.session_state:
            st.subheader("Escenario 3 — Personal Adicional (1.5× velocidad de atención)")
            sc3_g = st.session_state["sc3_kpis"]
            render_scenario_kpi_comparison("Con Personal Adicional", base_g, sc3_g)
            served_abs, served_dir = _pct_change(
                sc3_g.get("total_customers_served", 0),
                base_g.get("total_customers_served", 0),
            )
            lost_abs, lost_dir = _pct_change(
                sc3_g.get("total_customers_lost", 0),
                base_g.get("total_customers_lost", 0),
            )
            served_word = "aumentó" if served_dir == "increased" else "disminuyó"
            lost_word = "aumentó" if lost_dir == "increased" else "disminuyó"
            st.info(
                f"Contratar personal adicional (1.5× velocidad de atención) {served_word} los clientes atendidos"
                f" un {served_abs:.1f}% y {lost_word} la pérdida de clientes un {lost_abs:.1f}%."
            )

        # Escenario 4 — Mejor ubicación
        if saved_scenarios.get("best_location") and "sc4_stall_data" in st.session_state:
            st.subheader("Escenario 4 — Mejor Ubicación para un Nuevo Puesto")
            render_location_heatmap(
                st.session_state["sc4_stall_data"],
                saved_params["grid_width"],
                saved_params["grid_height"],
            )


if __name__ == "__main__":
    main()
