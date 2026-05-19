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

def _run_model(
    n_customers: int,
    n_stalls: int,
    grid_width: int,
    grid_height: int,
    seed: int,
    steps: int,
    all_promos: bool = False,
) -> tuple[pd.DataFrame, dict, list[dict]]:
    """Build model, optionally force all promotions on, run, and return results."""
    model = MarketModel(
        n_customers=n_customers,
        n_stalls=n_stalls,
        grid_width=grid_width,
        grid_height=grid_height,
        seed=seed,
    )
    if all_promos:
        for seller in model._sellers.values():
            seller.promotion_active = True

    model_df = model.run_simulation(steps)
    kpis = compute_kpis(model)
    recs = prioritize_recommendations(
        generate_recommendations(kpis["global"], kpis["per_stall"])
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


def render_stall_table(per_stall: list[dict]) -> None:
    st.subheader("Rendimiento por Puesto")
    if not per_stall:
        st.info("Sin datos de puestos.")
        return
    df = pd.DataFrame(per_stall)
    styled = df.style.map(_style_abandonment, subset=["abandonment_rate"])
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


# ── Sidebar ────────────────────────────────────────────────────────────────────

def sidebar_params() -> tuple[dict, bool]:
    st.sidebar.title("Parámetros de Simulación")
    params = {
        "n_customers":  st.sidebar.slider("Clientes",              50,  500, 150),
        "n_stalls":     st.sidebar.slider("Puestos",                5,   30,  10),
        "steps":        st.sidebar.slider("Pasos de Simulación",   50,  500, 200),
        "grid_width":   st.sidebar.slider("Ancho de Cuadrícula",   10,   40,  20),
        "grid_height":  st.sidebar.slider("Alto de Cuadrícula",    10,   40,  20),
        "seed":         st.sidebar.number_input("Semilla Aleatoria", value=42, step=1),
    }
    run = st.sidebar.button("Ejecutar Simulación", type="primary", use_container_width=True)
    return params, run


# ── Main ───────────────────────────────────────────────────────────────────────

def main() -> None:
    st.title("🏪 Panel de Simulación MarketAI")

    params, run_clicked = sidebar_params()

    if run_clicked:
        with st.spinner("Ejecutando simulación…"):
            model_df, kpis, recs = _run_model(
                n_customers=params["n_customers"],
                n_stalls=params["n_stalls"],
                grid_width=params["grid_width"],
                grid_height=params["grid_height"],
                seed=int(params["seed"]),
                steps=params["steps"],
            )
        st.session_state["model_df"] = model_df
        st.session_state["kpis"] = kpis
        st.session_state["recs"] = recs
        st.session_state["params"] = params
        st.session_state.pop("promo_kpis", None)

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

    # E — Comparación de escenarios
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
            )
        st.session_state["promo_kpis"] = promo_kpis["global"]

    if "promo_kpis" in st.session_state:
        render_scenario_comparison(kpis["global"], st.session_state["promo_kpis"])


if __name__ == "__main__":
    main()
