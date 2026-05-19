# MarketAI

MarketAI is an agent-based simulation of a physical marketplace built with [Mesa 2.x](https://mesa.readthedocs.io/), where autonomous customer, seller, and stall agents interact on a grid to generate realistic sales dynamics. After each simulation run, a KPI engine measures revenue, queue lengths, and abandonment rates per stall, and a rule-based AI recommendation engine highlights critical issues and actionable improvements. A Streamlit dashboard lets you tune parameters interactively, compare scenarios, and download results.

---

## Installation

```bash
pip install -r requirements.txt
```

---

## How to run the dashboard

```bash
streamlit run marketai/dashboard/app.py
```

Open the URL printed in your terminal (default: http://localhost:8501).  
Use the sidebar to set the number of customers, stalls, grid size, simulation steps, and random seed, then click **Run Simulation**.

---

## How to run the validation script

```bash
python3 tests/validate_model.py
```

Runs the simulation with five seeds (42, 7, 99, 123, 2024), asserts correctness invariants on each run, and prints a summary table. Exits with code 1 on any failure.

---

## How to run the tests

```bash
pytest tests/
```

---

## Project structure

```
MarketAi/
├── marketai/
│   ├── __init__.py
│   ├── agents/
│   │   ├── __init__.py
│   │   ├── customer.py       # CustomerAgent
│   │   ├── seller.py         # SellerAgent
│   │   └── stall.py          # StallAgent
│   ├── model/
│   │   ├── __init__.py
│   │   └── market.py         # MarketModel (Mesa Model subclass)
│   ├── analysis/
│   │   ├── __init__.py
│   │   ├── kpis.py           # KPI computation
│   │   └── recommender.py    # Rule-based recommendation engine
│   └── dashboard/
│       ├── __init__.py
│       └── app.py            # Streamlit dashboard
├── data/                     # CSV exports (generated at runtime)
├── tests/
│   ├── test_agents.py        # Unit tests for agent behaviour
│   ├── test_edge_cases.py    # Edge-case pytest tests
│   └── validate_model.py     # Multi-seed sensitivity / validation script
├── requirements.txt
└── README.md
```

---

## Module descriptions

| Module | Description |
|--------|-------------|
| `marketai/agents/customer.py` | `CustomerAgent` wanders the grid, scores stalls by price/quality/speed/promotion, joins the best queue, waits with limited patience, and departs after buying or timing out. |
| `marketai/agents/seller.py` | `SellerAgent` manages stock, runs promotions with configurable discounts, and serves queued customers each tick at a fractional service rate. |
| `marketai/agents/stall.py` | `StallAgent` occupies a fixed grid cell, accepts wandering customers into its queue, and tracks visitor and abandonment counts. |
| `marketai/model/market.py` | `MarketModel` initialises and wires together all agents on a `MultiGrid`, runs the Mesa scheduler, and exposes a `run_simulation(steps)` entry point and a `DataCollector` for time-series data. |
| `marketai/analysis/kpis.py` | `compute_kpis(model)` aggregates per-stall and global metrics (revenue, abandonment rate, queue length, promotion effectiveness) after a simulation run. Also provides CSV export/import helpers. |
| `marketai/analysis/recommender.py` | `generate_recommendations(global_kpis, stall_kpis)` applies rule-based logic to KPI data and returns prioritised, severity-tagged recommendations. `recommendations_to_markdown()` formats them for display. |
| `marketai/dashboard/app.py` | Streamlit dashboard with interactive parameter controls, live KPI cards with baseline deltas, time-series charts, a downloadable stall table, expandable AI recommendations, and a base-vs-promotions scenario comparison. |

---

## How it works

MarketAI runs a step-by-step simulation where three types of agents act simultaneously. **Customer agents** start at the bottom of the grid, evaluate every stall using a personal preference (price-seeker, quality-seeker, speed-seeker, or promotion-hunter), and walk toward the best option. Once they reach a stall they join its queue; if they wait too long without being served, they leave frustrated. **Seller agents** sit behind their stalls and serve queued customers each tick according to their service speed; they can activate promotions that apply a discount to attract price-sensitive shoppers. **Stall agents** manage the queue and record how many visitors arrived and how many gave up.

After the simulation runs, the **KPI engine** processes the raw agent data into per-stall and market-wide metrics — revenue, abandonment rate, average queue length, and promotion effectiveness. The **AI recommendation engine** then scans those metrics against a set of business rules (e.g. "if global abandonment exceeds 35%, flag a critical alert") and produces prioritised, human-readable suggestions that appear in the dashboard. No machine-learning model is used; the "AI" is transparent, auditable rule logic grounded in the simulation output.
