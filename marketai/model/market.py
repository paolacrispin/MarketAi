from __future__ import annotations

import math
import statistics

import mesa
import pandas as pd

from ..agents.customer import CustomerAgent
from ..agents.seller import SellerAgent
from ..agents.stall import StallAgent


class _MarketGrid(mesa.space.MultiGrid):
    """MultiGrid with `in_bounds` restored (removed in Mesa 2.4)."""

    def in_bounds(self, pos: tuple[int, int]) -> bool:
        return not self.out_of_bounds(pos)


class MarketModel(mesa.Model):
    """Agent-based market simulation."""

    def __init__(
        self,
        n_customers: int,
        n_stalls: int,
        grid_width: int,
        grid_height: int,
        seed: int = 42,
        perception_radius: int = 7,
    ) -> None:
        super().__init__(seed=seed)

        self.n_customers = n_customers
        self.n_stalls = n_stalls
        self.grid_width = grid_width
        self.grid_height = grid_height
        self.perception_radius = perception_radius

        self.grid = _MarketGrid(grid_width, grid_height, torus=False)
        self.schedule = mesa.time.RandomActivation(self)

        self._agents: dict[int, mesa.Agent] = {}
        self._sellers: dict[int, SellerAgent] = {}
        self._stalls: dict[int, StallAgent] = {}
        self._stall_by_seller: dict[int, StallAgent] = {}

        self._create_stalls_and_sellers(n_stalls, grid_width, grid_height)
        self._create_customers(n_customers, grid_width)

        self.datacollector = mesa.DataCollector(
            model_reporters={
                "total_sales": lambda m: sum(
                    s.revenue for s in m._sellers.values()
                ),
                "total_customers_served": lambda m: sum(
                    s.customers_served for s in m._sellers.values()
                ),
                "total_customers_lost": lambda m: sum(
                    1
                    for a in m._agents.values()
                    if isinstance(a, CustomerAgent) and a.state == "left"
                ),
                "avg_queue_length": lambda m: (
                    statistics.mean(len(st.queue) for st in m._stalls.values())
                    if m._stalls
                    else 0.0
                ),
            },
            agent_reporters={
                "state": lambda a: a.state if hasattr(a, "state") else None,
                "revenue": lambda a: a.revenue if hasattr(a, "revenue") else None,
            },
        )

    # ------------------------------------------------------------------
    # Setup helpers
    # ------------------------------------------------------------------

    def _create_stalls_and_sellers(
        self, n_stalls: int, grid_width: int, grid_height: int
    ) -> None:
        cols = max(1, math.ceil(math.sqrt(n_stalls)))
        rows_needed = math.ceil(n_stalls / cols)
        mid = grid_height // 2

        for idx in range(n_stalls):
            col = idx % cols
            row = idx // cols

            x = int((col * 2 + 1) * grid_width // (cols * 2))
            if rows_needed <= 1:
                y = 0
            else:
                y = round(row * (grid_height - 1) / (rows_needed - 1))
            x = min(max(x, 0), grid_width - 1)
            y = min(max(y, 0), grid_height - 1)
            location = (x, y)

            if y <= 1:
                visibility = self.random.uniform(0.7, 1.0)
            elif y >= mid:
                visibility = self.random.uniform(0.1, 0.4)
            else:
                visibility = self.random.uniform(0.4, 0.7)

            seller_id = self.next_id()
            seller = SellerAgent(
                unique_id=seller_id,
                model=self,
                price=round(self.random.uniform(1.0, 10.0), 2),
                stock=self.random.randint(20, 50),
                service_speed=round(self.random.uniform(0.5, 2.0), 2),
                quality=round(self.random.uniform(0.1, 1.0), 2),
                promotion_active=self.random.random() < 0.3,
                discount_rate=round(self.random.uniform(0.1, 0.3), 2),
            )

            stall_id = self.next_id()
            stall = StallAgent(
                unique_id=stall_id,
                model=self,
                location=location,
                visibility=round(visibility, 3),
                seller_id=seller_id,
            )

            self.grid.place_agent(stall, location)
            self.schedule.add(stall)
            self.schedule.add(seller)

            self._agents[seller_id] = seller
            self._agents[stall_id] = stall
            self._sellers[seller_id] = seller
            self._stalls[stall_id] = stall
            self._stall_by_seller[seller_id] = stall

    def _create_customers(self, n_customers: int, grid_width: int) -> None:
        preferences = ["price", "quality", "speed", "promotion"]
        for _ in range(n_customers):
            cust_id = self.next_id()
            customer = CustomerAgent(
                unique_id=cust_id,
                model=self,
                budget=round(self.random.uniform(10.0, 50.0), 2),
                patience=self.random.randint(3, 10),
                preference=self.random.choice(preferences),
            )
            pos = (self.random.randrange(grid_width), 0)
            self.grid.place_agent(customer, pos)
            self.schedule.add(customer)
            self._agents[cust_id] = customer

    # ------------------------------------------------------------------
    # Step
    # ------------------------------------------------------------------

    def step(self) -> None:
        self.schedule.step()
        self.datacollector.collect(self)

    # ------------------------------------------------------------------
    # Agent lookup helpers (required by agent classes)
    # ------------------------------------------------------------------

    def get_agent(self, unique_id: int) -> mesa.Agent | None:
        return self._agents.get(unique_id)

    def get_seller(self, seller_id: int) -> SellerAgent | None:
        return self._sellers.get(seller_id)

    def get_stall(self, stall_id: int) -> StallAgent | None:
        return self._stalls.get(stall_id)

    def get_stall_by_seller(self, seller_id: int) -> StallAgent | None:
        return self._stall_by_seller.get(seller_id)

    def get_nearby_stalls(self, pos: tuple[int, int] | None) -> list[StallAgent]:
        if pos is None or not self._stalls:
            return list(self._stalls.values())
        stalls_by_dist = sorted(
            self._stalls.values(),
            key=lambda s: abs(s.location[0] - pos[0]) + abs(s.location[1] - pos[1]),
        )
        nearby = [
            s for s in stalls_by_dist
            if abs(s.location[0] - pos[0]) + abs(s.location[1] - pos[1]) <= self.perception_radius
        ]
        # Fallback: if nothing in range, expose only the nearest stall so
        # the customer keeps moving rather than wandering indefinitely.
        return nearby if nearby else stalls_by_dist[:1]

    # ------------------------------------------------------------------
    # Simulation runner
    # ------------------------------------------------------------------

    def run_simulation(self, steps: int) -> pd.DataFrame:
        for _ in range(steps):
            self.step()
        return self.datacollector.get_model_vars_dataframe()

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------

    def to_dict(self) -> dict:
        sellers = list(self._sellers.values())
        stalls = list(self._stalls.values())

        total_sales = sum(s.revenue for s in sellers)
        total_served = sum(s.customers_served for s in sellers)
        total_lost = sum(
            1
            for a in self._agents.values()
            if isinstance(a, CustomerAgent) and a.state == "left"
        )

        best_seller = max(sellers, key=lambda s: s.revenue, default=None)
        worst_seller = min(sellers, key=lambda s: s.revenue, default=None)

        best_stall_id = (
            self._stall_by_seller[best_seller.unique_id].unique_id
            if best_seller is not None
            else None
        )
        worst_stall_id = (
            self._stall_by_seller[worst_seller.unique_id].unique_id
            if worst_seller is not None
            else None
        )

        avg_wait = statistics.mean(len(st.queue) for st in stalls) if stalls else 0.0

        return {
            "total_sales": total_sales,
            "total_served": total_served,
            "total_lost": total_lost,
            "best_stall_id": best_stall_id,
            "worst_stall_id": worst_stall_id,
            "avg_wait": avg_wait,
        }
