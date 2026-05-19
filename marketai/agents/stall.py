from __future__ import annotations

from typing import TYPE_CHECKING

import mesa

if TYPE_CHECKING:
    from .customer import CustomerAgent


class StallAgent(mesa.Agent):
    """Physical market stall that manages a customer queue and tracks visitor metrics."""

    def __init__(
        self,
        unique_id: int,
        model: mesa.Model,
        location: tuple[int, int],
        visibility: float,
        seller_id: int,
    ) -> None:
        super().__init__(unique_id, model)
        self.location: tuple[int, int] = location
        self.visibility: float = visibility
        self.seller_id: int = seller_id
        self.queue: list[int] = []
        self.total_visitors: int = 0
        self.total_abandoned: int = 0

    # ------------------------------------------------------------------
    # Step
    # ------------------------------------------------------------------

    def step(self) -> None:
        self._accept_from_neighbors()
        self._update_queue()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _accept_from_neighbors(self) -> None:
        """Pull wandering customers who have arrived at this stall's cell into the queue."""
        cell_contents = self.model.grid.get_cell_list_contents([self.location])
        for agent in cell_contents:
            if (
                hasattr(agent, "state")
                and agent.state == "wandering"
                and agent.unique_id not in self.queue
            ):
                customer: CustomerAgent = agent
                self.queue.append(customer.unique_id)
                self.total_visitors += 1
                customer._target_stall_id = self.unique_id
                customer._patience_remaining = customer.patience
                customer.state = "queued"

    def _update_queue(self) -> None:
        """Remove customers no longer queued; count those who abandoned."""
        active: list[int] = []
        for cust_id in self.queue:
            customer: CustomerAgent | None = self.model.get_agent(cust_id)
            if customer is None:
                continue
            if customer.state == "queued":
                active.append(cust_id)
            elif customer.state == "left":
                self.total_abandoned += 1
            # "buying" or "wandering" → served/gone, removed without penalty
        self.queue = active
