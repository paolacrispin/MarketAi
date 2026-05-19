from __future__ import annotations

from typing import TYPE_CHECKING

import mesa

if TYPE_CHECKING:
    from .stall import StallAgent


class CustomerAgent(mesa.Agent):
    """Market customer that wanders stalls, queues, purchases, and departs."""

    def __init__(
        self,
        unique_id: int,
        model: mesa.Model,
        budget: float,
        patience: int,
        preference: str,
    ) -> None:
        super().__init__(unique_id, model)
        self.budget: float = budget
        self.patience: int = patience
        self.preference: str = preference
        self.spent: float = 0.0
        self.state: str = "wandering"
        self._patience_remaining: int = patience
        self._target_stall_id: int | None = None
        self._pending_price: float = 0.0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def score_stall(self, stall: StallAgent) -> float:
        """Return a preference-weighted attractiveness score for *stall*. Higher is better."""
        seller = self.model.get_seller(stall.seller_id)
        if seller is None or seller.stock == 0:
            return 0.0

        effective_price = (
            seller.price * (1.0 - seller.discount_rate)
            if seller.promotion_active
            else seller.price
        )

        if self.preference == "price":
            base = 1.0 / (effective_price + 1e-6)
        elif self.preference == "quality":
            base = seller.quality
        elif self.preference == "speed":
            base = seller.service_speed / (len(stall.queue) + 1.0)
        else:  # "promotion"
            base = 2.0 if seller.promotion_active else 0.5

        return base * stall.visibility

    def step(self) -> None:
        if self.state == "wandering":
            self._wander()
        elif self.state == "queued":
            self._wait_in_queue()
        elif self.state == "buying":
            self._complete_purchase()
        # state == "left": no action

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _wander(self) -> None:
        nearby_stalls = self.model.get_nearby_stalls(self.pos)
        if not nearby_stalls:
            self._move_randomly()
            return

        best: StallAgent = max(nearby_stalls, key=self.score_stall)
        if self.score_stall(best) <= 0.0:
            self._move_randomly()
            return

        self._move_toward(best.location)
        if self.pos == best.location:
            best.queue.append(self.unique_id)
            best.total_visitors += 1
            self._target_stall_id = best.unique_id
            self._patience_remaining = self.patience
            self.state = "queued"

    def _wait_in_queue(self) -> None:
        self._patience_remaining -= 1
        if self._patience_remaining <= 0:
            self._target_stall_id = None
            self.state = "left"

    def _complete_purchase(self) -> None:
        """Apply pending price to spent and decide next state."""
        if self._pending_price == 0.0:
            self.state = "wandering"
            return
        price = self._pending_price
        self.spent += price
        self._pending_price = 0.0
        remaining = self.budget - self.spent
        self.state = "left" if remaining < price else "wandering"

    def _move_toward(self, target: tuple[int, int]) -> None:
        if self.pos is None or self.pos == target:
            return
        x, y = self.pos
        tx, ty = target
        nx = x + (1 if tx > x else -1 if tx < x else 0)
        ny = y + (1 if ty > y else -1 if ty < y else 0)
        new_pos = (nx, ny)
        if self.model.grid.in_bounds(new_pos):
            self.model.grid.move_agent(self, new_pos)

    def _move_randomly(self) -> None:
        if self.pos is None:
            return
        neighbors = self.model.grid.get_neighborhood(
            self.pos, moore=True, include_center=False
        )
        if neighbors:
            self.model.grid.move_agent(self, self.model.random.choice(neighbors))
