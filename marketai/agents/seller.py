from __future__ import annotations

import math
from typing import TYPE_CHECKING

import mesa

if TYPE_CHECKING:
    from .customer import CustomerAgent
    from .stall import StallAgent


class SellerAgent(mesa.Agent):
    """Market seller that prices goods, runs promotions, and serves queued customers."""

    def __init__(
        self,
        unique_id: int,
        model: mesa.Model,
        price: float,
        stock: int,
        service_speed: float,
        quality: float,
        promotion_active: bool = False,
        discount_rate: float = 0.0,
    ) -> None:
        super().__init__(unique_id, model)
        self.price: float = price
        self.stock: int = stock
        self.service_speed: float = service_speed
        self.quality: float = quality
        self.promotion_active: bool = promotion_active
        self.discount_rate: float = discount_rate
        self.customers_served: int = 0
        self.revenue: float = 0.0

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def effective_price(self) -> float:
        """Current sale price after any active discount."""
        if self.promotion_active:
            return self.price * (1.0 - self.discount_rate)
        return self.price

    # ------------------------------------------------------------------
    # Step
    # ------------------------------------------------------------------

    def step(self) -> None:
        stall: StallAgent | None = self.model.get_stall_by_seller(self.unique_id)
        if stall is None:
            return

        # Fractional service_speed: floor = guaranteed serves; remainder = probabilistic
        capacity = math.floor(self.service_speed)
        if self.model.random.random() < (self.service_speed - capacity):
            capacity += 1

        served = 0
        price = self.effective_price

        while stall.queue and served < capacity and self.stock > 0:
            cust_id = stall.queue.pop(0)
            customer: CustomerAgent | None = self.model.get_agent(cust_id)
            if customer is None:
                continue
            if customer.budget - customer.spent < price:
                # Customer can't afford it; put back and stop serving
                stall.queue.insert(0, cust_id)
                break
            customer._pending_price = price
            customer.state = "buying"
            self.revenue += price
            self.stock -= 1
            self.customers_served += 1
            served += 1

        if self.stock == 0:
            self.promotion_active = False
