"""Request / response shapes of the API."""
from datetime import date
from typing import Annotated, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

Kwh = Annotated[float, Field(ge=0, le=100_000, allow_inf_nan=False)]


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    meter_id: Optional[str] = Field(None, max_length=64)
    last_kwh: list[Kwh] = Field(..., max_length=60, description="Oldest first, newest last")
    target_month: int = Field(..., ge=1, le=12)


class PredictResponse(BaseModel):
    predicted_kwh: Optional[float]
    current_tier: Optional[int]
    predicted_tier: Optional[int]
    will_cross: bool
    probability: Optional[float]
    message: str
    level: str
    threshold_kwh: Optional[float]
    expected_cost: Optional[float]
    cost_if_cross: Optional[float]
    fallback: bool
    range_low_kwh: Optional[float] = None
    range_high_kwh: Optional[float] = None
    range_confidence: Optional[float] = None


class Reading(BaseModel):
    """An actual meter reading, stored for monthly retraining."""
    model_config = ConfigDict(extra="forbid")

    meter_id: str = Field(..., min_length=1, max_length=64)
    month_date: date
    kwh: Kwh

    @field_validator("month_date")
    @classmethod
    def first_day_of_month(cls, v: date) -> date:
        return v.replace(day=1)


class ReadingOut(BaseModel):
    month_date: str
    kwh: float


class HistoryResponse(BaseModel):
    meter_id: str
    readings: list[ReadingOut]
    next_month: Optional[int] = None
