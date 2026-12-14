"""Request and response models."""

from datetime import datetime, timezone
from typing import Annotated, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, field_validator

# The model runs in float32. A larger finite value, such as 1e300, would turn into
# infinity on conversion and be scored silently, so it is rejected like Inf itself.
FLOAT32_MAX = float(np.finfo(np.float32).max)

FeatureValue = Annotated[FiniteFloat, Field(ge=-FLOAT32_MAX, le=FLOAT32_MAX)]
TransactionId = Annotated[int, Field(ge=0, le=2**63 - 1)]  # fits an SQLite integer
Decision = Literal["APPROVE", "MANUAL_REVIEW", "BLOCK"]


class TransactionRequest(BaseModel):
    transaction_id: TransactionId
    TransactionAmt: Annotated[FiniteFloat, Field(gt=0, le=FLOAT32_MAX)]
    features: dict[str, FeatureValue] = Field(
        description="Model features by name. Missing ones are filled with training medians."
    )


class ReasonDriver(BaseModel):
    feature: str
    value: float = Field(description="Feature value the model saw, after imputation")
    shap_value: float = Field(description="Push towards fraud, in log-odds")


class RiskScoreResponse(BaseModel):
    transaction_id: int
    fraud_probability: float
    decision: Decision
    reasons: list[ReasonDriver]
    model_version: str
    latency_ms: float


class AuditRecord(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    transaction_id: int
    transaction_amt: float
    fraud_probability: float
    decision: Decision
    top_reasons: list[ReasonDriver]
    model_version: str
    latency_ms: float
    created_at: datetime

    @field_validator("created_at")
    @classmethod
    def mark_as_utc(cls, value: datetime) -> datetime:
        """SQLite drops the timezone; every stored timestamp is UTC."""
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
