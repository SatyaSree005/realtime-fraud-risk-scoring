"""ORM tables."""

from datetime import datetime, timezone

from sqlalchemy import JSON, BigInteger, DateTime, String
from sqlalchemy.orm import Mapped, mapped_column

from app.database import Base


class ScoredTransaction(Base):
    """One row per scoring call. A transaction scored twice has two rows."""

    __tablename__ = "scored_transactions"

    id: Mapped[int] = mapped_column(primary_key=True)
    transaction_id: Mapped[int] = mapped_column(BigInteger, index=True)
    transaction_amt: Mapped[float]
    fraud_probability: Mapped[float]
    decision: Mapped[str] = mapped_column(String(16))
    top_reasons: Mapped[list] = mapped_column(JSON)
    model_version: Mapped[str] = mapped_column(String(32))
    latency_ms: Mapped[float]
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc)
    )
