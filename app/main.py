"""Fraud risk-scoring API.

Run from the project root:
    uvicorn app.main:app
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings
from app.database import Database
from app.models import ScoredTransaction
from app.schemas import AuditRecord, RiskScoreResponse, TransactionId, TransactionRequest
from app.scoring import FraudScoringService

router = APIRouter()


def get_scoring_service(request: Request) -> FraudScoringService:
    return request.app.state.scoring_service


async def get_session(request: Request) -> AsyncIterator[AsyncSession]:
    async with request.app.state.database.session_factory() as session:
        yield session


ScoringService = Annotated[FraudScoringService, Depends(get_scoring_service)]
Session = Annotated[AsyncSession, Depends(get_session)]


@router.get("/health")
async def health(service: ScoringService) -> dict[str, str]:
    return {"status": "ok", "model_version": service.model_version}


@router.post("/api/v1/score")
async def score_transaction(
    payload: TransactionRequest, service: ScoringService, session: Session
) -> RiskScoreResponse:
    # Scoring is CPU work; a worker thread keeps the event loop free for other requests.
    result = await run_in_threadpool(service.score, payload)
    session.add(
        ScoredTransaction(
            transaction_id=payload.transaction_id,
            transaction_amt=payload.TransactionAmt,
            fraud_probability=result.fraud_probability,
            decision=result.decision,
            top_reasons=[reason.model_dump() for reason in result.reasons],
            model_version=result.model_version,
            latency_ms=result.latency_ms,
        )
    )
    # Commit before responding, so no decision is returned without an audit record.
    await session.commit()
    return result


@router.get("/api/v1/audit/{transaction_id}")
async def get_audit_trail(transaction_id: TransactionId, session: Session) -> list[AuditRecord]:
    """Return every scoring of this transaction, newest first."""
    rows = await session.scalars(
        select(ScoredTransaction)
        .where(ScoredTransaction.transaction_id == transaction_id)
        .order_by(ScoredTransaction.id.desc())
    )
    records = [AuditRecord.model_validate(row) for row in rows]
    if not records:
        raise HTTPException(404, f"Transaction {transaction_id} has not been scored")
    return records


async def handle_validation_error(_: Request, error: RequestValidationError) -> JSONResponse:
    """Return a 422 without echoing the input.

    FastAPI's default handler includes the rejected value, and a NaN or Inf can't be
    written as JSON, so it would fail with a 500 instead.
    """
    detail = [{key: item[key] for key in ("type", "loc", "msg")} for item in error.errors()]
    return JSONResponse({"detail": detail}, status_code=422)


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.scoring_service = FraudScoringService(settings.MODEL_PATH, settings.METADATA_PATH)
        app.state.database = Database(settings.DATABASE_URL)
        try:
            await app.state.database.create_tables()
            yield
        finally:
            await app.state.database.dispose()

    app = FastAPI(title="Fraud Risk Scoring API", lifespan=lifespan)
    app.include_router(router)
    app.add_exception_handler(RequestValidationError, handle_validation_error)
    return app


app = create_app()
