"""API tests against the real model artifacts and a throwaway SQLite database."""

import asyncio
import json
import sqlite3
from pathlib import Path
from unittest.mock import Mock

import httpx
import joblib
import numpy as np
import pytest
import pytest_asyncio
import xgboost as xgb

from app.config import Settings
from app.database import Database
from app.main import create_app
from app.models import ScoredTransaction

ARTIFACTS = Path(__file__).resolve().parents[1] / "artifacts"
METADATA = json.loads((ARTIFACTS / "model_metadata.json").read_text())
PAYLOADS = json.loads((ARTIFACTS / "test_payloads.json").read_text())
FEATURES = METADATA["feature_names"]

# One event loop, app and database for the whole file: loading the model takes a second.
pytestmark = pytest.mark.asyncio(loop_scope="module")


def to_matrix(payloads: list[dict]) -> np.ndarray:
    return np.array([[p["features"][f] for f in FEATURES] for p in payloads], dtype=np.float32)


@pytest.fixture(scope="module")
def model():
    return joblib.load(ARTIFACTS / "xgb_fraud_model.joblib")


@pytest.fixture(scope="module")
def examples(model) -> dict[str, dict]:
    """One real payload per decision, chosen with the model directly, not the service."""
    scores = model.predict_proba(to_matrix(PAYLOADS))[:, 1]
    review, block = METADATA["review_threshold"], METADATA["block_threshold"]
    return {
        "APPROVE": PAYLOADS[np.flatnonzero(scores < review)[0]],
        "MANUAL_REVIEW": PAYLOADS[np.flatnonzero((scores >= review) & (scores < block))[0]],
        "BLOCK": PAYLOADS[np.flatnonzero(scores >= block)[0]],
    }


@pytest.fixture(scope="module")
def db_path(tmp_path_factory) -> Path:
    return tmp_path_factory.mktemp("db") / "test_audit.db"


@pytest_asyncio.fixture(scope="module", loop_scope="module")
async def app(db_path):
    app = create_app(
        Settings(
            DATABASE_URL=f"sqlite+aiosqlite:///{db_path.as_posix()}",
            MODEL_PATH=str(ARTIFACTS / "xgb_fraud_model.joblib"),
            METADATA_PATH=str(ARTIFACTS / "model_metadata.json"),
        )
    )
    # httpx does not run startup and shutdown itself.
    async with app.router.lifespan_context(app):
        yield app


@pytest_asyncio.fixture(scope="module", loop_scope="module")
async def client(app):
    # Report server errors as a 500 response, as a real client would see them.
    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        yield client


def stored_rows(db_path: Path, transaction_id: int) -> list[sqlite3.Row]:
    """Read the database file directly, bypassing the application."""
    connection = sqlite3.connect(db_path)
    try:
        connection.row_factory = sqlite3.Row
        query = "SELECT * FROM scored_transactions WHERE transaction_id = ? ORDER BY id"
        return connection.execute(query, (transaction_id,)).fetchall()
    finally:
        connection.close()


async def test_health(client):
    response = await client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model_version": METADATA["model_version"]}


async def test_approve_skips_shap(client, app, db_path, examples, monkeypatch):
    explainer = Mock()
    monkeypatch.setattr(app.state.scoring_service, "explainer", explainer)

    response = await client.post("/api/v1/score", json=examples["APPROVE"])

    assert response.status_code == 200
    assert response.json()["decision"] == "APPROVE"
    assert response.json()["reasons"] == []
    assert explainer.mock_calls == []
    [row] = stored_rows(db_path, examples["APPROVE"]["transaction_id"])
    assert row["decision"] == "APPROVE"
    assert json.loads(row["top_reasons"]) == []


@pytest.mark.parametrize("decision", ["MANUAL_REVIEW", "BLOCK"])
async def test_flagged_returns_top_three_reasons_and_persists(
    client, db_path, examples, model, decision
):
    payload = examples[decision]
    response = await client.post("/api/v1/score", json=payload)

    assert response.status_code == 200
    body = response.json()
    assert body["transaction_id"] == payload["transaction_id"]
    assert body["decision"] == decision
    assert body["model_version"] == METADATA["model_version"]
    assert body["latency_ms"] > 0

    # Compare with XGBoost's own SHAP implementation (the last column is the bias term).
    matrix = xgb.DMatrix(to_matrix([payload]), feature_names=FEATURES)
    expected = model.get_booster().predict(matrix, pred_contribs=True)[0, :-1]
    top_three = np.argsort(expected)[::-1][:3]
    assert [r["feature"] for r in body["reasons"]] == [FEATURES[i] for i in top_three]
    assert [r["shap_value"] for r in body["reasons"]] == pytest.approx(expected[top_three], abs=1e-4)
    assert all(r["shap_value"] > 0 for r in body["reasons"])

    [row] = stored_rows(db_path, payload["transaction_id"])
    assert row["decision"] == decision
    assert row["transaction_amt"] == payload["TransactionAmt"]
    assert row["fraud_probability"] == body["fraud_probability"]
    assert row["model_version"] == body["model_version"]
    assert row["latency_ms"] == body["latency_ms"]
    assert row["created_at"] is not None
    assert json.loads(row["top_reasons"]) == body["reasons"]


async def test_audit_returns_every_scoring_newest_first(client, examples):
    first = {**examples["APPROVE"], "transaction_id": 9_000_001}
    second = {**examples["BLOCK"], "transaction_id": 9_000_001}
    await client.post("/api/v1/score", json=first)
    scored = (await client.post("/api/v1/score", json=second)).json()

    response = await client.get("/api/v1/audit/9000001")

    assert response.status_code == 200
    records = response.json()
    assert [r["decision"] for r in records] == ["BLOCK", "APPROVE"]
    assert records[0]["top_reasons"] == scored["reasons"]
    assert records[0]["created_at"].endswith("Z")


async def test_audit_unknown_transaction_is_404(client):
    assert (await client.get("/api/v1/audit/123456789")).status_code == 404


async def test_service_reproduces_training_scores(client, model):
    sample = PAYLOADS[:50]
    expected = model.predict_proba(to_matrix(sample))[:, 1]
    for payload, probability in zip(sample, expected):
        body = {**payload, "transaction_id": payload["transaction_id"] + 10_000_000}
        response = await client.post("/api/v1/score", json=body)
        assert response.json()["fraud_probability"] == float(probability)


async def test_concurrent_writes_never_hit_a_locked_database(tmp_path, monkeypatch):
    """With no lock wait allowed, any competition between our own connections fails at once."""
    monkeypatch.setattr("app.database.LOCK_TIMEOUT_SECONDS", 0)
    path = tmp_path / "concurrent.db"
    database = Database(f"sqlite+aiosqlite:///{path.as_posix()}")
    await database.create_tables()

    async def write() -> None:
        async with database.session_factory() as session:
            session.add(
                ScoredTransaction(
                    transaction_id=1,
                    transaction_amt=10.0,
                    fraud_probability=0.1,
                    decision="APPROVE",
                    top_reasons=[],
                    model_version="test",
                    latency_ms=1.0,
                )
            )
            await session.commit()

    try:
        await asyncio.gather(*(write() for _ in range(50)))
    finally:
        await database.dispose()
    assert len(stored_rows(path, 1)) == 50


async def test_missing_features_use_medians_and_unknown_ones_are_ignored(app, examples):
    service = app.state.scoring_service
    given = {"C1": 7.0, "not_a_feature": 1.0}
    row = dict(zip(FEATURES, service.align(100.0, given)[0]))

    assert row["C1"] == 7.0
    assert len(row) == len(FEATURES)
    for name in set(FEATURES) - {"C1", "TransactionAmt", "log_tx_amt", "tx_cents", "is_round_amt"}:
        assert row[name] == np.float32(METADATA["impute_medians"][name]), name


async def test_request_amount_is_the_amount_scored(app):
    align = app.state.scoring_service.align
    row = dict(zip(FEATURES, align(9999.5, {"TransactionAmt": 1.0, "log_tx_amt": 0.0})[0]))

    assert row["TransactionAmt"] == 9999.5
    assert row["log_tx_amt"] == pytest.approx(np.log1p(9999.5))
    assert row["tx_cents"] == 0.5
    assert row["is_round_amt"] == 0


async def test_thresholds_are_inclusive(app):
    classify = app.state.scoring_service.classify
    review, block = METADATA["review_threshold"], METADATA["block_threshold"]
    assert classify(np.nextafter(review, 0)) == "APPROVE"
    assert classify(review) == "MANUAL_REVIEW"
    assert classify(np.nextafter(block, 0)) == "MANUAL_REVIEW"
    assert classify(block) == "BLOCK"


# Raw JSON text, because httpx refuses to send NaN and Infinity itself.
@pytest.mark.parametrize(
    "fields",
    [
        pytest.param('"TransactionAmt": 0, "features": {}', id="zero-amount"),
        pytest.param('"TransactionAmt": -5, "features": {}', id="negative-amount"),
        pytest.param('"TransactionAmt": NaN, "features": {}', id="nan-amount"),
        pytest.param('"TransactionAmt": Infinity, "features": {}', id="inf-amount"),
        pytest.param('"TransactionAmt": 10, "features": {"C1": NaN}', id="nan-feature"),
        pytest.param('"TransactionAmt": 10, "features": {"C1": Infinity}', id="inf-feature"),
        pytest.param('"TransactionAmt": 10, "features": {"C1": -Infinity}', id="neg-inf-feature"),
        pytest.param('"TransactionAmt": 10, "features": {"C1": "NaN"}', id="nan-string-feature"),
        pytest.param('"TransactionAmt": 10, "features": {"C1": 1e300}', id="float32-overflow"),
        pytest.param('"TransactionAmt": 10, "features": {"C1": "abc"}', id="text-feature"),
        pytest.param('"TransactionAmt": 10', id="no-features"),
        pytest.param('"features": {}', id="no-amount"),
    ],
)
async def test_invalid_payload_is_rejected_and_not_logged(client, db_path, fields):
    response = await client.post(
        "/api/v1/score",
        content='{"transaction_id": 555, ' + fields + "}",
        headers={"content-type": "application/json"},
    )
    assert response.status_code == 422
    assert response.json()["detail"]
    assert stored_rows(db_path, 555) == []
