"""Fraud scoring: feature alignment, prediction, decision and explanation."""

import json
import time
from pathlib import Path

import joblib
import numpy as np
import shap

from app.schemas import Decision, ReasonDriver, RiskScoreResponse, TransactionRequest

TOP_REASONS = 3


def amount_features(amount: float) -> dict[str, float]:
    """Amount features as computed in scripts/train.py, in float32 like the training data."""
    value = np.float32(amount)
    cents = value - np.floor(value)
    return {
        "TransactionAmt": value,
        "log_tx_amt": np.log1p(value),
        "tx_cents": cents,
        "is_round_amt": float(cents == 0),
    }


class FraudScoringService:
    """Holds the model and explainer. Create once at startup and share between requests."""

    def __init__(self, model_path: str | Path, metadata_path: str | Path) -> None:
        metadata = json.loads(Path(metadata_path).read_text(encoding="utf-8"))
        self.feature_names: list[str] = metadata["feature_names"]
        self.impute_medians: dict[str, float] = metadata["impute_medians"]
        self.review_threshold: float = metadata["review_threshold"]
        self.block_threshold: float = metadata["block_threshold"]
        self.model_version: str = metadata["model_version"]

        self.model = joblib.load(model_path)
        if list(self.model.feature_names_in_) != self.feature_names:
            raise ValueError(
                f"{model_path} and {metadata_path} list different features; "
                "re-run scripts/train.py so both come from the same training run"
            )
        # Extra threads don't speed up a single row, but they do compete across requests.
        self.model.get_booster().set_param({"nthread": 1})
        self.explainer = shap.TreeExplainer(self.model)

    def align(self, amount: float, features: dict[str, float]) -> np.ndarray:
        """Build the one-row model input, in training column order.

        Missing features get their training median and unknown ones are ignored. The
        amount features always come from the request's TransactionAmt, so the amount that
        is scored is the amount that is logged.
        """
        row = {**self.impute_medians, **features, **amount_features(amount)}
        return np.array([[row[name] for name in self.feature_names]], dtype=np.float32)

    def classify(self, probability: float) -> Decision:
        if probability >= self.block_threshold:
            return "BLOCK"
        if probability >= self.review_threshold:
            return "MANUAL_REVIEW"
        return "APPROVE"

    def explain(self, row: np.ndarray) -> list[ReasonDriver]:
        """Return the features pushing hardest towards fraud, strongest first."""
        contributions = self.explainer.shap_values(row)[0]
        strongest = np.argsort(contributions)[::-1][:TOP_REASONS]
        return [
            ReasonDriver(
                feature=self.feature_names[i],
                value=float(row[0, i]),
                shap_value=float(contributions[i]),
            )
            for i in strongest
            if contributions[i] > 0
        ]

    def score(self, request: TransactionRequest) -> RiskScoreResponse:
        started = time.perf_counter()
        row = self.align(request.TransactionAmt, request.features)
        probability = float(self.model.predict_proba(row)[0, 1])
        decision = self.classify(probability)
        # SHAP costs about ten times the prediction, and approvals don't need a reason.
        reasons = [] if decision == "APPROVE" else self.explain(row)
        return RiskScoreResponse(
            transaction_id=request.transaction_id,
            fraud_probability=probability,
            decision=decision,
            reasons=reasons,
            model_version=self.model_version,
            latency_ms=round((time.perf_counter() - started) * 1000, 3),
        )
