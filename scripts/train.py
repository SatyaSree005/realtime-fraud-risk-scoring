"""Train the IEEE-CIS fraud model on a CPU-only laptop and export serving artifacts.

Usage (from the project root):
    python scripts/train.py
"""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

# Column selection, concat and drop share memory instead of duplicating the whole frame.
pd.options.mode.copy_on_write = True

ROOT = Path(__file__).resolve().parents[1]
TRANSACTION_CSV = ROOT / "data" / "train_transaction.csv"
IDENTITY_CSV = ROOT / "data" / "train_identity.csv"
ARTIFACTS_DIR = ROOT / "artifacts"

MODEL_VERSION = "xgb-v1.0.0"
SEED = 42
CHUNK_ROWS = 50_000
TRAIN_FRACTION = 0.80
MAX_MISSING = 0.75
MIN_BLOCK_PRECISION = 0.80
MIN_REVIEW_RECALL = 0.65
N_TEST_PAYLOADS = 500

TARGET = "isFraud"
MISSING = "__missing__"
FREQ_COLS = ["card4", "card6", "P_emaildomain", "R_emaildomain", "DeviceType"]
# Identifiers, the label and the raw clock. TransactionDT only ever grows, so every
# validation row lies outside the range seen in training and the column can't generalise.
NON_FEATURES = ["TransactionID", "TransactionDT", TARGET, "card_uid"]


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


# --------------------------------------------------------------------------- loading


def check_inputs() -> None:
    missing = [p for p in (TRANSACTION_CSV, IDENTITY_CSV) if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing dataset file(s):\n"
            + "\n".join(f"  - {p}" for p in missing)
            + "\nDownload them from https://www.kaggle.com/c/ieee-fraud-detection/data "
            "and place the extracted CSVs in the data/ folder."
        )


def downcast_dtypes(path: Path) -> dict[str, str]:
    """Choose a 32-bit dtype for every column worth loading.

    Text columns with no encoding defined in this pipeline (ProductCD, M1-M9, id_12,
    DeviceInfo, ...) are left out, so they are never read into memory.
    """
    dtypes: dict[str, str] = {}
    for col, dtype in pd.read_csv(path, nrows=CHUNK_ROWS).dtypes.items():
        if col in ("TransactionID", "TransactionDT", TARGET, "card1"):
            dtypes[col] = "int32"
        elif pd.api.types.is_numeric_dtype(dtype):
            # Includes integer-looking columns, which may hold a NaN further down the file.
            dtypes[col] = "float32"
        elif col in FREQ_COLS:
            dtypes[col] = "object"
    return dtypes


def combine_chunks(chunks: list[pd.DataFrame]) -> pd.DataFrame:
    """Concatenate chunks, emptying the list as it goes so the data is never held twice."""
    columns = list(chunks[0].columns)
    float_cols = [c for c in columns if chunks[0][c].dtype == np.float32]
    other_cols = [c for c in columns if c not in float_cols]
    others = pd.concat([chunk[other_cols] for chunk in chunks], ignore_index=True)

    values = np.empty((len(float_cols), len(others)), dtype=np.float32)
    end = len(others)
    while chunks:
        chunk = chunks.pop()
        start = end - len(chunk)
        values[:, start:end] = chunk[float_cols].to_numpy().T
        end = start
    floats = pd.DataFrame(values.T, columns=float_cols, copy=False)
    return pd.concat([others, floats], axis=1)[columns]


def load_data() -> pd.DataFrame:
    """Load and left-join both files with a peak of about one copy of the result.

    A plain read_csv + merge + sort peaks at roughly 4 GB on this dataset. Joining the
    small identity table onto each transaction chunk gives the same rows without that.
    """
    check_inputs()
    identity_dtypes = downcast_dtypes(IDENTITY_CSV)
    identity = pd.read_csv(IDENTITY_CSV, usecols=list(identity_dtypes), dtype=identity_dtypes)

    dtypes = downcast_dtypes(TRANSACTION_CSV)
    chunks = []
    with pd.read_csv(
        TRANSACTION_CSV, usecols=list(dtypes), dtype=dtypes, chunksize=CHUNK_ROWS
    ) as reader:
        for chunk in reader:
            chunks.append(chunk.merge(identity, on="TransactionID", how="left"))
    del chunk, identity
    gc.collect()
    df = combine_chunks(chunks)
    gc.collect()

    # Kaggle ships the file in time order; sorting it again would only cost a full copy.
    # The sort is stable because thousands of rows share a timestamp.
    if not df["TransactionDT"].is_monotonic_increasing:
        df = df.sort_values("TransactionDT", kind="stable", ignore_index=True)
        gc.collect()
    log(
        f"Loaded {len(df):,} rows x {df.shape[1]} columns, "
        f"{df.memory_usage().sum() / 1e9:.2f} GB in memory, fraud rate {df[TARGET].mean():.2%}"
    )
    return df


# ----------------------------------------------------------------- feature engineering


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add features that use only the current row or earlier rows of the same card.

    `df` must already be sorted by time with a 0..n-1 index.
    """
    amount = df["TransactionAmt"]
    p_email, r_email = df["P_emaildomain"], df["R_emaildomain"]

    # Count nulls before anything is dropped or imputed.
    v_cols = [c for c in df.columns if c.startswith("V") and c[1:].isdigit()]
    v_null_count = np.zeros(len(df), dtype=np.int16)
    for col in v_cols:
        v_null_count += df[col].isna().to_numpy()

    new = pd.DataFrame(index=df.index)
    new["v_null_count"] = v_null_count

    # Temporal
    new["tx_hour"] = ((df["TransactionDT"] // 3600) % 24).astype(np.int8)
    new["tx_day"] = ((df["TransactionDT"] // 86400) % 7).astype(np.int8)

    # Entity key, e.g. "13926_315_gmail.com"
    addr = df["addr1"].astype("Int32").astype("string").fillna(MISSING)
    new["card_uid"] = (
        df["card1"].astype("string") + "_" + addr + "_" + p_email.astype("string").fillna(MISSING)
    ).astype("category")

    # Past-only card history. The shift excludes the current row from its own statistics.
    key = new["card_uid"].cat.codes
    amount64 = amount.astype(np.float64)
    previous = amount64.groupby(key).shift(1)
    history = previous.groupby(key).expanding()
    mean_past = history.mean().droplevel(0).sort_index()
    std_past = history.std().droplevel(0).sort_index()
    new["card_tx_count_past"] = amount64.groupby(key).cumcount().astype(np.int32)
    new["card_amt_mean_past"] = mean_past.astype(np.float32)
    new["card_amt_std_past"] = std_past.astype(np.float32)
    new["amt_zscore_vs_card"] = ((amount64 - mean_past) / (std_past + 1e-5)).astype(np.float32)

    # Amount signals
    new["log_tx_amt"] = np.log1p(amount)
    new["tx_cents"] = amount - np.floor(amount)
    new["is_round_amt"] = (new["tx_cents"] == 0).astype(np.int8)

    # A missing domain never counts as a match.
    new["email_domain_match"] = (p_email == r_email).astype(np.int8)

    return pd.concat([df, new], axis=1)


def encode_frequencies(
    df: pd.DataFrame, n_train: int
) -> tuple[pd.DataFrame, dict[str, dict[str, float]]]:
    """Replace each categorical with its share of the training split (unseen value -> 0)."""
    maps: dict[str, dict[str, float]] = {}
    for col in FREQ_COLS:
        values = df[col].fillna(MISSING)
        shares = values.iloc[:n_train].value_counts(normalize=True)
        maps[col] = {str(k): float(v) for k, v in shares.items()}
        df[f"{col}_freq"] = values.map(maps[col]).fillna(0.0).astype(np.float32)
    return df.drop(columns=FREQ_COLS), maps


def drop_sparse(df: pd.DataFrame, n_train: int) -> pd.DataFrame:
    """Keep model features that are at most 75% missing in the training split."""
    features = [c for c in df.columns if c not in NON_FEATURES]
    # One column at a time: selecting them all at once would copy the whole frame.
    kept = [c for c in features if df[c].iloc[:n_train].isna().mean() <= MAX_MISSING]
    log(f"Dropped {len(features) - len(kept)} columns over {MAX_MISSING:.0%} missing")
    return df[kept]


def impute(X: pd.DataFrame, n_train: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """Fill NaNs with training-split medians.

    Everything becomes float32: a mix of int32 and float32 columns would make
    scikit-learn convert the whole matrix to float64.
    """
    medians = {c: float(X[c].iloc[:n_train].median()) for c in X.columns}
    return X.fillna(medians).astype(np.float32), medians


# ------------------------------------------------------------------------- modelling


def evaluate(name: str, model, X_val: pd.DataFrame | np.ndarray, y_val: pd.Series) -> dict:
    scores = model.predict_proba(X_val)[:, 1]
    result = {
        "model": name,
        "pr_auc": float(average_precision_score(y_val, scores)),
        "roc_auc": float(roc_auc_score(y_val, scores)),
        "scores": scores,
    }
    log(f"{name}: PR-AUC={result['pr_auc']:.4f}  ROC-AUC={result['roc_auc']:.4f}")
    return result


def train_logistic_regression(
    X_train: pd.DataFrame, y_train: pd.Series
) -> tuple[StandardScaler, LogisticRegression]:
    """Fit a scaled logistic regression while holding one extra copy of the data.

    StandardScaler.fit on the full matrix builds a float64 copy of it internally (about
    1 GB here), so the scaler is fitted in batches and then applied in place.
    """
    X = np.array(X_train, order="C")
    scaler = StandardScaler(copy=False)
    for start in range(0, len(X), CHUNK_ROWS):
        scaler.partial_fit(X[start : start + CHUNK_ROWS])
    return scaler, LogisticRegression(max_iter=500).fit(scaler.transform(X), y_train)


def train_xgboost(X_train: pd.DataFrame, y_train: pd.Series) -> XGBClassifier:
    """Pick the tree count on the latest 10% of the training split, then refit on all of it.

    Early stopping on the validation split itself would tune the model to the same rows
    used to report its PR-AUC.
    """
    positives = int(y_train.sum())
    params = dict(
        tree_method="hist",
        n_jobs=-1,
        eval_metric="aucpr",
        scale_pos_weight=(len(y_train) - positives) / positives,
        learning_rate=0.05,
        max_depth=8,
        min_child_weight=5,
        subsample=0.8,
        colsample_bytree=0.5,
        random_state=SEED,
    )
    cut = int(len(X_train) * 0.9)
    probe = XGBClassifier(n_estimators=1500, early_stopping_rounds=75, **params)
    probe.fit(
        X_train.iloc[:cut],
        y_train.iloc[:cut],
        eval_set=[(X_train.iloc[cut:], y_train.iloc[cut:])],
        verbose=False,
    )
    n_trees = probe.best_iteration + 1
    log(f"XGBoost: early stopping chose {n_trees} trees, refitting on the full training split")
    del probe
    gc.collect()
    return XGBClassifier(n_estimators=n_trees, **params).fit(X_train, y_train)


def calibrate_thresholds(y_true: pd.Series, scores: np.ndarray) -> tuple[float, float]:
    """Return (review_threshold, block_threshold), both applied as `score >= threshold`."""
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    precision, recall = precision[:-1], recall[:-1]  # the last point has no threshold

    # Lowest cut-off that still meets the precision target, i.e. the one catching most fraud.
    meets_precision = np.flatnonzero(precision >= MIN_BLOCK_PRECISION)
    if len(meets_precision) == 0:
        raise ValueError(f"No threshold reaches precision >= {MIN_BLOCK_PRECISION}")
    block = float(thresholds[meets_precision[0]])

    # Highest cut-off that still meets the recall target, i.e. the one with the lowest FPR.
    review = float(thresholds[np.flatnonzero(recall >= MIN_REVIEW_RECALL)[-1]])

    if review >= block:
        raise ValueError(
            f"review_threshold ({review:.4f}) is not below block_threshold ({block:.4f}); "
            "adjust MIN_BLOCK_PRECISION or MIN_REVIEW_RECALL"
        )
    return review, block


def describe_threshold(name: str, y_true: pd.Series, scores: np.ndarray, threshold: float) -> None:
    flagged = scores >= threshold
    fraud = y_true.to_numpy() == 1
    log(
        f"{name}={threshold:.4f}: precision={fraud[flagged].mean():.3f}  "
        f"recall={flagged[fraud].mean():.3f}  FPR={flagged[~fraud].mean():.4f}  "
        f"flags {flagged.mean():.2%} of transactions"
    )


# ---------------------------------------------------------------------------- export


def build_payloads(X_val: pd.DataFrame, ids: pd.Series) -> list[dict]:
    """Sample validation rows as complete, already-imputed feature vectors."""
    sample = X_val.sample(n=min(N_TEST_PAYLOADS, len(X_val)), random_state=SEED)
    return [
        {
            "transaction_id": int(ids.loc[index]),
            "TransactionAmt": float(row["TransactionAmt"]),
            "features": {name: float(value) for name, value in row.items()},
        }
        for index, row in sample.iterrows()
    ]


def write_json(path: Path, content) -> None:
    path.write_text(json.dumps(content, indent=2, allow_nan=False), encoding="utf-8")


def main() -> None:
    started = time.time()
    df = add_features(load_data())
    n_train = int(len(df) * TRAIN_FRACTION)
    df, frequency_maps = encode_frequencies(df, n_train)
    y = df[TARGET].astype(np.int8)
    ids = df["TransactionID"].copy()
    X = drop_sparse(df, n_train)
    del df
    gc.collect()
    X, medians = impute(X, n_train)
    gc.collect()

    X_train, X_val = X.iloc[:n_train], X.iloc[n_train:]
    y_train, y_val = y.iloc[:n_train], y.iloc[n_train:]
    log(
        f"{X.shape[1]} features | train {len(X_train):,} rows ({y_train.mean():.2%} fraud) | "
        f"validation {len(X_val):,} rows ({y_val.mean():.2%} fraud)"
    )

    results = []

    log("Training Logistic Regression...")
    scaler, model = train_logistic_regression(X_train, y_train)
    X_val_scaled = scaler.transform(np.array(X_val))
    results.append(evaluate("Logistic Regression", model, X_val_scaled, y_val))
    del X_val_scaled
    del model
    gc.collect()

    log("Training Random Forest...")
    model = RandomForestClassifier(n_estimators=150, max_depth=12, n_jobs=-1, random_state=SEED)
    model.fit(X_train, y_train)
    results.append(evaluate("Random Forest", model, X_val, y_val))
    del model
    gc.collect()

    log("Training XGBoost...")
    xgb_model = train_xgboost(X_train, y_train)
    xgb_result = evaluate("XGBoost", xgb_model, X_val, y_val)
    results.append(xgb_result)

    print("\nValidation results (latest 20% of transactions)")
    print(f"{'Model':<22}{'PR-AUC':>8}{'ROC-AUC':>9}")
    for r in results:
        print(f"{r['model']:<22}{r['pr_auc']:>8.4f}{r['roc_auc']:>9.4f}")
    print(flush=True)

    scores = xgb_result["scores"]
    review_threshold, block_threshold = calibrate_thresholds(y_val, scores)
    describe_threshold("review_threshold", y_val, scores, review_threshold)
    describe_threshold("block_threshold", y_val, scores, block_threshold)

    ARTIFACTS_DIR.mkdir(exist_ok=True)
    joblib.dump(xgb_model, ARTIFACTS_DIR / "xgb_fraud_model.joblib")
    write_json(
        ARTIFACTS_DIR / "model_metadata.json",
        {
            "model_version": MODEL_VERSION,
            "feature_names": list(X.columns),
            "impute_medians": medians,
            "review_threshold": review_threshold,
            "block_threshold": block_threshold,
            "val_pr_auc": xgb_result["pr_auc"],
            "val_roc_auc": xgb_result["roc_auc"],
            # Needed to encode a raw transaction at serving time.
            "frequency_maps": frequency_maps,
        },
    )
    write_json(ARTIFACTS_DIR / "test_payloads.json", build_payloads(X_val, ids))
    log(f"Artifacts written to {ARTIFACTS_DIR} in {(time.time() - started) / 60:.1f} min")


if __name__ == "__main__":
    main()
