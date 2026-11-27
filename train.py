"""
Train the phishing detector and save it to model/phishing_model.joblib.

Usage:
    python train.py                  # downloads the dataset if needed
    python train.py --data my.csv    # use your own CSV with the same columns

The dataset (10,000 URLs: 5,000 phishing from PhishTank + 5,000 legitimate from
the UNB URL 2016 dataset) comes from:
https://github.com/shreyagopal/Phishing-Website-Detection-by-Machine-Learning-Techniques
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier

from features import FEATURE_NAMES, OFFLINE_FEATURES

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "urldata.csv"
MODEL_DIR = ROOT / "model"
MODEL_PATH = MODEL_DIR / "phishing_model.joblib"
METRICS_PATH = MODEL_DIR / "metrics.json"
DATASET_URL = (
    "https://raw.githubusercontent.com/shreyagopal/"
    "Phishing-Website-Detection-by-Machine-Learning-Techniques/"
    "master/DataFiles/5.urldata.csv"
)


def download_dataset(dest: Path) -> None:
    import requests

    print(f"Downloading dataset from GitHub ...\n  {DATASET_URL}")
    resp = requests.get(DATASET_URL, timeout=60)
    resp.raise_for_status()
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(resp.content)
    print(f"Saved to {dest}")


def load_data(path: Path) -> pd.DataFrame:
    if not path.exists():
        try:
            download_dataset(path)
        except Exception as exc:  # noqa: BLE001
            sys.exit(
                f"\nCould not download the dataset ({exc}).\n"
                "Download this file manually in your browser and save it as "
                f"{path}:\n  {DATASET_URL}\n"
            )
    df = pd.read_csv(path)
    missing = [c for c in FEATURE_NAMES + ["Label"] if c not in df.columns]
    if missing:
        sys.exit(f"Dataset is missing columns: {missing}")
    return df


def candidate_models() -> dict:
    models = {
        "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=12),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, max_depth=12, random_state=12, n_jobs=-1
        ),
        "MLP Neural Net": MLPClassifier(
            hidden_layer_sizes=(100, 100, 100), alpha=0.001, max_iter=500, random_state=12
        ),
    }
    try:
        from xgboost import XGBClassifier

        models["XGBoost"] = XGBClassifier(
            n_estimators=300, max_depth=7, learning_rate=0.4,
            eval_metric="logloss", random_state=12,
        )
    except ImportError:
        print("xgboost not installed - skipping it (other models still train).")
    return models


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    args = parser.parse_args()

    df = load_data(args.data).sample(frac=1, random_state=12)  # shuffle
    X = df[FEATURE_NAMES].astype(int)
    y = df["Label"].astype(int)
    print(f"Loaded {len(df):,} rows  |  phishing={int(y.sum()):,}  legit={int((y == 0).sum()):,}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=12, stratify=y
    )

    results = {}
    best_name, best_model, best_acc = None, None, -1.0
    print("\nModel                 train_acc   test_acc")
    for name, model in candidate_models().items():
        model.fit(X_train, y_train)
        tr = accuracy_score(y_train, model.predict(X_train))
        te = accuracy_score(y_test, model.predict(X_test))
        results[name] = {"train_accuracy": round(tr, 4), "test_accuracy": round(te, 4)}
        print(f"{name:<20}  {tr:9.3f}  {te:9.3f}")
        if te > best_acc:
            best_name, best_model, best_acc = name, model, te

    print(f"\nBest model: {best_name} ({best_acc:.1%} test accuracy)\n")
    print(classification_report(y_test, best_model.predict(X_test),
                                target_names=["Legitimate", "Phishing"]))

    # Address-bar-only model, used when online checks are switched off
    offline_model = RandomForestClassifier(
        n_estimators=300, max_depth=10, random_state=12, n_jobs=-1
    ).fit(X_train[OFFLINE_FEATURES], y_train)
    offline_acc = accuracy_score(y_test, offline_model.predict(X_test[OFFLINE_FEATURES]))
    print(f"Offline (address-bar only) model: {offline_acc:.1%} test accuracy\n")

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump({
        "model": best_model, "features": FEATURE_NAMES, "name": best_name,
        "offline_model": offline_model, "offline_features": OFFLINE_FEATURES,
    }, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps({
        "best_model": best_name,
        "test_accuracy": round(best_acc, 4),
        "offline_test_accuracy": round(offline_acc, 4),
        "all_models": results,
        "rows": len(df),
        "trained_at": datetime.now().isoformat(timespec="seconds"),
    }, indent=2))
    print(f"Saved model   -> {MODEL_PATH}")
    print(f"Saved metrics -> {METRICS_PATH}")


if __name__ == "__main__":
    main()
