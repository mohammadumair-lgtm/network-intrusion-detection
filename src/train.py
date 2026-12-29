"""AI-Powered Network Intrusion Detection System.

Dataset: KDD Cup 1999 (10% subset) via scikit-learn fetch_kddcup99 —
a real, public network-traffic dataset with labelled normal/attack
connections. UNSW-NB15/CIC-IDS2017 need manual download, so KDD99 is
used here and labelled honestly; the pipeline is dataset-agnostic.

Models compared:
  1. Random Forest (supervised)
  2. XGBoost (supervised)
  3. Isolation Forest (unsupervised anomaly detection, trained on
     normal traffic only)
Outputs metrics CSV + charts in results/.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_kddcup99
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix,
                             RocCurveDisplay)
from xgboost import XGBClassifier

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
os.makedirs(RESULTS, exist_ok=True)
RANDOM_STATE = 42
SAMPLE = 60000


def load_data():
    data = fetch_kddcup99(percent10=True, as_frame=True,
                          data_home=os.environ.get("SKLEARN_DATA_HOME"))
    df = data.frame
    df["label"] = df["labels"].apply(
        lambda x: 0 if (x.decode() if isinstance(x, bytes) else x) == "normal." else 1)
    df = df.drop(columns=["labels"])
    # stratified sample for a fast, reproducible run
    parts = []
    for _, g in df.groupby("label"):
        parts.append(g.sample(n=int(SAMPLE * len(g) / len(df)),
                              random_state=RANDOM_STATE))
    df = pd.concat(parts).sample(frac=1, random_state=RANDOM_STATE)
    return df


def main():
    df = load_data()
    print(f"Rows: {len(df)}  normal={(df.label==0).sum()}  attack={(df.label==1).sum()}")
    X, y = df.drop(columns=["label"]), df["label"]
    cat = ["protocol_type", "service", "flag"]
    num = [c for c in X.columns if c not in cat]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=RANDOM_STATE)

    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat),
        ("num", StandardScaler(), num),
    ])

    models = {
        "Random Forest": RandomForestClassifier(
            n_estimators=200, n_jobs=-1, random_state=RANDOM_STATE),
        "XGBoost": XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.1,
            subsample=0.9, colsample_bytree=0.9, n_jobs=-1,
            eval_metric="logloss", random_state=RANDOM_STATE),
    }

    rows, probs = [], {}
    for name, model in models.items():
        pipe = Pipeline([("pre", pre), ("clf", model)])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        prob = pipe.predict_proba(X_test)[:, 1]
        probs[name] = prob
        rows.append([name, accuracy_score(y_test, pred),
                     precision_score(y_test, pred), recall_score(y_test, pred),
                     f1_score(y_test, pred), roc_auc_score(y_test, prob)])
        cm = confusion_matrix(y_test, pred)
        fig, ax = plt.subplots(figsize=(4.5, 4))
        ax.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set_xticks([0, 1], ["Normal", "Attack"])
        ax.set_yticks([0, 1], ["Normal", "Attack"])
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
        ax.set_title(f"{name} — Confusion Matrix")
        fig.tight_layout()
        fig.savefig(os.path.join(RESULTS, f"confusion_{name.replace(' ', '_').lower()}.png"), dpi=150)
        plt.close(fig)
        if name == "Random Forest":
            importances = pipe.named_steps["clf"].feature_importances_
            names = pipe.named_steps["pre"].get_feature_names_out()
            top = pd.Series(importances, index=names).nlargest(15)
            fig, ax = plt.subplots(figsize=(8, 5))
            top.iloc[::-1].plot.barh(ax=ax, color="#238636")
            ax.set_title("Random Forest — Top 15 Features")
            fig.tight_layout()
            fig.savefig(os.path.join(RESULTS, "feature_importance.png"), dpi=150)
            plt.close(fig)

    # Isolation Forest: anomaly detection trained on normal traffic only
    Xtr = pre.fit_transform(X_train[y_train == 0])
    Xte = pre.transform(X_test)
    iso = IsolationForest(n_estimators=200, contamination=0.05,
                          random_state=RANDOM_STATE, n_jobs=-1)
    iso.fit(Xtr)
    pred_iso = (iso.predict(Xte) == -1).astype(int)
    score_iso = -iso.score_samples(Xte)
    probs["Isolation Forest"] = score_iso
    rows.append(["Isolation Forest (anomaly)", accuracy_score(y_test, pred_iso),
                 precision_score(y_test, pred_iso, zero_division=0),
                 recall_score(y_test, pred_iso), f1_score(y_test, pred_iso),
                 roc_auc_score(y_test, score_iso)])

    metrics = pd.DataFrame(rows, columns=["model", "accuracy", "precision",
                                          "recall", "f1", "roc_auc"])
    metrics.to_csv(os.path.join(RESULTS, "metrics.csv"), index=False)
    print(metrics.to_string(index=False))

    fig, ax = plt.subplots(figsize=(7, 5.5))
    for name, prob in probs.items():
        RocCurveDisplay.from_predictions(y_test, prob, name=name, ax=ax)
    ax.set_title("ROC Curves — Intrusion Detection Models")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "roc_curves.png"), dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    metrics.set_index("model")[["accuracy", "precision", "recall", "f1"]].plot.bar(ax=ax)
    ax.set_ylim(0.9, 1.0); ax.set_ylabel("Score")
    ax.set_title("Model Comparison")
    plt.xticks(rotation=15, ha="right")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "model_comparison.png"), dpi=150)
    plt.close(fig)
    print("Saved results to", RESULTS)


if __name__ == "__main__":
    main()
