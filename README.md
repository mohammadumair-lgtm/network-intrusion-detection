# AI-Powered Network Intrusion Detection System

Machine-learning system that classifies network connections as **normal** or
**attack**, comparing supervised models against unsupervised anomaly
detection.

## Dataset
**KDD Cup 1999** (10% subset, ~494k labelled connections, sampled to 60k
stratified rows for a fast reproducible run), loaded via scikit-learn's
`fetch_kddcup99`. UNSW-NB15 / CIC-IDS2017 require manual download, so
KDD99 — a real public intrusion-detection benchmark — is used and labelled
honestly. The pipeline (one-hot encoding + scaling) is dataset-agnostic.

## Models compared
| Model | Type |
|---|---|
| Random Forest (200 trees) | Supervised |
| XGBoost (300 rounds, depth 6) | Supervised |
| Isolation Forest | Unsupervised anomaly detection, trained on normal traffic only |

## Results
See `results/metrics.csv` and charts in `results/` (ROC curves, confusion
matrices, feature importance, model comparison).

## Run
```bash
pip install -r requirements.txt
python src/train.py
```

## Structure
```
src/train.py        training + evaluation pipeline
results/            metrics.csv + charts
requirements.txt
```

### Measured results (60k stratified sample, 25% test split)
| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Random Forest | 0.9995 | 0.9999 | 0.9995 | 0.9997 | 1.0000 |
| XGBoost | 0.9995 | 0.9998 | 0.9996 | 0.9997 | 1.0000 |
| Isolation Forest (anomaly) | 0.9830 | 0.9878 | 0.9910 | 0.9894 | 0.9943 |

Note: KDD99 is an older, easier benchmark — near-perfect supervised scores
are expected; the anomaly detector reaching 0.989 F1 without attack labels
is the more interesting result.
