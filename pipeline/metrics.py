"""
metrics.py
==========
평가 지표 계산과 결과 저장(JSON) 도우미입니다.
"""

import json

import numpy as np
from sklearn.metrics import (
    accuracy_score, f1_score, mean_absolute_error, mean_squared_error,
    precision_score, r2_score, recall_score, roc_auc_score,
)

from .config import REPORTS_DIR


def classification_metrics(y_true, y_pred, y_score):
    """Accuracy, Precision, Recall, F1, AUC. y_score는 연체 확률(또는 위험 점수)."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
        "auc": roc_auc_score(y_true, y_score),
    }


def regression_metrics(y_true, y_pred):
    """RMSE, MAE, R²."""
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": mean_absolute_error(y_true, y_pred),
        "r2": r2_score(y_true, y_pred),
    }


def format_row(name, m, keys=("accuracy", "precision", "recall", "f1", "auc")):
    return f"{name:<34s}" + "".join(f"{m[k]:>10.4f}" for k in keys)


def save_json(obj, filename):
    REPORTS_DIR.mkdir(exist_ok=True)
    path = REPORTS_DIR / filename
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    return path


def load_json(filename):
    path = REPORTS_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"{path.name}이 없습니다. 이전 단계 스크립트를 먼저 실행하세요 (python run_all.py).")
    return json.loads(path.read_text(encoding="utf-8"))
