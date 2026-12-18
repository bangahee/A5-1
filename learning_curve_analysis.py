"""
learning_curve_analysis.py
==========================
보너스 과제 3: 학습 데이터 크기에 따른 Train / Validation 성능 변화 (Learning Curve).

로지스틱 회귀(단순한 모델)와 튜닝된 Random Forest(복잡한 모델)를 비교하여
편향-분산 트레이드오프를 눈으로 확인합니다.

* 단순한 모델: Train과 Validation 곡선이 일찍 만나 붙음 → 분산이 작고, 더 좋아지려면 모델 자체가 바뀌어야 함(편향)
* 복잡한 모델: Train 점수가 거의 1.0으로 Validation보다 높게 유지 → 과대적합(분산)이 있고, 데이터가 늘수록 간격이 줄어듦

사용법:
    python learning_curve_analysis.py      # train_ensemble.py의 최적 파라미터를 사용
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import learning_curve

from pipeline.config import CLF_TARGET, FIGURES_DIR, RANDOM_STATE
from pipeline.data import cv_splitter, load_data, split_data, xy
from pipeline.metrics import load_json, save_json
from pipeline.models import build_logreg, build_random_forest
from plot_style import use_korean_font

TRAIN_SIZES = np.linspace(0.1, 1.0, 8)


def main(seed=RANDOM_STATE, verbose=True):
    train_df, _ = split_data(load_data(), seed)
    X_train, y_train = xy(train_df, CLF_TARGET)
    best_params = load_json("ensemble_metrics.json")["best_params"]
    models = {
        "로지스틱 회귀 (class_weight)": build_logreg("balanced", seed),
        "Random Forest (튜닝)": build_random_forest(seed, **best_params),
    }

    use_korean_font()
    FIGURES_DIR.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    summary = {}
    for ax, (name, model) in zip(axes, models.items()):
        sizes, train_scores, val_scores = learning_curve(
            model, X_train, y_train, train_sizes=TRAIN_SIZES, cv=cv_splitter(seed),
            scoring="f1", n_jobs=-1, shuffle=True, random_state=seed)
        tr_mean, va_mean = train_scores.mean(axis=1), val_scores.mean(axis=1)
        ax.plot(sizes, tr_mean, "o-", label="Train F1")
        ax.fill_between(sizes, tr_mean - train_scores.std(axis=1), tr_mean + train_scores.std(axis=1), alpha=0.2)
        ax.plot(sizes, va_mean, "o-", label="Validation F1 (5-fold)")
        ax.fill_between(sizes, va_mean - val_scores.std(axis=1), va_mean + val_scores.std(axis=1), alpha=0.2)
        ax.set_title(name)
        ax.set_xlabel("학습 샘플 수")
        ax.grid(alpha=0.3)
        ax.legend(loc="lower right")
        summary[name] = {"train_sizes": sizes.tolist(), "train_f1": tr_mean.tolist(), "val_f1": va_mean.tolist()}
    axes[0].set_ylabel("F1-Score")
    fig.suptitle("Learning Curve - 데이터 크기에 따른 Train / Validation F1")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "learning_curve.png", dpi=150)
    plt.close(fig)
    save_json({"seed": seed, "curves": summary}, "learning_curve.json")

    if verbose:
        print("=== Learning Curve (F1) ===")
        for name, s in summary.items():
            print(name)
            for n, tr, va in zip(s["train_sizes"], s["train_f1"], s["val_f1"]):
                print(f"  샘플 {int(n):5d} | Train {tr:.4f} | Validation {va:.4f} | 간격 {tr - va:.4f}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Learning Curve 분석 (보너스)")
    parser.add_argument("--seed", type=int, default=RANDOM_STATE)
    main(parser.parse_args().seed)
