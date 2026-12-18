"""
train_ensemble.py
=================
Random Forest(앙상블)로 연체 여부를 예측하고 GridSearchCV로 하이퍼파라미터를 찾습니다.

* 불균형 처리: class_weight='balanced'
* 탐색 공간: 파라미터 3개 × 후보 3개 = 27개 조합 (가이드: 파라미터당 ≤ 5개, 총 ≤ 100개)
* 탐색 기준: 5-fold 층화 교차 검증 F1 (불균형 데이터에서 Accuracy는 오해의 소지가 큼)
* GridSearchCV는 Train Set만 사용하고, Test Set은 최종 평가에 한 번만 사용합니다.
* 결과: 최적 파라미터, Test 성능, Confusion Matrix, 특징 중요도 그래프

사용법:
    python train_ensemble.py
    python train_ensemble.py --seed 7
"""

import argparse
import time

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.inspection import permutation_importance
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import GridSearchCV

from pipeline.config import CLF_TARGET, FIGURES_DIR, RANDOM_STATE
from pipeline.data import cv_splitter, load_data, split_data, xy
from pipeline.metrics import classification_metrics, format_row, save_json
from pipeline.models import build_random_forest, feature_names
from plot_style import use_korean_font

PARAM_GRID = {
    "model__n_estimators": [100, 200, 300],
    "model__max_depth": [6, 10, None],
    "model__min_samples_leaf": [1, 5, 20],
}


def main(seed=RANDOM_STATE, verbose=True):
    train_df, test_df = split_data(load_data(), seed)
    X_train, y_train = xy(train_df, CLF_TARGET)
    X_test, y_test = xy(test_df, CLF_TARGET)

    start = time.time()
    search = GridSearchCV(build_random_forest(seed), PARAM_GRID, cv=cv_splitter(seed),
                          scoring={"f1": "f1", "roc_auc": "roc_auc"}, refit="f1", n_jobs=-1)
    search.fit(X_train, y_train)
    elapsed = time.time() - start

    best = search.best_estimator_
    proba = best.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    m = classification_metrics(y_test, pred, proba)
    m["cv_f1"] = search.best_score_
    m["cv_auc"] = search.cv_results_["mean_test_roc_auc"][search.best_index_]
    m["confusion_matrix"] = confusion_matrix(y_test, pred).tolist()

    names = feature_names(best)
    impurity = pd.Series(best.named_steps["model"].feature_importances_, index=names).sort_values(ascending=False)
    perm = permutation_importance(best, X_test, y_test, scoring="roc_auc", n_repeats=10,
                                  random_state=seed, n_jobs=-1)
    permutation = pd.Series(perm.importances_mean, index=X_test.columns).sort_values(ascending=False)

    best_params = {k.replace("model__", ""): v for k, v in search.best_params_.items()}
    save_json({
        "seed": seed,
        "param_grid": {k.replace("model__", ""): v for k, v in PARAM_GRID.items()},
        "n_combinations": len(search.cv_results_["params"]),
        "best_params": best_params,
        "search_seconds": elapsed,
        "metrics": m,
        "impurity_importance": impurity.to_dict(),
        "permutation_importance": permutation.to_dict(),
    }, "ensemble_metrics.json")
    plot_results(m, impurity, permutation)

    if verbose:
        print(f"=== Random Forest + GridSearchCV ({len(search.cv_results_['params'])}개 조합 × 5-fold, "
              f"{elapsed:.1f}초) ===")
        print("최적 파라미터:", best_params)
        print(f"{'모델':<34s}{'Accuracy':>10s}{'Precision':>10s}{'Recall':>10s}{'F1':>10s}{'AUC':>10s}")
        print(format_row("Random Forest (튜닝)", m))
        print("특징 중요도 (불순도 기준, 상위 5개):")
        for k, v in impurity.head(5).items():
            print(f"  {k:<20s} {v:.4f}")
        print("순열 중요도 (원본 변수를 섞었을 때 AUC 감소량):")
        for k, v in permutation.items():
            print(f"  {k:<20s} {v:.4f}")
    return m, best_params


def plot_results(m, impurity, permutation):
    use_korean_font()
    FIGURES_DIR.mkdir(exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), gridspec_kw={"width_ratios": [1.2, 1]})
    top = impurity.head(12)[::-1]
    axes[0].barh(top.index, top.values, color="#4C72B0")
    axes[0].set_title("Random Forest 특징 중요도 (불순도 감소, 상위 12개)")
    axes[0].set_xlabel("중요도")
    perm = permutation[::-1]
    axes[1].barh(perm.index, perm.values, color="#DD8452")
    axes[1].set_title("순열 중요도 (Test Set, 원본 6개 변수)")
    axes[1].set_xlabel("섞었을 때 AUC 감소량")
    for ax in axes:
        ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "feature_importance.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 4.5))
    sns.heatmap(m["confusion_matrix"], annot=True, fmt="d", cmap="Greens", cbar=False, ax=ax,
                xticklabels=["정상 (0)", "연체 (1)"], yticklabels=["정상 (0)", "연체 (1)"])
    ax.set_title(f"Random Forest (튜닝)\nRecall {m['recall']:.3f} · F1 {m['f1']:.3f}")
    ax.set_xlabel("예측")
    ax.set_ylabel("실제")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "confusion_matrix_rf.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Random Forest + GridSearchCV")
    parser.add_argument("--seed", type=int, default=RANDOM_STATE)
    main(parser.parse_args().seed)
