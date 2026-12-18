"""
ensemble_variance.py
====================
앙상블이 왜 단일 모델보다 안정적인지(분산 감소)를 수치로 확인합니다.

Random Forest = 결정 트리 여러 개 + 세 가지 장치
    1. 부트스트랩 샘플링 : 트리마다 Train을 복원 추출하여 서로 다른 데이터로 학습
    2. 무작위 특징 선택  : 노드를 나눌 때마다 전체 변수 중 일부(√p개)만 후보로 사용
    3. 평균(투표)        : 트리들의 연체 확률을 평균하여 최종 확률을 만듦
1·2 덕분에 트리들의 실수가 서로 덜 겹치고(상관이 낮아지고), 3에서 평균을 내면 개별 트리의
들쭉날쭉함(분산)이 상쇄됩니다. 트리 하나하나의 편향은 그대로이므로, 앙상블은 주로 **분산**을 줄입니다.

실험
    A. 학습 데이터 흔들기: Train을 부트스트랩으로 10번 다시 뽑아 단일 트리와 Random Forest를 각각 학습하고,
       같은 Test 고객에 대한 연체 확률이 학습 데이터에 따라 얼마나 흔들리는지(고객별 표준편차)를 비교
    B. 트리 개수 늘리기: n_estimators = 1, 3, 10, 30, 100, 200에서 5-fold CV F1의 평균과 fold 간 표준편차

사용법:
    python ensemble_variance.py      # train_ensemble.py의 최적 파라미터를 사용
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import f1_score
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from pipeline.config import CLF_TARGET, FIGURES_DIR, RANDOM_STATE
from pipeline.data import cv_splitter, load_data, split_data, xy
from pipeline.metrics import load_json, save_json
from pipeline.models import build_random_forest
from pipeline.preprocessing import build_preprocessor
from plot_style import use_korean_font

N_RESAMPLES = 10
N_TREES = [1, 3, 10, 30, 100, 200]


def build_tree(seed, max_depth=None, min_samples_leaf=1):
    """Random Forest의 트리 1개와 같은 설정의 단일 결정 트리 (부트스트랩·특징 무작위 선택 없음)."""
    return Pipeline([
        ("preprocess", build_preprocessor()),
        ("model", DecisionTreeClassifier(class_weight="balanced", max_depth=max_depth,
                                         min_samples_leaf=min_samples_leaf, random_state=seed)),
    ])


def main(seed=RANDOM_STATE, verbose=True):
    train_df, test_df = split_data(load_data(), seed)
    X_train, y_train = xy(train_df, CLF_TARGET)
    X_test, y_test = xy(test_df, CLF_TARGET)
    best = load_json("ensemble_metrics.json")["best_params"]
    tree_params = {"max_depth": best["max_depth"], "min_samples_leaf": best["min_samples_leaf"]}

    # A. 학습 데이터를 부트스트랩으로 바꿔 가며 같은 Test 고객의 예측이 얼마나 흔들리는지 측정
    rng = np.random.default_rng(seed)
    runs = {"단일 결정 트리": ([], []), "Random Forest": ([], [])}
    for i in range(N_RESAMPLES):
        idx = rng.integers(0, len(X_train), len(X_train))
        Xb, yb = X_train.iloc[idx], y_train.iloc[idx]
        for name, model in (("단일 결정 트리", build_tree(seed + i, **tree_params)),
                            ("Random Forest", build_random_forest(seed + i, **best))):
            proba = model.fit(Xb, yb).predict_proba(X_test)[:, 1]
            runs[name][0].append(proba)
            runs[name][1].append(f1_score(y_test, (proba >= 0.5).astype(int)))
    resample = {}
    for name, (probas, f1s) in runs.items():
        P = np.array(probas)
        resample[name] = {
            "proba_std_mean": float(P.std(axis=0).mean()),     # 고객별 확률 표준편차의 평균
            "decision_flip_rate": float(((P >= 0.5).mean(axis=0) % 1 > 0).mean()),  # 실행마다 결정이 바뀐 고객 비율
            "test_f1_mean": float(np.mean(f1s)),
            "test_f1_std": float(np.std(f1s)),
        }

    # B. 트리 개수에 따른 CV F1 평균과 fold 간 표준편차
    by_trees = {}
    for n in N_TREES:
        scores = cross_val_score(build_random_forest(seed, **dict(best, n_estimators=n)),
                                 X_train, y_train, cv=cv_splitter(seed), scoring="f1", n_jobs=-1)
        by_trees[n] = {"cv_f1_mean": float(scores.mean()), "cv_f1_std": float(scores.std())}

    save_json({"seed": seed, "tree_params": tree_params, "resample": resample,
               "by_n_estimators": {str(k): v for k, v in by_trees.items()}}, "ensemble_variance.json")
    plot(runs, by_trees)

    if verbose:
        print(f"=== A. 학습 데이터를 부트스트랩으로 {N_RESAMPLES}번 바꿨을 때 (같은 Test 2,000명) ===")
        print(f"{'모델':<16s}{'확률 표준편차':>14s}{'결정 바뀐 고객':>14s}{'Test F1 평균':>14s}{'F1 표준편차':>12s}")
        for name, r in resample.items():
            print(f"{name:<16s}{r['proba_std_mean']:>14.4f}{r['decision_flip_rate'] * 100:>13.1f}%"
                  f"{r['test_f1_mean']:>14.4f}{r['test_f1_std']:>12.4f}")
        print("=== B. 트리 개수에 따른 5-fold CV F1 ===")
        for n, r in by_trees.items():
            print(f"  트리 {n:3d}개 | 평균 {r['cv_f1_mean']:.4f} | fold 간 표준편차 {r['cv_f1_std']:.4f}")
    return resample, by_trees


def plot(runs, by_trees):
    use_korean_font()
    FIGURES_DIR.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    order = np.argsort(np.array(runs["Random Forest"][0]).mean(axis=0))[::40]   # 고객 50명을 위험도 순으로
    for name, color in (("단일 결정 트리", "#C44E52"), ("Random Forest", "#4C72B0")):
        P = np.array(runs[name][0])[:, order]
        mean, std = P.mean(axis=0), P.std(axis=0)
        yerr = [mean - np.clip(mean - std, 0, 1), np.clip(mean + std, 0, 1) - mean]   # 확률 범위 [0, 1]로 자름
        axes[0].errorbar(np.arange(len(order)), mean, yerr=yerr, fmt="o", ms=3,
                         capsize=2, color=color, alpha=0.8, label=name)
    axes[0].set_title(f"같은 고객, 학습 데이터만 {N_RESAMPLES}번 바꿨을 때의 연체 확률\n(점 = 평균, 막대 = 표준편차)")
    axes[0].set_xlabel("Test 고객 50명 (Random Forest 예측 위험도 순)")
    axes[0].set_ylabel("연체 확률")
    axes[0].legend()

    ns = list(by_trees)
    mean = np.array([by_trees[n]["cv_f1_mean"] for n in ns])
    std = np.array([by_trees[n]["cv_f1_std"] for n in ns])
    axes[1].plot(ns, mean, "o-", color="#4C72B0")
    axes[1].fill_between(ns, mean - std, mean + std, alpha=0.2, color="#4C72B0", label="± fold 간 표준편차")
    axes[1].set_xscale("log")
    axes[1].set_xticks(ns, labels=[str(n) for n in ns])
    axes[1].minorticks_off()
    axes[1].set_title("트리 개수에 따른 5-fold CV F1")
    axes[1].set_xlabel("n_estimators (로그 축)")
    axes[1].set_ylabel("CV F1")
    axes[1].legend(loc="lower right")
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "ensemble_variance.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="단일 트리 vs Random Forest 분산 비교")
    parser.add_argument("--seed", type=int, default=RANDOM_STATE)
    main(parser.parse_args().seed)
