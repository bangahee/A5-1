"""
train_classification.py
=======================
연체 여부(is_overdue)를 예측하는 로지스틱 회귀 분류기입니다.
연체 비율이 약 12%인 불균형 데이터이므로, 불균형 처리 방식 3가지를 비교합니다.

    1. 처리 없음          : 다수 클래스(정상)에 치우친 모델이 되는지 확인
    2. class_weight='balanced' : 손실 함수에서 연체(소수) 샘플의 가중치를 높임
    3. SMOTE              : Train Set에서만 소수 클래스를 합성 오버샘플링

* 입력: 원본 6개 변수 + 파생변수. credit_score는 입력에서 제외합니다.
  (is_overdue는 credit_score로부터 만들어졌으므로, 넣으면 정답을 보고 푸는 데이터 누수가 됨)
* 출력: 연체 확률(0~1), Confusion Matrix, ROC 곡선(AUC 표기)

사용법:
    python train_classification.py
    python train_classification.py --seed 7
"""

import argparse

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import RocCurveDisplay, confusion_matrix
from sklearn.model_selection import cross_validate

from pipeline.config import CLF_TARGET, FIGURES_DIR, RANDOM_STATE
from pipeline.data import cv_splitter, load_data, split_data, xy
from pipeline.metrics import classification_metrics, format_row, save_json
from pipeline.models import build_logreg
from plot_style import use_korean_font

VARIANTS = {
    "none": "로지스틱 회귀 (불균형 처리 없음)",
    "balanced": "로지스틱 회귀 (class_weight)",
    "smote": "로지스틱 회귀 (SMOTE)",
}


def main(seed=RANDOM_STATE, verbose=True):
    train_df, test_df = split_data(load_data(), seed)
    X_train, y_train = xy(train_df, CLF_TARGET)
    X_test, y_test = xy(test_df, CLF_TARGET)

    results, fitted = {}, {}
    for key in VARIANTS:
        model = build_logreg(key, seed)
        cv = cross_validate(model, X_train, y_train, cv=cv_splitter(seed), scoring=["f1", "roc_auc"])
        model.fit(X_train, y_train)
        proba = model.predict_proba(X_test)[:, 1]           # 연체 확률 (0~1)
        pred = (proba >= 0.5).astype(int)
        m = classification_metrics(y_test, pred, proba)
        m["cv_f1"] = cv["test_f1"].mean()
        m["cv_auc"] = cv["test_roc_auc"].mean()
        m["confusion_matrix"] = confusion_matrix(y_test, pred).tolist()
        results[key] = m
        fitted[key] = model

    save_json({"seed": seed, "threshold": 0.5, "results": results}, "classification_metrics.json")
    plot_confusion_matrices(results)
    plot_roc(fitted, X_test, y_test)

    if verbose:
        print("=== 연체 위험 분류 - 로지스틱 회귀 (Test Set, 임계값 0.5) ===")
        print(f"{'모델':<34s}{'Accuracy':>10s}{'Precision':>10s}{'Recall':>10s}{'F1':>10s}{'AUC':>10s}"
              f"{'CV F1':>10s}{'CV AUC':>10s}")
        for key, m in results.items():
            print(format_row(VARIANTS[key], m) + f"{m['cv_f1']:>10.4f}{m['cv_auc']:>10.4f}")
        proba = fitted["balanced"].predict_proba(X_test)[:5, 1]
        print("연체 확률 예시 (Test 앞 5명, class_weight 모델):", [round(float(p), 3) for p in proba])
    return results


def plot_confusion_matrices(results):
    use_korean_font()
    FIGURES_DIR.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, (key, m) in zip(axes, results.items()):
        sns.heatmap(m["confusion_matrix"], annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                    xticklabels=["정상 (0)", "연체 (1)"], yticklabels=["정상 (0)", "연체 (1)"])
        ax.set_title(f"{VARIANTS[key]}\nRecall {m['recall']:.3f} · F1 {m['f1']:.3f}")
        ax.set_xlabel("예측")
        ax.set_ylabel("실제")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "confusion_matrix_logreg.png", dpi=150)
    plt.close(fig)


def plot_roc(fitted, X_test, y_test):
    use_korean_font()
    fig, ax = plt.subplots(figsize=(6.5, 6))
    for key, model in fitted.items():
        RocCurveDisplay.from_estimator(model, X_test, y_test, name=VARIANTS[key], ax=ax)
    ax.plot([0, 1], [0, 1], ls="--", color="gray", label="무작위 (AUC = 0.5)")
    ax.set_title("ROC 곡선 - 로지스틱 회귀")
    ax.set_xlabel("False Positive Rate (정상인데 연체로 예측)")
    ax.set_ylabel("True Positive Rate (실제 연체를 찾아낸 비율)")
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "roc_curve_logreg.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="로지스틱 회귀 연체 분류")
    parser.add_argument("--seed", type=int, default=RANDOM_STATE)
    main(parser.parse_args().seed)
