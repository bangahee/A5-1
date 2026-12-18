"""
compare_models.py
=================
규칙 기반 베이스라인과 ML 모델의 성능을 한 표로 비교하고, ROC 곡선을 한 그래프에 겹쳐 그립니다.
앞 단계 스크립트(baseline, train_classification, train_ensemble)가 저장한 결과를 읽어 사용합니다.

또한 연체 확률을 실제 대출 정책(승인 / 보류 / 거절)으로 바꿔 봅니다. 정책에 쓸 모델은
Test Set이 아니라 **Train Set 교차 검증 AUC**가 가장 높은 모델로 고릅니다.

결과물:
    reports/comparison.md           비교표 (README에 그대로 사용)
    figures/roc_comparison.png      베이스라인 vs ML ROC 곡선

사용법:
    python compare_models.py
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import RocCurveDisplay, roc_auc_score, roc_curve

from baseline import predict_frame
from pipeline.config import CLF_TARGET, FIGURES_DIR, RANDOM_STATE, REPORTS_DIR
from pipeline.data import load_data, split_data, xy
from pipeline.metrics import load_json
from pipeline.models import build_logreg, build_random_forest
from plot_style import use_korean_font

# 승인/보류/거절 기준 (모델 점수). class_weight='balanced' 모델의 점수는 실제 연체 확률보다 부풀려져 있으므로
# 0.3은 "연체 확률 30%"가 아님. 실제로는 연체 1건의 손실과 거절 1건의 기회비용을 따져 정함 (tradeoff_analysis.py)
APPROVE_BELOW = 0.3
REJECT_FROM = 0.7
KEYS = ("accuracy", "precision", "recall", "f1", "auc")


def main(seed=RANDOM_STATE, verbose=True):
    base = load_json("baseline_metrics.json")["metrics"]
    clf = load_json("classification_metrics.json")["results"]
    ens = load_json("ensemble_metrics.json")

    rows = {
        "규칙 기반 베이스라인 (if-else 6개 규칙)": base,
        "로지스틱 회귀 (불균형 처리 없음)": clf["none"],
        "로지스틱 회귀 (class_weight='balanced')": clf["balanced"],
        "로지스틱 회귀 (SMOTE)": clf["smote"],
        "Random Forest (class_weight + GridSearchCV)": ens["metrics"],
    }
    table = pd.DataFrame({name: {k: m[k] for k in KEYS} for name, m in rows.items()}).T

    train_df, test_df = split_data(load_data(), seed)
    X_train, y_train = xy(train_df, CLF_TARGET)
    X_test, y_test = xy(test_df, CLF_TARGET)
    models = {
        "로지스틱 회귀 (class_weight)": (build_logreg("balanced", seed), clf["balanced"]["cv_auc"]),
        "Random Forest (튜닝)": (build_random_forest(seed, **ens["best_params"]), ens["metrics"]["cv_auc"]),
    }
    probas = {name: m.fit(X_train, y_train).predict_proba(X_test)[:, 1] for name, (m, _) in models.items()}
    _, base_score = predict_frame(test_df)

    plot_roc(y_test, base_score, probas)

    policy_model = max(models, key=lambda n: models[n][1])
    policy = loan_policy(probas[policy_model], y_test)

    write_report(table, base, rows, policy_model, policy)
    if verbose:
        print("=== 베이스라인 vs ML (Test Set) ===")
        print(table.round(4).to_string())
        print(f"\n=== 대출 정책 ({policy_model}, 승인 < {APPROVE_BELOW} ≤ 보류 < {REJECT_FROM} ≤ 거절) ===")
        print(policy.to_string())
    return table


def loan_policy(proba, y_true):
    decision = np.select([proba < APPROVE_BELOW, proba < REJECT_FROM], ["승인", "보류"], "거절")
    df = pd.DataFrame({"결정": decision, "연체": np.asarray(y_true)})
    out = df.groupby("결정").agg(고객수=("연체", "size"), 실제_연체수=("연체", "sum"), 실제_연체율=("연체", "mean"))
    out["비율"] = out["고객수"] / len(df)
    return out.reindex(["승인", "보류", "거절"])


def plot_roc(y_test, base_score, probas):
    use_korean_font()
    FIGURES_DIR.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.5, 6))
    # 베이스라인은 위험 점수가 0~6의 정수라서 ROC 곡선이 계단 몇 개로만 이루어짐
    fpr, tpr, _ = roc_curve(y_test, base_score)
    ax.plot(fpr, tpr, ls="--", marker="o", markersize=4,
            label=f"규칙 기반 베이스라인 (AUC = {roc_auc_score(y_test, base_score):.2f})")
    for name, p in probas.items():
        RocCurveDisplay.from_predictions(y_test, p, name=name, ax=ax)
    ax.plot([0, 1], [0, 1], ls=":", color="gray", label="무작위 (AUC = 0.5)")
    ax.set_title("ROC 곡선 - 베이스라인 vs ML")
    ax.set_xlabel("False Positive Rate (정상인데 연체로 예측)")
    ax.set_ylabel("True Positive Rate (실제 연체를 찾아낸 비율)")
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "roc_comparison.png", dpi=150)
    plt.close(fig)


def write_report(table, base, rows, policy_model, policy):
    best_name = table["f1"].idxmax()
    best = rows[best_name]
    lines = [
        "# 베이스라인 vs ML 성능 비교 (Test Set 2,000명, 임계값 0.5)",
        "",
        "| 모델 | Accuracy | Precision | Recall | F1-Score | AUC |",
        "|---|---|---|---|---|---|",
    ]
    for name, r in table.iterrows():
        # 소수 넷째 자리에서 같으면 동률로 보고 모두 굵게 표시
        cells = [f"**{r[k]:.4f}**" if round(r[k], 4) == round(table[k].max(), 4) else f"{r[k]:.4f}" for k in KEYS]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines += [
        "",
        f"F1 최고 모델 **{best_name}**: 베이스라인 대비 F1 "
        f"{(best['f1'] / base['f1'] - 1) * 100:+.1f}%, AUC {(best['auc'] / base['auc'] - 1) * 100:+.1f}%, "
        f"Accuracy {(best['accuracy'] / base['accuracy'] - 1) * 100:+.1f}%",
        "",
        f"## 대출 정책 시뮬레이션 ({policy_model})",
        "",
        f"모델 점수(class_weight로 부풀려진 연체 확률) < {APPROVE_BELOW} → 승인, {APPROVE_BELOW} ~ {REJECT_FROM} → 보류(추가 심사), "
        f"≥ {REJECT_FROM} → 거절",
        "",
        "| 결정 | 고객 수 | 비율 | 실제 연체 수 | 실제 연체율 |",
        "|---|---|---|---|---|",
    ]
    for decision, r in policy.iterrows():
        lines.append(f"| {decision} | {int(r['고객수'])} | {r['비율'] * 100:.1f}% | "
                     f"{int(r['실제_연체수'])} | {r['실제_연체율'] * 100:.1f}% |")
    REPORTS_DIR.mkdir(exist_ok=True)
    (REPORTS_DIR / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="베이스라인 vs ML 비교")
    parser.add_argument("--seed", type=int, default=RANDOM_STATE)
    main(parser.parse_args().seed)
