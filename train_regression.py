"""
train_regression.py
===================
신용 점수(credit_score, 0~1000점)를 예측하는 회귀 모델입니다.
Ridge(L2)와 Lasso(L1)를 규제 강도 alpha = 0.01, 0.1, 1, 10, 100에서 각각 학습하고,
alpha에 따라 계수가 어떻게 줄어드는지 그래프로 비교합니다.

* 입력: 원본 6개 변수 (나이는 수치형 + 연령대 원-핫으로 함께 사용). is_overdue는 입력에서 제외
* alpha 선택: Train Set의 5-fold 교차 검증 RMSE 기준 (Test Set은 최종 평가에만 사용)
* 예측값은 신용 점수 범위에 맞게 0~1000으로 자릅니다.

사용법:
    python train_regression.py
    python train_regression.py --seed 7
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import KFold, cross_val_score

from pipeline.config import ALPHAS, CV_FOLDS, FIGURES_DIR, RANDOM_STATE, REG_TARGET
from pipeline.data import load_data, split_data, xy
from pipeline.metrics import regression_metrics, save_json
from pipeline.models import build_regressor, feature_names
from plot_style import use_korean_font

MODEL_LABELS = {"ridge": "Ridge (L2)", "lasso": "Lasso (L1)"}


def main(seed=RANDOM_STATE, verbose=True):
    train_df, test_df = split_data(load_data(), seed)
    X_train, y_train = xy(train_df, REG_TARGET)
    X_test, y_test = xy(test_df, REG_TARGET)
    cv = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=seed)

    results, coefs = {}, {}
    for kind in ("ridge", "lasso"):
        results[kind], coefs[kind] = {}, {}
        for alpha in ALPHAS:
            model = build_regressor(kind, alpha, seed)
            cv_rmse = -cross_val_score(model, X_train, y_train, cv=cv,
                                       scoring="neg_root_mean_squared_error").mean()
            model.fit(X_train, y_train)
            pred = np.clip(model.predict(X_test), 0, 1000)
            m = regression_metrics(y_test, pred)
            m["cv_rmse"] = cv_rmse
            names = feature_names(model)
            coef = dict(zip(names, model.named_steps["model"].coef_))
            m["n_zero_coef"] = int(sum(abs(v) < 1e-8 for v in coef.values()))
            m["zero_coef"] = [k for k, v in coef.items() if abs(v) < 1e-8]
            results[kind][str(alpha)] = m
            coefs[kind][str(alpha)] = coef

    best = {k: min(results[k], key=lambda a: results[k][a]["cv_rmse"]) for k in results}
    save_json({"seed": seed, "results": results, "coefficients": coefs, "best_alpha_by_cv": best},
              "regression_metrics.json")
    plot_coefficient_paths(coefs)
    plot_pred_vs_actual(X_train, y_train, X_test, y_test, best, seed)

    if verbose:
        print("=== 신용 점수 회귀 (Test Set) ===")
        print(f"{'모델':<22s}{'CV RMSE':>10s}{'RMSE':>10s}{'MAE':>10s}{'R²':>10s}{'0 계수':>8s}")
        for kind in results:
            for a, m in results[kind].items():
                print(f"{MODEL_LABELS[kind] + f' α={a}':<22s}{m['cv_rmse']:>10.2f}{m['rmse']:>10.2f}"
                      f"{m['mae']:>10.2f}{m['r2']:>10.4f}{m['n_zero_coef']:>8d}")
        print(f"CV 기준 최적 alpha: Ridge={best['ridge']}, Lasso={best['lasso']}")
        for a, m in results["lasso"].items():
            if m["zero_coef"]:
                print(f"  Lasso α={a}: 0이 된 계수 {m['zero_coef']}")
    return results


def plot_coefficient_paths(coefs):
    use_korean_font()
    FIGURES_DIR.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True)
    for ax, kind in zip(axes, ("ridge", "lasso")):
        names = list(coefs[kind][str(ALPHAS[0])].keys())
        for name in names:
            values = [coefs[kind][str(a)][name] for a in ALPHAS]
            is_main = not name.startswith("age_group")
            ax.plot(ALPHAS, values, marker="o", lw=2 if is_main else 1,
                    ls="-" if is_main else "--", alpha=1 if is_main else 0.6, label=name)
        ax.set_xscale("log")
        ax.set_xticks(ALPHAS, labels=[str(a) for a in ALPHAS])   # 10^-2 같은 수식 눈금 대신 숫자로 표시
        ax.minorticks_off()
        ax.axhline(0, color="gray", lw=0.8)
        ax.set_title(f"{MODEL_LABELS[kind]}: alpha에 따른 계수 변화")
        ax.set_xlabel("alpha (규제 강도, 로그 축)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("계수 (표준화된 입력 1 표준편차당 점수)")
    axes[1].legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "regression_coef_paths.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_pred_vs_actual(X_train, y_train, X_test, y_test, best, seed):
    use_korean_font()
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
    for ax, kind in zip(axes, ("ridge", "lasso")):
        alpha = float(best[kind])
        model = build_regressor(kind, alpha, seed).fit(X_train, y_train)
        pred = np.clip(model.predict(X_test), 0, 1000)
        ax.scatter(y_test, pred, s=6, alpha=0.4)
        lo, hi = y_test.min(), y_test.max()
        ax.plot([lo, hi], [lo, hi], color="red", lw=1, label="y = x")
        ax.set_title(f"{MODEL_LABELS[kind]} (alpha={best[kind]})")
        ax.set_xlabel("실제 신용 점수")
        ax.legend()
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("예측 신용 점수")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "regression_pred_vs_actual.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ridge/Lasso 신용 점수 회귀")
    parser.add_argument("--seed", type=int, default=RANDOM_STATE)
    main(parser.parse_args().seed)
