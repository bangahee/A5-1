"""
tradeoff_analysis.py
====================
실제 대출 심사에 넣을 때 고려해야 할 두 가지 트레이드오프를 측정합니다.

A. 예측 성능 vs 예측 속도
   규칙 기반, 로지스틱 회귀, Random Forest의 학습 시간, 고객 1명 심사 시간(실시간 API 상황),
   2,000명 일괄 심사 시간(야간 배치 상황), 저장된 모델 크기를 비교합니다.

B. 오류 비용과 임계값
   FN(연체할 고객을 승인)  : 빌려준 원금의 일부를 잃음  → 비용이 큼
   FP(정상 고객을 거절)    : 받을 수 있었던 이자 수익을 잃음 → 비용이 작음
   "FN 1건 = FP 1건의 k배"라고 두고, 총비용 = FN 수 × k + FP 수 가 최소가 되는 임계값을 찾습니다.
   임계값은 Train Set의 5-fold out-of-fold 예측으로 고르고(Test 미사용), Test Set에서 확인합니다.

사용법:
    python tradeoff_analysis.py                 # 기본 비용 비율 k = 5
    python tradeoff_analysis.py --cost-ratio 10
"""

import argparse
import pickle
import time

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import cross_val_predict

from baseline import predict_frame, rule_based_predict
from pipeline.config import CLF_TARGET, FIGURES_DIR, RANDOM_STATE
from pipeline.data import cv_splitter, load_data, split_data, xy
from pipeline.metrics import load_json, save_json
from pipeline.models import build_logreg, build_random_forest
from plot_style import use_korean_font

# 비용 비율의 근거 (가정): 대출 1,000만원, 연체 시 회수 못 하는 비율 50% → 손실 약 500만원.
# 정상 고객을 거절하면 잃는 순이자 수익은 약 100만원. 따라서 FN 1건 ≈ FP 1건의 5배.
DEFAULT_COST_RATIO = 5
COST_RATIOS = [1, 3, 5, 10, 20]
THRESHOLDS = np.round(np.arange(0.05, 0.96, 0.01), 2)
N_SINGLE = 200   # 1명 심사 시간 측정 반복 횟수


def timed(fn, repeat=1):
    """fn을 repeat번 실행한 시간의 중앙값(초)."""
    times = []
    for _ in range(repeat):
        start = time.perf_counter()
        fn()
        times.append(time.perf_counter() - start)
    return float(np.median(times))


def measure_speed(X_train, y_train, X_test, test_df, best_params, seed):
    one_row_df, one_row = X_test.iloc[[0]], test_df.iloc[0]
    rows = {}

    rows["규칙 기반 베이스라인"] = {
        "fit_s": 0.0,
        "single_ms": timed(lambda: rule_based_predict(one_row), N_SINGLE) * 1000,
        "batch_ms": timed(lambda: predict_frame(test_df), 5) * 1000,
        "size_kb": 0.0,
    }
    for name, build in (("로지스틱 회귀 (class_weight)", lambda: build_logreg("balanced", seed)),
                        ("Random Forest (튜닝)", lambda: build_random_forest(seed, **best_params))):
        model = build()
        fit_s = timed(lambda: model.fit(X_train, y_train))
        if hasattr(model.named_steps["model"], "n_jobs"):
            model.named_steps["model"].n_jobs = 1   # 실시간 API처럼 한 요청을 코어 1개로 처리
        rows[name] = {
            "fit_s": fit_s,
            "single_ms": timed(lambda: model.predict_proba(one_row_df), N_SINGLE) * 1000,
            "batch_ms": timed(lambda: model.predict_proba(X_test), 5) * 1000,
            "size_kb": len(pickle.dumps(model)) / 1024,
        }
    return rows


def threshold_costs(y, proba, k):
    """임계값별 (FN, FP, 총비용)."""
    out = []
    for t in THRESHOLDS:
        tn, fp, fn, tp = confusion_matrix(y, (proba >= t).astype(int)).ravel()
        out.append((t, int(fn), int(fp), int(fn * k + fp)))
    return out


def evaluate_at(y, proba, t, k):
    pred = (proba >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return {"threshold": float(t), "fn": int(fn), "fp": int(fp), "cost": int(fn * k + fp),
            "recall": recall_score(y, pred), "precision": precision_score(y, pred), "f1": f1_score(y, pred),
            "approval_rate": float((pred == 0).mean())}


def main(seed=RANDOM_STATE, cost_ratio=DEFAULT_COST_RATIO, verbose=True):
    train_df, test_df = split_data(load_data(), seed)
    X_train, y_train = xy(train_df, CLF_TARGET)
    X_test, y_test = xy(test_df, CLF_TARGET)
    ens = load_json("ensemble_metrics.json")
    clf = load_json("classification_metrics.json")["results"]
    base = load_json("baseline_metrics.json")["metrics"]

    speed = measure_speed(X_train, y_train, X_test, test_df, ens["best_params"], seed)
    for name, m in (("규칙 기반 베이스라인", base), ("로지스틱 회귀 (class_weight)", clf["balanced"]),
                    ("Random Forest (튜닝)", ens["metrics"])):
        speed[name].update(f1=m["f1"], auc=m["auc"])
    speed["Random Forest (튜닝)"]["search_s"] = ens["search_seconds"]

    # B. 로지스틱 회귀(class_weight): 대출 정책에 쓰는 모델 (CV AUC 최고)
    model = build_logreg("balanced", seed)
    oof = cross_val_predict(model, X_train, y_train, cv=cv_splitter(seed), method="predict_proba")[:, 1]
    test_proba = model.fit(X_train, y_train).predict_proba(X_test)[:, 1]

    by_ratio = {}
    for k in COST_RATIOS:
        costs = threshold_costs(y_train, oof, k)
        t_best = min(costs, key=lambda c: c[3])[0]
        by_ratio[k] = {"chosen_on_train_oof": float(t_best),
                       "test": evaluate_at(y_test, test_proba, t_best, k),
                       "test_at_0.5": evaluate_at(y_test, test_proba, 0.5, k)}

    save_json({"seed": seed, "speed": speed, "cost_ratio_default": cost_ratio,
               "threshold_by_cost_ratio": {str(k): v for k, v in by_ratio.items()}}, "tradeoff_metrics.json")
    plot(y_test, test_proba, cost_ratio, by_ratio)

    if verbose:
        print("=== A. 예측 성능 vs 속도 (CPU, 고객 1명은 코어 1개 기준) ===")
        print(f"{'모델':<28s}{'F1':>8s}{'AUC':>8s}{'학습(초)':>10s}{'1명(ms)':>10s}{'2,000명(ms)':>13s}{'크기(KB)':>10s}")
        for name, r in speed.items():
            print(f"{name:<28s}{r['f1']:>8.4f}{r['auc']:>8.4f}{r['fit_s']:>10.3f}{r['single_ms']:>10.3f}"
                  f"{r['batch_ms']:>13.1f}{r['size_kb']:>10.0f}")
        print(f"(Random Forest GridSearchCV 탐색 시간: {ens['search_seconds']:.1f}초)")
        print("=== B. 비용 비율(FN 1건 = FP k건)별 최적 임계값 → Test 결과 ===")
        print(f"{'k':>4s}{'임계값':>8s}{'FN':>6s}{'FP':>6s}{'Recall':>9s}{'Precision':>11s}{'승인율':>9s}"
              f"{'총비용':>9s}{'0.5일 때 비용':>14s}")
        for k, r in by_ratio.items():
            t, b = r["test"], r["test_at_0.5"]
            print(f"{k:>4d}{t['threshold']:>8.2f}{t['fn']:>6d}{t['fp']:>6d}{t['recall']:>9.3f}"
                  f"{t['precision']:>11.3f}{t['approval_rate'] * 100:>8.1f}%{t['cost']:>9d}{b['cost']:>14d}")
    return speed, by_ratio


def plot(y_test, proba, k, by_ratio):
    use_korean_font()
    FIGURES_DIR.mkdir(exist_ok=True)
    costs = threshold_costs(y_test, proba, k)
    ts = [c[0] for c in costs]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].plot(ts, [c[1] * k for c in costs], label=f"FN 비용 (연체자 승인 × {k})", color="#C44E52")
    axes[0].plot(ts, [c[2] for c in costs], label="FP 비용 (정상 고객 거절 × 1)", color="#DD8452")
    axes[0].plot(ts, [c[3] for c in costs], label="총비용", color="black", lw=2)
    chosen = by_ratio[k]["chosen_on_train_oof"]
    axes[0].axvline(chosen, ls="--", color="gray", label=f"Train에서 고른 임계값 {chosen:.2f}")
    axes[0].axvline(0.5, ls=":", color="gray", label="기본 임계값 0.5")
    axes[0].set_title(f"임계값에 따른 오류 비용 (Test, FN 1건 = FP {k}건)")
    axes[0].set_xlabel("임계값 (이 확률 이상이면 거절)")
    axes[0].set_ylabel("비용 (FP 1건 = 1)")
    axes[0].legend(fontsize=9)

    ks = list(by_ratio)
    axes[1].plot(ks, [by_ratio[r]["chosen_on_train_oof"] for r in ks], "o-")
    for r in ks:
        t = by_ratio[r]["test"]
        axes[1].annotate(f"Recall {t['recall']:.2f}\n승인 {t['approval_rate'] * 100:.0f}%",
                         (r, t["threshold"]), textcoords="offset points", xytext=(6, 6), fontsize=8)
    axes[1].set_xscale("log")
    axes[1].set_xticks(ks, labels=[str(r) for r in ks])
    axes[1].minorticks_off()
    axes[1].set_title("연체 손실이 클수록 임계값을 낮춤")
    axes[1].set_xlabel("비용 비율 k (FN 1건 = FP k건, 로그 축)")
    axes[1].set_ylabel("최적 임계값")
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "threshold_cost.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="속도 및 오류 비용 트레이드오프 분석")
    parser.add_argument("--seed", type=int, default=RANDOM_STATE)
    parser.add_argument("--cost-ratio", type=int, default=DEFAULT_COST_RATIO, choices=COST_RATIOS)
    args = parser.parse_args()
    main(args.seed, args.cost_ratio)
