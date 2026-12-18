"""
baseline.py
===========
if-else 규칙으로 연체 여부를 판단하는 규칙 기반 베이스라인입니다.

규칙은 신용리스크 담당자가 "상식적으로" 세울 만한 조건으로 정했고, Train Set의 분포만
보고 정했습니다 (Test Set으로 규칙을 고르면 베이스라인 성능이 부풀려짐).
규칙이 하나라도 걸리면 연체(1)로 예측합니다. AUC를 계산하려면 순위를 매길 점수가
필요하므로, 걸린 규칙의 개수(0~6)를 위험 점수로 사용합니다.

사용법:
    python baseline.py                 # 기본 시드 42
    python baseline.py --seed 7
"""

import argparse

import pandas as pd

from pipeline.config import CLF_TARGET, RANDOM_STATE
from pipeline.data import load_data, split_data
from pipeline.metrics import classification_metrics, format_row, save_json

RULE_DESCRIPTIONS = {
    "R1": "최근 6개월 연체 2회 이상",
    "R2": "연 소득 2,500만원 미만 (저소득)",
    "R3": "연체 1회 이상 + 연 소득 4,000만원 미만",
    "R4": "부채 비율 80% 초과 + 연 소득 4,000만원 미만",
    "R5": "연체 1회 이상 + 부채 비율 60% 초과",
    "R6": "신용카드 8장 이상 + 연 소득 3,500만원 미만 (카드 과다)",
}


def triggered_rules(row):
    """한 고객에게 걸린 규칙 이름 목록을 반환합니다 (if-else 규칙 6개)."""
    hits = []
    if row["overdue_count_6m"] >= 2:
        hits.append("R1")
    if row["annual_income"] < 2500:
        hits.append("R2")
    if row["overdue_count_6m"] >= 1 and row["annual_income"] < 4000:
        hits.append("R3")
    if row["debt_ratio"] > 0.8 and row["annual_income"] < 4000:
        hits.append("R4")
    if row["overdue_count_6m"] >= 1 and row["debt_ratio"] > 0.6:
        hits.append("R5")
    if row["credit_card_count"] >= 8 and row["annual_income"] < 3500:
        hits.append("R6")
    return hits


def rule_based_predict(row):
    """규칙이 하나라도 걸리면 1(연체), 아니면 0(정상)."""
    if triggered_rules(row):
        return 1
    else:
        return 0


def predict_frame(df):
    """DataFrame 전체에 규칙을 적용하여 (예측값, 위험 점수)를 반환합니다."""
    score = df.apply(lambda r: len(triggered_rules(r)), axis=1)
    pred = df.apply(rule_based_predict, axis=1)
    return pred, score


def main(seed=RANDOM_STATE, verbose=True):
    _, test_df = split_data(load_data(), seed)
    pred, score = predict_frame(test_df)
    y = test_df[CLF_TARGET]
    metrics = classification_metrics(y, pred, score)

    hit_rate = {k: float(pd.Series([k in triggered_rules(r) for _, r in test_df.iterrows()]).mean())
                for k in RULE_DESCRIPTIONS}
    save_json({"seed": seed, "metrics": metrics, "rules": RULE_DESCRIPTIONS, "rule_hit_rate": hit_rate},
              "baseline_metrics.json")

    if verbose:
        print("=== 규칙 기반 베이스라인 (Test Set) ===")
        for k, desc in RULE_DESCRIPTIONS.items():
            print(f"  {k}: {desc:<40s} 적용 비율 {hit_rate[k] * 100:5.1f}%")
        print(f"{'모델':<34s}{'Accuracy':>10s}{'Precision':>10s}{'Recall':>10s}{'F1':>10s}{'AUC':>10s}")
        print(format_row("규칙 기반 베이스라인", metrics))
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="규칙 기반 베이스라인 평가")
    parser.add_argument("--seed", type=int, default=RANDOM_STATE)
    main(parser.parse_args().seed)
