"""
run_all.py
==========
전체 파이프라인을 순서대로 실행합니다. 각 단계의 출력은 터미널에 표시되고,
결과 수치는 reports/, 그래프는 figures/ 에 저장됩니다.

    1. baseline.py                 규칙 기반 베이스라인
    2. train_regression.py         Ridge / Lasso 신용 점수 회귀
    3. train_classification.py     로지스틱 회귀 (불균형 처리 비교)
    4. train_ensemble.py           Random Forest + GridSearchCV
    5. compare_models.py           베이스라인 vs ML 비교표, ROC, 대출 정책
    6. ensemble_variance.py        단일 트리 vs Random Forest 분산 비교
    7. tradeoff_analysis.py        예측 속도, 오류 비용에 따른 임계값
    8. learning_curve_analysis.py  (보너스) Learning Curve

사용법:
    python data_gen.py      # 최초 1회: finance_data.csv 생성
    python run_all.py
    python run_all.py --skip-bonus
"""

import argparse
import time

import baseline
import compare_models
import ensemble_variance
import learning_curve_analysis
import train_classification
import train_ensemble
import train_regression
import tradeoff_analysis
from pipeline.config import RANDOM_STATE

STEPS = [
    ("규칙 기반 베이스라인", baseline),
    ("신용 점수 회귀", train_regression),
    ("연체 분류 (로지스틱 회귀)", train_classification),
    ("앙상블 (Random Forest)", train_ensemble),
    ("베이스라인 vs ML 비교", compare_models),
    ("앙상블 분산 비교", ensemble_variance),
    ("속도·오류 비용 트레이드오프", tradeoff_analysis),
]


def main(seed=RANDOM_STATE, skip_bonus=False):
    steps = STEPS if skip_bonus else STEPS + [("보너스: Learning Curve", learning_curve_analysis)]
    start = time.time()
    for i, (title, module) in enumerate(steps, 1):
        print(f"\n{'=' * 70}\n[{i}/{len(steps)}] {title}\n{'=' * 70}")
        module.main(seed)
    print(f"\n전체 완료 ({time.time() - start:.1f}초). 결과: reports/, figures/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="전체 파이프라인 실행")
    parser.add_argument("--seed", type=int, default=RANDOM_STATE)
    parser.add_argument("--skip-bonus", action="store_true", help="Learning Curve 생략")
    args = parser.parse_args()
    main(args.seed, args.skip_bonus)
