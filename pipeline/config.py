"""
config.py
=========
프로젝트 전체에서 공유하는 설정값입니다. 경로, 시드, 피처 목록을 한 곳에서 관리하여
스크립트마다 값이 달라지는 실수를 막습니다.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "finance_data.csv"
FIGURES_DIR = ROOT / "figures"
REPORTS_DIR = ROOT / "reports"

RANDOM_STATE = 42   # 미션 요구 사항: random_state=42 고정
TEST_SIZE = 0.2     # Train/Test = 8:2
CV_FOLDS = 5        # 5-fold 교차 검증

# 모델 입력으로 쓰는 원본 변수 6개. 두 타깃(credit_score, is_overdue)은 절대 입력에 넣지 않습니다.
FEATURES = [
    "age",
    "annual_income",
    "spending_score",
    "debt_ratio",
    "credit_card_count",
    "overdue_count_6m",
]
REG_TARGET = "credit_score"   # 회귀 타깃 (0~1000점)
CLF_TARGET = "is_overdue"     # 분류 타깃 (1 = 연체)

ALPHAS = [0.01, 0.1, 1, 10, 100]   # Ridge/Lasso 규제 강도
