"""
models.py
=========
전처리 + 모델을 하나의 Pipeline으로 만드는 함수 모음입니다.
여러 스크립트(분류, 앙상블, 비교)가 같은 모델 정의를 공유하도록 이곳에 모았습니다.
"""

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import Lasso, LogisticRegression, Ridge
from sklearn.pipeline import Pipeline

from .config import RANDOM_STATE
from .preprocessing import build_preprocessor, preprocessing_steps


def build_regressor(kind, alpha, seed=RANDOM_STATE):
    """Ridge(L2) 또는 Lasso(L1) 회귀. 입력은 원본 6개 변수 (+ 연령대 원-핫)."""
    model = Ridge(alpha=alpha) if kind == "ridge" else Lasso(alpha=alpha, max_iter=20000, random_state=seed)
    return Pipeline([
        ("preprocess", build_preprocessor(add_derived=False, income_bins=None)),
        ("model", model),
    ])


def build_logreg(imbalance="balanced", seed=RANDOM_STATE):
    """로지스틱 회귀 분류기.

    imbalance
        "none"     : 불균형 처리 없음 (비교용)
        "balanced" : class_weight='balanced' (손실에서 소수 클래스 가중치 ↑)
        "smote"    : SMOTE 오버샘플링. imblearn Pipeline 안에 넣었기 때문에
                     fit 중 Train(또는 CV 학습 fold)에만 적용되고 Test에는 적용되지 않음
    """
    if imbalance == "smote":
        return ImbPipeline([
            *preprocessing_steps(),
            ("smote", SMOTE(random_state=seed)),
            ("model", LogisticRegression(max_iter=2000)),
        ])
    weight = "balanced" if imbalance == "balanced" else None
    return Pipeline([
        ("preprocess", build_preprocessor()),
        ("model", LogisticRegression(max_iter=2000, class_weight=weight)),
    ])


def build_random_forest(seed=RANDOM_STATE, **params):
    """class_weight='balanced'를 적용한 Random Forest. params는 GridSearchCV 결과."""
    return Pipeline([
        ("preprocess", build_preprocessor()),
        ("model", RandomForestClassifier(class_weight="balanced", random_state=seed, n_jobs=-1, **params)),
    ])


def feature_names(fitted_pipeline):
    """학습된 Pipeline에서 전처리 후 변수 이름을 꺼냅니다."""
    steps = fitted_pipeline.named_steps
    columns = steps["columns"] if "columns" in steps else steps["preprocess"].named_steps["columns"]
    return list(columns.get_feature_names_out())
