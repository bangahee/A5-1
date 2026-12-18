"""
preprocessing.py
================
전처리를 Scikit-learn Pipeline 하나로 묶습니다.

    FinanceFeatureEngineer  ->  ColumnTransformer
    (파생변수·범주형 생성)       ├─ 수치형: SimpleImputer(median) -> StandardScaler
                                └─ 범주형: SimpleImputer(most_frequent) -> OneHotEncoder

이 전처리기는 항상 모델과 함께 하나의 Pipeline 안에서 `fit`됩니다. 따라서
`pipeline.fit(X_train, y_train)`을 호출하면 대치값(중앙값), 스케일러의 평균·표준편차,
인코더의 범주 목록, 소득 구간 경계가 **Train Set에서만** 계산되고,
Test Set에는 `transform`만 적용됩니다 (데이터 누수 방지).
교차 검증 중에도 각 fold의 학습 부분에서만 다시 fit됩니다.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted

from .config import FEATURES

AGE_BINS = [0, 30, 40, 50, 60, np.inf]
AGE_LABELS = ["20대", "30대", "40대", "50대", "60대 이상"]
DERIVED_FEATURES = ["debt_amount", "income_per_card", "has_overdue"]


class FinanceFeatureEngineer(BaseEstimator, TransformerMixin):
    """금융 도메인 파생변수를 만드는 사용자 정의 변환기 (보너스 과제 1).

    BaseEstimator를 상속하므로 get_params/set_params, clone, GridSearchCV와 그대로 호환되고,
    TransformerMixin 덕분에 fit_transform이 자동으로 제공됩니다.

    생성하는 변수
    -------------
    age_group       : 나이를 연령대로 묶은 범주형 변수 (고정 구간)
    income_level    : 연 소득 사분위 구간 (Q1~Q4). 구간 경계는 fit 시점의 데이터에서만 학습
    debt_amount     : 추정 부채 금액 = 연 소득 × 부채 비율 (만원)
    income_per_card : 카드 1장당 소득 = 연 소득 / 신용카드 수
    has_overdue     : 최근 6개월 연체 경험 여부 (0/1)

    Parameters
    ----------
    add_derived : 수치형 파생변수 3개를 추가할지 여부
    income_bins : 소득 구간 개수. None이면 income_level을 만들지 않음
    """

    def __init__(self, add_derived=True, income_bins=4):
        self.add_derived = add_derived
        self.income_bins = income_bins

    def fit(self, X, y=None):
        X = pd.DataFrame(X, columns=FEATURES) if not isinstance(X, pd.DataFrame) else X
        if self.income_bins:
            qs = np.linspace(0, 1, self.income_bins + 1)[1:-1]
            # 결측치를 제외한 Train 데이터의 분위수만 사용 (Test 정보가 섞이지 않음)
            self.income_edges_ = np.nanquantile(X["annual_income"].to_numpy(float), qs)
        else:
            self.income_edges_ = np.array([])
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        check_is_fitted(self, "income_edges_")
        X = pd.DataFrame(X, columns=FEATURES) if not isinstance(X, pd.DataFrame) else X.copy()

        # 결측치는 NaN 그대로 두고, 뒤의 SimpleImputer가 처리하도록 함
        X["age_group"] = pd.cut(X["age"], bins=AGE_BINS, labels=AGE_LABELS, right=False).astype(object)
        if self.income_bins:
            income = X["annual_income"].to_numpy(float)
            labels = pd.Series([f"Q{v}" for v in np.digitize(income, self.income_edges_) + 1],
                               index=X.index, dtype=object)
            X["income_level"] = labels.where(~np.isnan(income), np.nan)

        if self.add_derived:
            X["debt_amount"] = X["annual_income"] * X["debt_ratio"]
            X["income_per_card"] = X["annual_income"] / X["credit_card_count"].replace(0, np.nan)
            X["has_overdue"] = (X["overdue_count_6m"] > 0).astype(float).where(X["overdue_count_6m"].notna())
        return X

    def numeric_columns(self):
        return FEATURES + (DERIVED_FEATURES if self.add_derived else [])

    def categorical_columns(self):
        return ["age_group"] + (["income_level"] if self.income_bins else [])


def preprocessing_steps(add_derived=True, income_bins=4):
    """전처리 단계 목록 [("features", ...), ("columns", ...)]을 반환합니다.

    imblearn Pipeline은 중첩 Pipeline을 허용하지 않으므로, SMOTE를 쓸 때는
    이 단계들을 펼쳐서 사용합니다.
    """
    engineer = FinanceFeatureEngineer(add_derived=add_derived, income_bins=income_bins)
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    columns = ColumnTransformer(
        [
            ("num", numeric, engineer.numeric_columns()),
            ("cat", categorical, engineer.categorical_columns()),
        ],
        verbose_feature_names_out=False,
    )
    return [("features", engineer), ("columns", columns)]


def build_preprocessor(add_derived=True, income_bins=4):
    """파생변수 생성 + 대치·스케일링·인코딩을 하나로 묶은 전처리 Pipeline을 만듭니다."""
    return Pipeline(preprocessing_steps(add_derived, income_bins))
