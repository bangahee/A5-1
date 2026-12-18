"""
data.py
=======
데이터를 불러오고 Train/Test로 나눕니다.

회귀와 분류가 **같은 고객 행**으로 학습·평가되도록 분할을 한 번만 수행합니다.
분할은 연체 여부(is_overdue) 비율을 유지하는 층화(stratified) 분할이며,
같은 시드로 실행하면 항상 같은 행이 Test Set에 들어갑니다.
"""

import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from .config import CLF_TARGET, CV_FOLDS, DATA_PATH, FEATURES, RANDOM_STATE, TEST_SIZE


def load_data(path=DATA_PATH):
    """finance_data.csv를 읽습니다. 파일이 없으면 생성 방법을 안내합니다."""
    if not path.exists():
        raise FileNotFoundError(
            f"{path.name} 파일이 없습니다. 먼저 `python data_gen.py`를 실행하세요."
        )
    return pd.read_csv(path)


def split_data(df, seed=RANDOM_STATE):
    """연체 비율을 유지하며 8:2로 나눈 (train_df, test_df)를 반환합니다."""
    train_df, test_df = train_test_split(
        df, test_size=TEST_SIZE, random_state=seed, stratify=df[CLF_TARGET]
    )
    return train_df, test_df


def xy(df, target):
    """원본 변수 6개(X)와 타깃(y)을 분리합니다. 다른 타깃은 X에 포함되지 않습니다."""
    return df[FEATURES].copy(), df[target].copy()


def cv_splitter(seed=RANDOM_STATE):
    """분류용 5-fold 층화 교차 검증 분할기."""
    return StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=seed)
