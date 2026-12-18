"""
test_pipeline.py
================
데이터 누수 방지와 전처리 동작을 확인하는 단위 테스트입니다.
finance_data.csv 없이도 실행되도록 작은 가짜 데이터를 직접 만들어 사용합니다.

    python -m unittest discover tests -v
"""

import unittest

import numpy as np
import pandas as pd
from sklearn.base import clone

from baseline import RULE_DESCRIPTIONS, rule_based_predict, triggered_rules
from pipeline.config import FEATURES
from pipeline.models import build_logreg, build_random_forest, build_regressor
from pipeline.preprocessing import FinanceFeatureEngineer, build_preprocessor


def fake_data(n=400, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({
        "age": rng.integers(20, 70, n),
        "annual_income": rng.normal(5000, 2000, n).clip(1500).round(),
        "spending_score": rng.integers(1, 100, n),
        "debt_ratio": rng.uniform(0, 1, n).round(2),
        "credit_card_count": rng.integers(1, 10, n),
        "overdue_count_6m": rng.poisson(0.5, n),
    })[FEATURES]
    y = ((X["annual_income"] < 3500) & (X["overdue_count_6m"] > 0)).astype(int)
    return X, y


class TestNoLeakage(unittest.TestCase):
    def test_scaler_is_fit_on_train_only(self):
        X, _ = fake_data()
        train, test = X.iloc[:300], X.iloc[300:] + 1000   # Test 분포를 일부러 크게 바꿈
        pre = build_preprocessor().fit(train)
        scaler = pre.named_steps["columns"].named_transformers_["num"].named_steps["scaler"]
        np.testing.assert_allclose(scaler.mean_[:len(FEATURES)], train.mean().to_numpy())
        pre.transform(test)   # transform은 통계를 바꾸지 않아야 함
        np.testing.assert_allclose(scaler.mean_[:len(FEATURES)], train.mean().to_numpy())

    def test_income_bins_learned_from_fit_data(self):
        X, _ = fake_data()
        fe = FinanceFeatureEngineer().fit(X.iloc[:200])
        expected = np.quantile(X["annual_income"].iloc[:200], [0.25, 0.5, 0.75])
        np.testing.assert_allclose(fe.income_edges_, expected)

    def test_targets_are_not_features(self):
        self.assertNotIn("credit_score", FEATURES)
        self.assertNotIn("is_overdue", FEATURES)


class TestPreprocessing(unittest.TestCase):
    def test_imputes_missing_values(self):
        X, _ = fake_data()
        X_missing = X.copy().astype(float)
        X_missing.iloc[::7, 1] = np.nan    # annual_income 결측
        X_missing.iloc[::5, 0] = np.nan    # age 결측 → age_group도 결측
        out = build_preprocessor().fit_transform(X_missing)
        self.assertFalse(np.isnan(out).any())

    def test_unknown_category_does_not_crash(self):
        X, _ = fake_data()
        pre = build_preprocessor().fit(X[X["age"] < 60])   # Train에 60대 없음
        out = pre.transform(X)
        self.assertEqual(out.shape[0], len(X))

    def test_custom_transformer_works_with_clone(self):
        fe = FinanceFeatureEngineer(add_derived=False, income_bins=3)
        self.assertEqual(clone(fe).get_params(), {"add_derived": False, "income_bins": 3})

    def test_smote_pipeline_predicts_probabilities(self):
        X, y = fake_data()
        proba = build_logreg("smote").fit(X, y).predict_proba(X)[:, 1]
        self.assertTrue(((proba >= 0) & (proba <= 1)).all())

    def test_every_pipeline_fits_and_predicts(self):
        """프로젝트의 모든 Pipeline이 Train으로 fit, 처음 보는 데이터로 predict 되는지 확인."""
        X, y = fake_data()
        X_train, y_train, X_test = X.iloc[:300], y.iloc[:300], X.iloc[300:]
        regressors = {f"{kind}": build_regressor(kind, 1.0) for kind in ("ridge", "lasso")}
        classifiers = {f"logreg_{k}": build_logreg(k) for k in ("none", "balanced", "smote")}
        classifiers["random_forest"] = build_random_forest(n_estimators=20)
        for name, model in regressors.items():
            with self.subTest(name):
                pred = model.fit(X_train, X_train["annual_income"] / 10).predict(X_test)
                self.assertEqual(len(pred), len(X_test))
                self.assertFalse(np.isnan(pred).any())
        for name, model in classifiers.items():
            with self.subTest(name):
                model.fit(X_train, y_train)
                pred = model.predict(X_test)
                proba = model.predict_proba(X_test)[:, 1]
                self.assertEqual(len(pred), len(X_test))
                self.assertTrue(set(np.unique(pred)) <= {0, 1})
                self.assertTrue(((proba >= 0) & (proba <= 1)).all())


class TestBaseline(unittest.TestCase):
    def test_at_least_five_rules(self):
        self.assertGreaterEqual(len(RULE_DESCRIPTIONS), 5)

    def test_rules(self):
        safe = {"age": 40, "annual_income": 8000, "spending_score": 50, "debt_ratio": 0.2,
                "credit_card_count": 2, "overdue_count_6m": 0}
        self.assertEqual(rule_based_predict(safe), 0)
        risky = dict(safe, overdue_count_6m=3, annual_income=2000)
        self.assertEqual(rule_based_predict(risky), 1)
        self.assertEqual(set(triggered_rules(risky)), {"R1", "R2", "R3"})


if __name__ == "__main__":
    unittest.main()
